import heapq
import math
import numpy as np
import scipy.ndimage as ndimage

from planner.astar import astar_grid, world_to_grid

_GRID_COORD_CACHE = {}
_LOCAL_OFFSET_CACHE = {}
_SQRT2 = 1.4142135623730951
_ASTAR_NEIGHBORS = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (-1, -1, _SQRT2),
)

# Centerline refinement parameters (lightweight, deterministic).
_CENTER_REFINE_RADIUS_CELLS = 2
_CENTER_REFINE_PASSES = 1
_CENTER_REFINE_W_CLEAR = 0.8
_CENTER_REFINE_W_VORO = 1.6
_CENTER_REFINE_W_ANCHOR = 0.38
_CENTER_REFINE_RIDGE_MIN_CLEAR = 0.12
_RIDGE_SNAP_RADIUS_CELLS = 3
_RIDGE_SNAP_PASSES = 1
_RIDGE_SNAP_W_VORO = 2.2
_RIDGE_SNAP_W_CLEAR = 0.55
_RIDGE_SNAP_W_ANCHOR = 0.22
_ENTRY_BLEND_POINTS = 6
_ENTRY_BLEND_TURN_DEG = 28.0
_ENTRY_BLEND_RADIUS_CELLS = 3
_TURN_SMOOTH_PASSES = 1
_TURN_SMOOTH_TURN_DEG = 110.0
_TURN_SMOOTH_RADIUS_CELLS = 1
_TURN_SMOOTH_W_VORO = 0.8
_TURN_SMOOTH_W_CLEAR = 0.4
_TURN_SMOOTH_W_TARGET = 1.15
_TURN_SMOOTH_W_REF = 0.80
_TURN_SMOOTH_HEAD_SKIP = 8
_PATH2_RAMP_POINTS = 20
_PATH2_START_RADIUS_CELLS = 1
_PATH2_RAMP_DIST_M = 1.0
_PATH2_RAMP_MIN_SCALE = 0.0

# Aggressive Voronoi-guided weighted A* for second segment.
_VORO_PLAN_W_OBS = 1.35
_VORO_PLAN_W_NOTRIDGE = 1.90
_VORO_PLAN_W_LOWCLEAR = 1.10
_VORO_PLAN_SIGMA_M = 0.23
_VORO_PLAN_PREF_CLEAR_M = 0.42


def _inside_intention_domain(point, intention, eps=1e-6):
    rel = np.asarray(point, dtype=np.float32) - np.asarray(intention["apex"], dtype=np.float32)
    u = np.asarray(intention["u"], dtype=np.float32)
    v = np.asarray(intention["v"], dtype=np.float32)
    h = max(float(intention["h"]), eps)
    r = max(float(intention["r"]), eps)

    s = float(np.dot(rel, u))
    t = float(np.dot(rel, v))
    if s < -eps or s > (h + eps):
        return False
    lateral = (r / h) * max(s, 0.0)
    return abs(t) <= (lateral + eps)


def _get_grid_coords(grid_shape, resolution):
    key = (int(grid_shape[0]), int(grid_shape[1]), float(resolution))
    cached = _GRID_COORD_CACHE.get(key)
    if cached is not None:
        return cached
    half_extent = (grid_shape[0] * resolution) / 2.0
    xs = (np.arange(grid_shape[0], dtype=np.float32) * resolution) - half_extent
    ys = (np.arange(grid_shape[1], dtype=np.float32) * resolution) - half_extent
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    _GRID_COORD_CACHE[key] = (xx, yy)
    return xx, yy


def _constrained_map_by_intention(grid_map, intention, resolution, margin=0.0):
    h = max(float(intention["h"]), 1e-6)
    r = max(float(intention["r"]), 1e-6)
    apex = np.asarray(intention["apex"], dtype=np.float32)
    u = np.asarray(intention["u"], dtype=np.float32)
    v = np.asarray(intention["v"], dtype=np.float32)
    xx, yy = _get_grid_coords(grid_map.shape, resolution)
    rel_x = xx - apex[0]
    rel_y = yy - apex[1]
    s = rel_x * u[0] + rel_y * u[1]
    t = rel_x * v[0] + rel_y * v[1]
    lateral = (r / h) * np.clip(s, 0.0, None) + float(max(margin, 0.0))
    inside = (s >= -margin) & (s <= (h + margin)) & (np.abs(t) <= lateral)

    constrained = np.ones_like(grid_map, dtype=np.uint8)
    constrained[(grid_map == 0) & inside] = 0
    return constrained


def _path_inside_intention(path, intention, eps=1e-6):
    if path is None or len(path) == 0:
        return False
    pts = np.asarray(path, dtype=np.float32)
    apex = np.asarray(intention["apex"], dtype=np.float32)
    u = np.asarray(intention["u"], dtype=np.float32)
    v = np.asarray(intention["v"], dtype=np.float32)
    h = max(float(intention["h"]), float(eps))
    r = max(float(intention["r"]), float(eps))

    rel = pts - apex[None, :]
    s = rel @ u
    t = rel @ v
    lateral = (r / h) * np.clip(s, 0.0, None)
    inside = (s >= (-eps)) & (s <= (h + eps)) & (np.abs(t) <= (lateral + eps))
    return bool(np.all(inside))


def _astar_with_retry(grid_map, start, goal, resolution, max_iter):
    path = astar_grid(
        grid_map,
        start,
        goal,
        resolution,
        inflate_obstacles=False,
        max_iter=max_iter,
    )
    if path is not None and len(path) > 0:
        return path
    h, w = int(grid_map.shape[0]), int(grid_map.shape[1])
    retry_iter = max(int(max_iter) * 4, int(0.25 * float(h * w)))
    retry_iter = min(retry_iter, 25000)
    if retry_iter <= int(max_iter):
        return path
    return astar_grid(
        grid_map,
        start,
        goal,
        resolution,
        inflate_obstacles=False,
        max_iter=retry_iter,
    )


def _reconstruct_grid_path(came_from, start_idx, current_idx, resolution, grid_size):
    path = []
    cur = current_idx
    while cur in came_from:
        path.append(cur)
        cur = came_from[cur]
    path.append(start_idx)
    path.reverse()
    arr = np.asarray(path, dtype=np.float32)
    center = float(grid_size // 2)
    return (arr - center) * float(resolution)


def _astar_with_voronoi_guidance(
    grid_map,
    start,
    goal,
    resolution,
    max_iter,
    clearance_map,
    voro_score,
):
    grid_map = np.asarray(grid_map, dtype=np.uint8)
    h, w = grid_map.shape
    if h <= 0 or w <= 0:
        return None
    start_idx = tuple(world_to_grid(start, resolution, h))
    goal_idx = tuple(world_to_grid(goal, resolution, h))
    if grid_map[start_idx] == 1 or grid_map[goal_idx] == 1:
        return None

    gx, gy = int(goal_idx[0]), int(goal_idx[1])
    sx, sy = int(start_idx[0]), int(start_idx[1])
    sigma = max(float(_VORO_PLAN_SIGMA_M), float(resolution))
    d_pref = max(float(_VORO_PLAN_PREF_CLEAR_M), float(resolution))
    near_goal_r = 2.0
    max_iter = int(max_iter)

    def _hxy(x, y):
        return math.hypot(x - gx, y - gy)

    open_set = []
    heapq.heappush(open_set, (0.0, start_idx))
    came_from = {}
    g_score = {start_idx: 0.0}
    visited = set()
    steps = 0

    while open_set:
        steps += 1
        if steps > max_iter:
            break
        _, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)
        cx, cy = int(current[0]), int(current[1])
        if _hxy(cx, cy) <= near_goal_r:
            return _reconstruct_grid_path(came_from, start_idx, current, resolution, h)

        g_curr = float(g_score[current])
        for dx, dy, move_cost in _ASTAR_NEIGHBORS:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or nx >= h or ny < 0 or ny >= w:
                continue
            if grid_map[nx, ny] == 1:
                continue
            nkey = (nx, ny)
            clear = float(clearance_map[nx, ny])
            ridge = float(voro_score[nx, ny])
            dist_from_start_m = float(math.hypot(nx - sx, ny - sy) * float(resolution))
            start_scale = _path2_ramp_scale_by_distance(dist_from_start_m)
            obs_pen = math.exp(-clear / sigma)
            low_clear = max(d_pref - clear, 0.0) / d_pref
            low_clear_pen = low_clear * low_clear
            ridge_pen = 1.0 - ridge
            step_pen = (
                _VORO_PLAN_W_OBS * obs_pen
                + (_VORO_PLAN_W_NOTRIDGE * start_scale) * ridge_pen
                + (_VORO_PLAN_W_LOWCLEAR * (0.6 + 0.4 * start_scale)) * low_clear_pen
            )
            tentative = g_curr + float(move_cost) + float(step_pen)
            if tentative < g_score.get(nkey, np.inf):
                g_score[nkey] = tentative
                came_from[nkey] = current
                f = tentative + _hxy(nx, ny)
                heapq.heappush(open_set, (f, nkey))
    return None


def _astar_with_voronoi_guidance_retry(
    grid_map,
    start,
    goal,
    resolution,
    max_iter,
    clearance_map,
    voro_score,
):
    path = _astar_with_voronoi_guidance(
        grid_map,
        start,
        goal,
        resolution,
        max_iter,
        clearance_map,
        voro_score,
    )
    if path is not None and len(path) > 0:
        return path
    return _astar_with_retry(grid_map, start, goal, resolution, max_iter)


def _get_local_offsets(radius_cells):
    r = int(max(radius_cells, 0))
    cached = _LOCAL_OFFSET_CACHE.get(r)
    if cached is not None:
        return cached
    offsets = []
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            offsets.append((dx, dy, dx * dx + dy * dy))
    offsets.sort(key=lambda t: (t[2], t[0], t[1]))
    _LOCAL_OFFSET_CACHE[r] = offsets
    return offsets


def _build_clearance_map(grid_map, resolution):
    free = (np.asarray(grid_map, dtype=np.uint8) == 0).astype(np.uint8)
    return ndimage.distance_transform_edt(free).astype(np.float32) * float(resolution)


def _build_voronoi_edge_score(clearance_map, resolution):
    clear = np.asarray(clearance_map, dtype=np.float32)
    if clear.size == 0:
        return clear
    # Approximate Voronoi edges by local maxima ridges on EDT.
    local_max = ndimage.maximum_filter(clear, size=3, mode="nearest")
    ridge_mask = clear >= (local_max - 1e-6)
    ridge_mask &= clear >= float(max(_CENTER_REFINE_RIDGE_MIN_CLEAR, 1.5 * float(resolution)))
    # Slight blur to provide stable attraction around ridge pixels.
    ridge_soft = ndimage.gaussian_filter(ridge_mask.astype(np.float32), sigma=0.7)
    cmax = float(np.max(clear))
    if cmax <= 1e-6:
        clear_norm = np.zeros_like(clear, dtype=np.float32)
    else:
        clear_norm = clear / cmax
    score = (0.75 * ridge_soft + 0.25 * clear_norm).astype(np.float32)
    return score


def _normalize_vec(v):
    n = float(np.linalg.norm(v))
    if n <= 1e-8:
        return None
    return v / n


def _turn_angle_deg(prev_pt, cur_pt, next_pt):
    v1 = _normalize_vec(cur_pt - prev_pt)
    v2 = _normalize_vec(next_pt - cur_pt)
    if v1 is None or v2 is None:
        return 0.0
    c = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _path2_ramp_scale(point_idx, total_points):
    if total_points <= 1:
        return 1.0
    rel_lin = float(np.clip((point_idx - 1) / max(float(_PATH2_RAMP_POINTS), 1.0), 0.0, 1.0))
    rel = rel_lin**1.8
    return float(_PATH2_RAMP_MIN_SCALE + (1.0 - _PATH2_RAMP_MIN_SCALE) * rel)


def _path2_ramp_scale_by_distance(dist_from_start_m):
    rel_lin = float(np.clip(float(dist_from_start_m) / max(float(_PATH2_RAMP_DIST_M), 1e-6), 0.0, 1.0))
    rel = rel_lin**1.6
    return float(_PATH2_RAMP_MIN_SCALE + (1.0 - _PATH2_RAMP_MIN_SCALE) * rel)


def _project_to_local_free(
    target,
    reference,
    grid_map,
    clearance_map,
    voro_score,
    resolution,
    radius_cells,
    w_voro,
    w_clear,
    w_target,
    w_ref,
):
    h, w = int(grid_map.shape[0]), int(grid_map.shape[1])
    half_extent = (h * float(resolution)) / 2.0
    center = np.array([half_extent, half_extent], dtype=np.float32)
    t = np.asarray(target, dtype=np.float32)
    r = np.asarray(reference, dtype=np.float32)
    g = np.rint((t + center) / float(resolution)).astype(np.int32)
    gx = int(np.clip(g[0], 0, h - 1))
    gy = int(np.clip(g[1], 0, w - 1))

    offsets = _get_local_offsets(radius_cells)
    best_score = None
    best = np.array([gx, gy], dtype=np.float32)
    for dx, dy, d2 in offsets:
        nx, ny = gx + dx, gy + dy
        if nx < 0 or nx >= h or ny < 0 or ny >= w:
            continue
        if grid_map[nx, ny] != 0:
            continue
        cand = (np.array([nx, ny], dtype=np.float32) * float(resolution)) - center
        score = (
            float(w_voro) * float(voro_score[nx, ny])
            + float(w_clear) * float(clearance_map[nx, ny])
            - float(w_target) * float(np.linalg.norm(cand - t))
            - float(w_ref) * float(np.linalg.norm(cand - r))
            - 1e-4 * float(d2)
        )
        if (best_score is None) or (score > best_score):
            best_score = score
            best = np.array([nx, ny], dtype=np.float32)
    return (best * float(resolution)) - center


def _refine_to_centerline(path, grid_map, clearance_map, voro_score, resolution):
    if path is None or len(path) < 4:
        return path
    pts = np.asarray(path, dtype=np.float32)
    h, w = int(grid_map.shape[0]), int(grid_map.shape[1])
    if h <= 0 or w <= 0:
        return pts
    offsets = _get_local_offsets(_CENTER_REFINE_RADIUS_CELLS)
    half_extent = (h * float(resolution)) / 2.0
    center = np.array([half_extent, half_extent], dtype=np.float32)

    refined = pts.copy()
    passes = int(max(_CENTER_REFINE_PASSES, 1))
    for _ in range(passes):
        for i in range(1, len(pts) - 1):
            start_scale = _path2_ramp_scale(i, len(pts))
            p = refined[i]
            g = np.rint((p + center) / float(resolution)).astype(np.int32)
            gx, gy = int(g[0]), int(g[1])
            if gx < 0 or gx >= h or gy < 0 or gy >= w:
                continue
            best_score = None
            best = (gx, gy)
            for dx, dy, d2 in offsets:
                nx, ny = gx + dx, gy + dy
                if nx < 0 or nx >= h or ny < 0 or ny >= w:
                    continue
                if grid_map[nx, ny] != 0:
                    continue
                cand = (np.array([nx, ny], dtype=np.float32) * float(resolution)) - center
                anchor_pen = float(np.linalg.norm(cand - pts[i]))
                # Prefer Voronoi-like ridge + clearance while staying near original path.
                score = (
                    _CENTER_REFINE_W_CLEAR * float(clearance_map[nx, ny])
                    + (_CENTER_REFINE_W_VORO * start_scale) * float(voro_score[nx, ny])
                    - (_CENTER_REFINE_W_ANCHOR * (1.25 - 0.25 * start_scale)) * anchor_pen
                    - 1e-4 * float(d2)
                )
                if (best_score is None) or (score > best_score):
                    best_score = score
                    best = (nx, ny)
            refined[i] = (np.array(best, dtype=np.float32) * float(resolution)) - center
    return refined


def _snap_path_to_voronoi(path, grid_map, clearance_map, voro_score, resolution):
    if path is None or len(path) < 4:
        return path
    pts = np.asarray(path, dtype=np.float32)
    h, w = int(grid_map.shape[0]), int(grid_map.shape[1])
    if h <= 0 or w <= 0:
        return pts
    offsets = _get_local_offsets(_RIDGE_SNAP_RADIUS_CELLS)
    half_extent = (h * float(resolution)) / 2.0
    center = np.array([half_extent, half_extent], dtype=np.float32)
    refined = pts.copy()
    passes = int(max(_RIDGE_SNAP_PASSES, 1))

    for _ in range(passes):
        for i in range(1, len(pts) - 1):
            start_scale = _path2_ramp_scale(i, len(pts))
            p = refined[i]
            g = np.rint((p + center) / float(resolution)).astype(np.int32)
            gx, gy = int(g[0]), int(g[1])
            if gx < 0 or gx >= h or gy < 0 or gy >= w:
                continue
            best_score = None
            best = (gx, gy)
            local_offsets = offsets if i > int(_PATH2_RAMP_POINTS) else _get_local_offsets(_PATH2_START_RADIUS_CELLS)
            for dx, dy, d2 in local_offsets:
                nx, ny = gx + dx, gy + dy
                if nx < 0 or nx >= h or ny < 0 or ny >= w:
                    continue
                if grid_map[nx, ny] != 0:
                    continue
                cand = (np.array([nx, ny], dtype=np.float32) * float(resolution)) - center
                anchor_pen = float(np.linalg.norm(cand - pts[i]))
                score = (
                    (_RIDGE_SNAP_W_VORO * start_scale) * float(voro_score[nx, ny])
                    + _RIDGE_SNAP_W_CLEAR * float(clearance_map[nx, ny])
                    - (_RIDGE_SNAP_W_ANCHOR * (1.25 - 0.25 * start_scale)) * anchor_pen
                    - 1e-4 * float(d2)
                )
                if (best_score is None) or (score > best_score):
                    best_score = score
                    best = (nx, ny)
            refined[i] = (np.array(best, dtype=np.float32) * float(resolution)) - center
    return refined


def _blend_path2_entry(path1, path2, grid_map, clearance_map, voro_score, resolution):
    if path1 is None or path2 is None:
        return path2
    p1 = np.asarray(path1, dtype=np.float32)
    p2 = np.asarray(path2, dtype=np.float32)
    if len(p1) < 2 or len(p2) < 3:
        return p2

    in_dir = _normalize_vec(p1[-1] - p1[-2])
    out_dir = _normalize_vec(p2[1] - p2[0])
    if in_dir is None or out_dir is None:
        return p2
    turn0 = _turn_angle_deg(p1[-2], p2[0], p2[1])
    if turn0 <= float(_ENTRY_BLEND_TURN_DEG):
        return p2

    refined = p2.copy()
    k = int(min(max(_ENTRY_BLEND_POINTS, 1), len(p2) - 1))
    for i in range(1, k + 1):
        t = float(i) / float(k + 1)
        raw_dir = _normalize_vec(p2[i] - p2[i - 1])
        if raw_dir is None:
            raw_dir = out_dir
        blend_dir = _normalize_vec((1.0 - t) * in_dir + t * raw_dir)
        if blend_dir is None:
            continue
        seg_len = float(np.linalg.norm(p2[i] - p2[i - 1]))
        seg_len = max(seg_len, 0.8 * float(resolution))
        target = refined[i - 1] + seg_len * blend_dir
        refined[i] = _project_to_local_free(
            target=target,
            reference=p2[i],
            grid_map=grid_map,
            clearance_map=clearance_map,
            voro_score=voro_score,
            resolution=resolution,
            radius_cells=_ENTRY_BLEND_RADIUS_CELLS,
            w_voro=2.8,
            w_clear=0.6,
            w_target=0.9,
            w_ref=0.25,
        )
    return refined


def _smooth_sharp_turns(path, grid_map, clearance_map, voro_score, resolution):
    if path is None or len(path) < 4:
        return path
    pts = np.asarray(path, dtype=np.float32).copy()
    passes = int(max(_TURN_SMOOTH_PASSES, 1))
    for _ in range(passes):
        for i in range(1 + int(max(_TURN_SMOOTH_HEAD_SKIP, 0)), len(pts) - 1):
            ang = _turn_angle_deg(pts[i - 1], pts[i], pts[i + 1])
            if ang <= float(_TURN_SMOOTH_TURN_DEG):
                continue
            target = 0.5 * (pts[i - 1] + pts[i + 1])
            pts[i] = _project_to_local_free(
                target=target,
                reference=pts[i],
                grid_map=grid_map,
                clearance_map=clearance_map,
                voro_score=voro_score,
                resolution=resolution,
                radius_cells=_TURN_SMOOTH_RADIUS_CELLS,
                w_voro=_TURN_SMOOTH_W_VORO,
                w_clear=_TURN_SMOOTH_W_CLEAR,
                w_target=_TURN_SMOOTH_W_TARGET,
                w_ref=_TURN_SMOOTH_W_REF,
            )
    return pts


def _relax_path2_start(raw_path2, tuned_path2, grid_map, clearance_map, voro_score, resolution):
    if raw_path2 is None or tuned_path2 is None:
        return tuned_path2
    raw = np.asarray(raw_path2, dtype=np.float32)
    tuned = np.asarray(tuned_path2, dtype=np.float32).copy()
    if len(raw) < 3 or len(tuned) < 3:
        return tuned
    k = int(min(max(_PATH2_RAMP_POINTS, 1), len(tuned) - 1, len(raw) - 1))
    if k <= 0:
        return tuned
    for i in range(1, k + 1):
        t = float(i) / float(k)
        target = (1.0 - t) * raw[i] + t * tuned[i]
        tuned[i] = _project_to_local_free(
            target=target,
            reference=raw[i],
            grid_map=grid_map,
            clearance_map=clearance_map,
            voro_score=voro_score,
            resolution=resolution,
            radius_cells=1,
            w_voro=0.0,
            w_clear=0.35,
            w_target=1.25,
            w_ref=0.35,
        )
    return tuned


def replan_path(
    grid_map,
    current_pos,
    final_goal,
    intention,
    resolution,
    sample_count=24,
    max_astar_candidates=6,
    astar_max_iter=3000,
    enforce_first_segment_inside=True,
    return_segments=False,
):
    """Algorithm 1: intention-aware two-stage replanning."""
    def _format_result(path, path1=None, path2=None, subgoal=None):
        if not bool(return_segments):
            return path
        return {
            "path": path,
            "path1": path1,
            "path2": path2,
            "subgoal": subgoal,
        }

    cone_tol = max(1e-3, float(resolution))
    if intention is None:
        path0 = _astar_with_retry(grid_map, current_pos, final_goal, resolution, astar_max_iter)
        return _format_result(path0, path1=path0, path2=None, subgoal=None)

    intention_local = dict(intention)
    intention_local["apex"] = np.asarray(current_pos, dtype=np.float32)

    h = max(float(intention_local["h"]), 1e-3)
    r = max(float(intention_local["r"]), 1e-3)
    half_extent = (grid_map.shape[0] * resolution) / 2.0

    # Sample base points at map resolution to approximate "all feasible points on cone base".
    dense_n = int(max(sample_count, np.ceil((2.0 * r) / max(resolution, 1e-6)) + 1))
    ts = np.linspace(-r, r, max(3, dense_n), dtype=np.float32)

    apex = np.asarray(intention_local["apex"], dtype=np.float32)
    u_vec = np.asarray(intention_local["u"], dtype=np.float32)
    v_vec = np.asarray(intention_local["v"], dtype=np.float32)
    base_center = apex + (h * u_vec)
    pts = base_center[None, :] + ts[:, None] * v_vec[None, :]
    idx = np.rint((pts + half_extent) / resolution).astype(np.int32)
    valid = (
        (idx[:, 0] >= 0)
        & (idx[:, 0] < grid_map.shape[0])
        & (idx[:, 1] >= 0)
        & (idx[:, 1] < grid_map.shape[1])
    )
    if not np.any(valid):
        return None
    idx_v = idx[valid]
    pts_v = pts[valid]
    free = grid_map[idx_v[:, 0], idx_v[:, 1]] == 0
    if not np.any(free):
        return None
    idx_f = idx_v[free]
    pts_f = pts_v[free].astype(np.float32, copy=False)

    # De-duplicate by grid cell while preserving first occurrence order.
    flat = (idx_f[:, 0] * grid_map.shape[1]) + idx_f[:, 1]
    _, first_idx = np.unique(flat, return_index=True)
    keep = np.sort(first_idx)
    candidates = pts_f[keep]

    # Algorithm 1: choose feasible base point closest to final goal.
    final_goal_arr = np.asarray(final_goal, dtype=np.float32)
    d2 = np.sum((candidates - final_goal_arr[None, :]) ** 2, axis=1)
    # Paper-consistent subgoal selection order: evaluate feasible base points
    # from nearest-to-goal to farthest without heuristic budget truncation.
    order_full = np.argsort(d2)

    clearance_map = _build_clearance_map(grid_map, resolution)
    voro_score = _build_voronoi_edge_score(clearance_map, resolution)

    constrained_base = None
    constrained_start_free = False
    if enforce_first_segment_inside:
        constrained_base = _constrained_map_by_intention(
            grid_map,
            intention_local,
            resolution,
            margin=cone_tol,
        )
        constrained_base = np.array(constrained_base, copy=False)

    grid_size = int(grid_map.shape[0])
    sidx = tuple(world_to_grid(current_pos, resolution, grid_size))
    if enforce_first_segment_inside:
        constrained_start_free = bool(constrained_base[sidx] == 0)

    def _try_candidates(order_idx):
        for k in order_idx:
            subgoal = candidates[int(k)]

            first_map = grid_map
            if enforce_first_segment_inside:
                gidx = tuple(world_to_grid(subgoal, resolution, grid_size))
                if constrained_start_free and bool(constrained_base[gidx] == 0):
                    # Fast path: no patching needed, reuse shared constrained map.
                    first_map = constrained_base
                else:
                    # Numerical boundary case: patch start/goal cells only when needed.
                    first_map = np.array(constrained_base, copy=True)
                    first_map[sidx] = 0
                    first_map[gidx] = 0

            path1 = _astar_with_retry(first_map, current_pos, subgoal, resolution, astar_max_iter)
            if path1 is None or len(path1) == 0:
                continue

            path2 = _astar_with_voronoi_guidance_retry(
                grid_map,
                subgoal,
                final_goal,
                resolution,
                astar_max_iter,
                clearance_map,
                voro_score,
            )
            if path2 is None or len(path2) == 0:
                continue
            path2_raw = np.asarray(path2, dtype=np.float32)
            path2 = _refine_to_centerline(
                path2,
                grid_map,
                clearance_map,
                voro_score,
                resolution,
            )
            path2 = _snap_path_to_voronoi(
                path2,
                grid_map,
                clearance_map,
                voro_score,
                resolution,
            )
            path2 = _smooth_sharp_turns(
                path2,
                grid_map,
                clearance_map,
                voro_score,
                resolution,
            )
            path2 = _relax_path2_start(
                path2_raw,
                path2,
                grid_map,
                clearance_map,
                voro_score,
                resolution,
            )

            best_path = np.vstack((path1, path2[1:]))
            return (
                np.asarray(best_path, dtype=np.float32),
                np.asarray(path1, dtype=np.float32),
                np.asarray(path2, dtype=np.float32),
                np.asarray(subgoal, dtype=np.float32),
            )
        return None, None, None, None

    best_path, path1_raw, path2_raw, subgoal_raw = _try_candidates(order_full.tolist())
    if best_path is not None:
        return _format_result(best_path, path1=path1_raw, path2=path2_raw, subgoal=subgoal_raw)

    return None
