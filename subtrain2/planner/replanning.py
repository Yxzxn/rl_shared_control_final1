import heapq
import math
import numpy as np
import scipy.ndimage as ndimage
import zlib
from skimage.morphology import skeletonize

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
_CENTER_REFINE_W_VORO = 1.2
_CENTER_REFINE_W_ANCHOR = 0.55
_CENTER_REFINE_RIDGE_MIN_CLEAR = 0.12
_RIDGE_SNAP_RADIUS_CELLS = 3
_RIDGE_SNAP_PASSES = 1
_RIDGE_SNAP_W_VORO = 2.2
_RIDGE_SNAP_W_CLEAR = 0.55
_RIDGE_SNAP_W_ANCHOR = 0.22
_ENTRY_BLEND_POINTS = 6
_ENTRY_BLEND_TURN_DEG = 28.0
_ENTRY_BLEND_RADIUS_CELLS = 3
_TURN_SMOOTH_PASSES = 2
_TURN_SMOOTH_TURN_DEG = 52.0
_TURN_SMOOTH_RADIUS_CELLS = 2
_TURN_SMOOTH_W_VORO = 0.8
_TURN_SMOOTH_W_CLEAR = 0.4
_TURN_SMOOTH_W_TARGET = 1.45
_TURN_SMOOTH_W_REF = 0.95
_TURN_SMOOTH_HEAD_SKIP = 10
_PATH2_SOFT_START_POINTS = 20
_PATH2_SOFT_START_RADIUS_CELLS = 2
_PATH2_SOFT_START_MIN_SCALE = 0.82
_PATH2_SOFT_START_POWER = 1.35
_PATH2_HEAD_KEEP_POINTS = 16
_PATH2_CENTER_MERGE_CLEAR_THRESH = 0.50
_NARROW_MID_CLEAR_THRESH = 0.50
_NARROW_MID_HEAD_SKIP = 22
_NARROW_MID_TAIL_SKIP = 6
_NARROW_MID_RADIUS_CELLS = 2
_NARROW_MID_W_VORO = 1.30
_NARROW_MID_W_CLEAR = 0.80
_NARROW_MID_W_TARGET = 1.30
_NARROW_MID_W_REF = 1.20

_REPLAN_CACHE = {}
_REPLAN_CACHE_MAX = 64
_REPLAN_CACHE_HEAD_SKIP = 20
_REPLAN_CACHE_CLEAR_THRESH = 0.45
_REPLAN_CACHE_MERGE_MAX_DIST_M = 0.35
_REPLAN_CACHE_MAX_STRETCH = 1.01

# GVD-style planner cache (map-level, lightweight).
_GVD_CACHE = {}
_GVD_CACHE_MAX = 64
_GVD_TREE_CACHE = {}
_GVD_TREE_CACHE_MAX = 96
_GVD_MIN_CLEAR = 0.14
_GVD_SNAP_SEARCH_RADIUS_CELLS = 28
_GVD_CONNECT_MAX_ITER_SCALE = 0.65
_GVD_HEAD_KEEP_POINTS = 24
_GVD_ENABLE_FOR_PATH2 = True

_SHARP_FIX_TURN_DEG = 110.0
_SHARP_FIX_HEAD_SKIP = 18
_SHARP_FIX_RADIUS_CELLS = 2
_SHARP_FIX_W_VORO = 0.70
_SHARP_FIX_W_CLEAR = 0.50
_SHARP_FIX_W_TARGET = 1.35
_SHARP_FIX_W_REF = 0.90

# Deterministic centerline tracing on reverse potential (for path2 convergence).
_POT_GOAL_RADIUS_CELLS = 2
_POT_TRACE_MAX_STEPS_FACTOR = 10.0
_POT_TRACE_W_CLEAR_TIE = 0.040
_POT_TRACE_W_VORO_TIE = 0.020
_POT_TRACE_W_TURN = 0.32

# Mild curvature smoothing after centerline tracing.
_CURVE_SMOOTH_PASSES = 4
_CURVE_SMOOTH_HEAD_SKIP = 10
_CURVE_SMOOTH_TAIL_SKIP = 3
_CURVE_SMOOTH_RADIUS_CELLS = 3
_CURVE_SMOOTH_W_VORO = 0.65
_CURVE_SMOOTH_W_CLEAR = 0.55
_CURVE_SMOOTH_W_TARGET = 1.45
_CURVE_SMOOTH_W_REF = 0.92

# Aggressive Voronoi-guided weighted A* for second segment.
_VORO_PLAN_W_OBS = 1.35
_VORO_PLAN_W_NOTRIDGE = 1.55
_VORO_PLAN_W_LOWCLEAR = 0.90
_VORO_PLAN_SIGMA_M = 0.23
_VORO_PLAN_PREF_CLEAR_M = 0.42

# Path1 uses the same planner family as path2 (paper-like style consistency),
# but with slightly milder corridor bias to keep short segment stable.
_PATH1_PLAN_W_OBS = 1.20
_PATH1_PLAN_W_NOTRIDGE = 1.45
_PATH1_PLAN_W_LOWCLEAR = 0.85
_PATH1_PLAN_PREF_CLEAR_M = 0.36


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
    *,
    w_obs=None,
    w_notridge=None,
    w_lowclear=None,
    pref_clear_m=None,
    near_goal_radius_cells=2.0,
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
    sigma = max(float(_VORO_PLAN_SIGMA_M), float(resolution))
    d_pref = max(float(_VORO_PLAN_PREF_CLEAR_M if pref_clear_m is None else pref_clear_m), float(resolution))
    near_goal_r = float(max(near_goal_radius_cells, 0.5))
    w_obs_v = float(_VORO_PLAN_W_OBS if w_obs is None else w_obs)
    w_notridge_v = float(_VORO_PLAN_W_NOTRIDGE if w_notridge is None else w_notridge)
    w_lowclear_v = float(_VORO_PLAN_W_LOWCLEAR if w_lowclear is None else w_lowclear)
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
            obs_pen = math.exp(-clear / sigma)
            low_clear = max(d_pref - clear, 0.0) / d_pref
            low_clear_pen = low_clear * low_clear
            ridge_pen = 1.0 - ridge
            step_pen = (
                w_obs_v * obs_pen
                + w_notridge_v * ridge_pen
                + w_lowclear_v * low_clear_pen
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
    **kwargs,
):
    path = _astar_with_voronoi_guidance(
        grid_map,
        start,
        goal,
        resolution,
        max_iter,
        clearance_map,
        voro_score,
        **kwargs,
    )
    if path is not None and len(path) > 0:
        return path
    return _astar_with_retry(grid_map, start, goal, resolution, max_iter)


def _build_goal_reverse_potential(
    grid_map,
    goal,
    resolution,
    clearance_map,
    voro_score,
):
    grid_map = np.asarray(grid_map, dtype=np.uint8)
    h, w = grid_map.shape
    if h <= 0 or w <= 0:
        return None, None
    goal_idx = tuple(world_to_grid(goal, resolution, h))
    if grid_map[goal_idx] == 1:
        return None, None

    sigma = max(float(_VORO_PLAN_SIGMA_M), float(resolution))
    d_pref = max(float(_VORO_PLAN_PREF_CLEAR_M), float(resolution))
    inf = np.float32(1e15)
    potential = np.full((h, w), inf, dtype=np.float32)
    parent_x = np.full((h, w), -1, dtype=np.int16)
    parent_y = np.full((h, w), -1, dtype=np.int16)

    gx, gy = int(goal_idx[0]), int(goal_idx[1])
    potential[gx, gy] = 0.0
    open_set = [(0.0, gx, gy)]
    it = 0
    max_it = int(max(20000, h * w * 12))

    while open_set and it < max_it:
        it += 1
        c, cx, cy = heapq.heappop(open_set)
        if c > float(potential[cx, cy]) + 1e-8:
            continue

        for dx, dy, move_cost in _ASTAR_NEIGHBORS:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or nx >= h or ny < 0 or ny >= w:
                continue
            if grid_map[nx, ny] == 1:
                continue
            clear = float(clearance_map[nx, ny])
            ridge = float(voro_score[nx, ny])
            obs_pen = math.exp(-clear / sigma)
            low_clear = max(d_pref - clear, 0.0) / d_pref
            low_clear_pen = low_clear * low_clear
            ridge_pen = 1.0 - ridge
            step_pen = (
                _VORO_PLAN_W_OBS * obs_pen
                + _VORO_PLAN_W_NOTRIDGE * ridge_pen
                + _VORO_PLAN_W_LOWCLEAR * low_clear_pen
            )
            step = float(move_cost) * (1.0 + float(step_pen)) + 1e-6 * float(nx + 0.001 * ny)
            nc = float(c) + step
            if nc + 1e-8 < float(potential[nx, ny]):
                potential[nx, ny] = nc
                parent_x[nx, ny] = np.int16(cx)
                parent_y[nx, ny] = np.int16(cy)
                heapq.heappush(open_set, (nc, nx, ny))
    return potential, goal_idx, parent_x, parent_y


def _trace_path2_on_potential(
    grid_map,
    start,
    goal_idx,
    resolution,
    potential,
    parent_x,
    parent_y,
    clearance_map,
    voro_score,
):
    grid_map = np.asarray(grid_map, dtype=np.uint8)
    h, w = grid_map.shape
    if h <= 0 or w <= 0 or potential is None or goal_idx is None:
        return None

    sidx = tuple(world_to_grid(start, resolution, h))
    if grid_map[sidx] == 1:
        return None
    if not np.isfinite(float(potential[sidx])):
        return None

    gx, gy = int(goal_idx[0]), int(goal_idx[1])
    cx, cy = int(sidx[0]), int(sidx[1])
    path_idx = [(cx, cy)]
    visited = {(cx, cy)}
    max_steps = int(max(200, _POT_TRACE_MAX_STEPS_FACTOR * float(h + w)))

    for _ in range(max_steps):
        if math.hypot(cx - gx, cy - gy) <= float(_POT_GOAL_RADIUS_CELLS):
            arr = np.asarray(path_idx, dtype=np.float32)
            center = float(h // 2)
            return (arr - center) * float(resolution)

        nx = int(parent_x[cx, cy])
        ny = int(parent_y[cx, cy])
        if nx < 0 or ny < 0:
            return None
        if nx >= h or ny >= w:
            return None
        if grid_map[nx, ny] == 1:
            return None
        if (nx, ny) in visited:
            return None

        cx, cy = nx, ny
        path_idx.append((cx, cy))
        visited.add((cx, cy))

    return None


def _segment_collision_free(p0, p1, grid_map, resolution):
    p0 = np.asarray(p0, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    d = float(np.linalg.norm(p1 - p0))
    if d <= 1e-8:
        return True
    n = int(max(2, np.ceil(d / max(0.5 * float(resolution), 1e-6)) + 1))
    pts = np.linspace(p0, p1, n, dtype=np.float32)
    h = int(grid_map.shape[0])
    half = (h * float(resolution)) / 2.0
    g = np.rint((pts + half) / float(resolution)).astype(np.int32)
    g[:, 0] = np.clip(g[:, 0], 0, h - 1)
    g[:, 1] = np.clip(g[:, 1], 0, h - 1)
    return bool(np.all(grid_map[g[:, 0], g[:, 1]] == 0))


def _shortcut_path_by_los(path, grid_map, resolution, max_skip=18):
    if path is None or len(path) < 4:
        return path
    pts = np.asarray(path, dtype=np.float32)
    out = [pts[0]]
    i = 0
    n = len(pts)
    max_skip = int(max(2, max_skip))
    while i < (n - 1):
        upper = min(n - 1, i + max_skip)
        chosen = i + 1
        for j in range(upper, i + 1, -1):
            if _segment_collision_free(pts[i], pts[j], grid_map, resolution):
                chosen = j
                break
        out.append(pts[chosen])
        i = chosen
    return np.asarray(out, dtype=np.float32)


def _resample_polyline(path, step):
    if path is None or len(path) < 2:
        return path
    pts = np.asarray(path, dtype=np.float32)
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(d)))
    total = float(cum[-1])
    if total <= 1e-8:
        return np.asarray([pts[0], pts[-1]], dtype=np.float32)
    s = float(max(step, 1e-4))
    tgt = np.arange(0.0, total, s, dtype=np.float32)
    if len(tgt) == 0 or abs(float(tgt[-1]) - total) > 1e-6:
        tgt = np.concatenate((tgt, np.asarray([total], dtype=np.float32)))
    out = []
    j = 0
    for t in tgt:
        while j < (len(cum) - 2) and cum[j + 1] < float(t):
            j += 1
        c0 = float(cum[j])
        c1 = float(cum[j + 1])
        if c1 <= c0 + 1e-9:
            out.append(pts[j].copy())
            continue
        a = float((float(t) - c0) / (c1 - c0))
        out.append((1.0 - a) * pts[j] + a * pts[j + 1])
    return np.asarray(out, dtype=np.float32)


def _merge_path2_head_with_tree(raw_path, tree_path, resolution, keep_points=20):
    if raw_path is None:
        return tree_path
    if tree_path is None:
        return raw_path
    raw = np.asarray(raw_path, dtype=np.float32)
    tree = np.asarray(tree_path, dtype=np.float32)
    if len(raw) < 3 or len(tree) < 3:
        return raw
    k = int(min(max(keep_points, 1), len(raw) - 1))
    best_d = float("inf")
    best_i = None
    best_j = None
    for i in range(k - 1, len(raw)):
        d = np.linalg.norm(tree - raw[i][None, :], axis=1)
        j = int(np.argmin(d))
        dj = float(d[j])
        if dj < best_d:
            best_d = dj
            best_i = i
            best_j = j
        if dj <= (2.0 * float(resolution)):
            break

    # If no reasonable merge point is found, use tree to preserve convergence.
    if best_i is None or best_j is None or best_d > (6.0 * float(resolution)):
        return tree.astype(np.float32)

    merged = np.vstack((raw[: best_i + 1], tree[best_j + 1 :])) if (best_j + 1) < len(tree) else raw[: best_i + 1]
    if len(merged) < 2:
        return tree.astype(np.float32)
    return merged.astype(np.float32)


def _path_clearance_p10(path, clearance_map, resolution):
    if path is None or len(path) == 0:
        return 0.0
    pts = np.asarray(path, dtype=np.float32)
    h = int(clearance_map.shape[0])
    half = (h * float(resolution)) / 2.0
    g = np.rint((pts + half) / float(resolution)).astype(np.int32)
    g[:, 0] = np.clip(g[:, 0], 0, h - 1)
    g[:, 1] = np.clip(g[:, 1], 0, h - 1)
    c = clearance_map[g[:, 0], g[:, 1]]
    if c.size == 0:
        return 0.0
    return float(np.percentile(c, 10.0))


def _polyline_length(path):
    p = np.asarray(path, dtype=np.float32)
    if len(p) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def _replan_cache_key(grid_map, final_goal, resolution):
    h = int(grid_map.shape[0])
    goal_idx = world_to_grid(final_goal, resolution, h)
    sig = int(zlib.adler32(np.asarray(grid_map, dtype=np.uint8).tobytes()) & 0xFFFFFFFF)
    return (sig, h, int(goal_idx[0]), int(goal_idx[1]), float(resolution))


def _cache_get_path(key):
    val = _REPLAN_CACHE.get(key)
    if val is None:
        return None
    return np.asarray(val, dtype=np.float32)


def _cache_put_path(key, path):
    if path is None or len(path) < 8:
        return
    _REPLAN_CACHE[key] = np.asarray(path, dtype=np.float32).copy()
    if len(_REPLAN_CACHE) > int(_REPLAN_CACHE_MAX):
        first = next(iter(_REPLAN_CACHE.keys()))
        _REPLAN_CACHE.pop(first, None)


def _merge_with_cached_path(path, cached, grid_map, resolution):
    if path is None or cached is None:
        return path
    p = np.asarray(path, dtype=np.float32)
    c = np.asarray(cached, dtype=np.float32)
    if len(p) < 6 or len(c) < 6:
        return p
    hs = int(min(max(_REPLAN_CACHE_HEAD_SKIP, 1), len(p) - 2))
    best = None
    for i in range(hs, len(p)):
        d = np.linalg.norm(c - p[i][None, :], axis=1)
        j = int(np.argmin(d))
        dj = float(d[j])
        if dj > float(_REPLAN_CACHE_MERGE_MAX_DIST_M):
            continue
        if not _segment_collision_free(p[i], c[j], grid_map, resolution):
            continue
        best = (i, j, dj)
        break
    if best is None:
        return p
    i, j, _ = best
    merged = np.vstack((p[: i + 1], c[j + 1 :])) if (j + 1) < len(c) else p[: i + 1]
    if len(merged) < 2:
        return p
    if _polyline_length(merged) > float(_REPLAN_CACHE_MAX_STRETCH) * max(_polyline_length(p), 1e-6):
        return p
    return np.asarray(merged, dtype=np.float32)


def _concat_paths(parts):
    out = []
    for p in parts:
        if p is None:
            continue
        arr = np.asarray(p, dtype=np.float32)
        if len(arr) == 0:
            continue
        if len(out) == 0:
            out.append(arr)
            continue
        if np.linalg.norm(out[-1][-1] - arr[0]) <= 1e-6:
            out.append(arr[1:])
        else:
            out.append(arr)
    if len(out) == 0:
        return None
    merged = np.vstack(out)
    if len(merged) <= 1:
        return None
    return np.asarray(merged, dtype=np.float32)


def _grid_to_world(path_idx, resolution, grid_size):
    arr = np.asarray(path_idx, dtype=np.float32)
    center = float(grid_size // 2)
    return (arr - center) * float(resolution)


def _gvd_map_key(grid_map, resolution):
    h = int(grid_map.shape[0])
    sig = int(zlib.adler32(np.asarray(grid_map, dtype=np.uint8).tobytes()) & 0xFFFFFFFF)
    return (sig, h, float(resolution))


def _gvd_cache_get_or_build(grid_map, clearance_map, voro_score, resolution):
    key = _gvd_map_key(grid_map, resolution)
    val = _GVD_CACHE.get(key)
    if val is not None:
        return val

    clear = np.asarray(clearance_map, dtype=np.float32)
    free = np.asarray(grid_map, dtype=np.uint8) == 0
    local_max = clear >= (ndimage.maximum_filter(clear, size=3, mode="nearest") - 1e-6)
    min_clear = float(max(_GVD_MIN_CLEAR, 2.0 * float(resolution)))
    ridge_seed = local_max & free & (clear >= min_clear)
    ridge = np.asarray(skeletonize(ridge_seed), dtype=bool) & free

    if int(np.count_nonzero(ridge)) < 32:
        # Fallback: use high-score Voronoi pixels when ridge is too sparse.
        q = float(np.percentile(voro_score[free], 78.0)) if np.any(free) else 0.0
        ridge_seed = (voro_score >= q) & free
        ridge = np.asarray(skeletonize(ridge_seed), dtype=bool) & free

    if int(np.count_nonzero(ridge)) < 32:
        # Last fallback: allow a lightly expanded seed before thinning.
        ridge_seed = ndimage.binary_dilation(ridge_seed, iterations=1) & free
        ridge = np.asarray(skeletonize(ridge_seed), dtype=bool) & free

    data = {
        "ridge": np.asarray(ridge, dtype=bool),
    }
    _GVD_CACHE[key] = data
    if len(_GVD_CACHE) > int(_GVD_CACHE_MAX):
        first = next(iter(_GVD_CACHE.keys()))
        _GVD_CACHE.pop(first, None)
    return data


def _nearest_ridge_cell(point, ridge_mask, grid_map, clearance_map, resolution, dist_map=None):
    h, w = int(grid_map.shape[0]), int(grid_map.shape[1])
    g = world_to_grid(point, resolution, h)
    gx, gy = int(g[0]), int(g[1])
    gx = int(np.clip(gx, 0, h - 1))
    gy = int(np.clip(gy, 0, w - 1))

    if bool(ridge_mask[gx, gy]) and int(grid_map[gx, gy]) == 0:
        if dist_map is None or np.isfinite(float(dist_map[gx, gy])):
            return (gx, gy)

    # Prefer ridge nodes connected to current goal tree when available.
    if dist_map is not None and np.isfinite(float(dist_map[gx, gy])) and int(grid_map[gx, gy]) == 0:
        return (gx, gy)

    r = int(max(_GVD_SNAP_SEARCH_RADIUS_CELLS, 4))
    offsets = _get_local_offsets(r)
    best = None
    best_score = None
    for dx, dy, d2 in offsets:
        nx, ny = gx + dx, gy + dy
        if nx < 0 or nx >= h or ny < 0 or ny >= w:
            continue
        if int(grid_map[nx, ny]) != 0:
            continue
        if not bool(ridge_mask[nx, ny]):
            continue
        if dist_map is not None and (not np.isfinite(float(dist_map[nx, ny]))):
            continue
        dist = math.sqrt(float(d2)) * float(resolution)
        score = -dist + 0.01 * float(clearance_map[nx, ny])
        if (best_score is None) or (score > best_score):
            best_score = score
            best = (nx, ny)
    if best is not None:
        return best
    return (gx, gy)


def _astar_on_mask(mask, start_idx, goal_idx, max_iter=25000):
    h, w = int(mask.shape[0]), int(mask.shape[1])
    sx, sy = int(start_idx[0]), int(start_idx[1])
    gx, gy = int(goal_idx[0]), int(goal_idx[1])
    if sx < 0 or sx >= h or sy < 0 or sy >= w:
        return None
    if gx < 0 or gx >= h or gy < 0 or gy >= w:
        return None
    if not bool(mask[sx, sy]) or not bool(mask[gx, gy]):
        return None
    if sx == gx and sy == gy:
        return np.asarray([[sx, sy]], dtype=np.int32)

    def _h(x, y):
        return math.hypot(x - gx, y - gy)

    open_set = []
    heapq.heappush(open_set, (0.0, (sx, sy)))
    came = {}
    g_score = {(sx, sy): 0.0}
    visited = set()
    steps = 0
    miter = int(max(max_iter, 2000))
    while open_set:
        steps += 1
        if steps > miter:
            break
        _, cur = heapq.heappop(open_set)
        if cur in visited:
            continue
        visited.add(cur)
        cx, cy = int(cur[0]), int(cur[1])
        if cx == gx and cy == gy:
            path = []
            cc = (cx, cy)
            while cc in came:
                path.append(cc)
                cc = came[cc]
            path.append((sx, sy))
            path.reverse()
            return np.asarray(path, dtype=np.int32)
        gc = float(g_score[cur])
        for dx, dy, mv in _ASTAR_NEIGHBORS:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or nx >= h or ny < 0 or ny >= w:
                continue
            if not bool(mask[nx, ny]):
                continue
            nk = (nx, ny)
            ng = gc + float(mv)
            if ng < g_score.get(nk, np.inf):
                g_score[nk] = ng
                came[nk] = (cx, cy)
                heapq.heappush(open_set, (ng + _h(nx, ny), nk))
    return None


def _gvd_tree_key(grid_map, resolution, goal_r):
    mk = _gvd_map_key(grid_map, resolution)
    return (mk[0], mk[1], mk[2], int(goal_r[0]), int(goal_r[1]))


def _build_ridge_goal_tree(ridge_mask, goal_r, clearance_map):
    h, w = int(ridge_mask.shape[0]), int(ridge_mask.shape[1])
    gx, gy = int(goal_r[0]), int(goal_r[1])
    if gx < 0 or gx >= h or gy < 0 or gy >= w:
        return None, None, None
    if not bool(ridge_mask[gx, gy]):
        return None, None, None

    inf = np.float32(1e15)
    dist = np.full((h, w), inf, dtype=np.float32)
    parent_x = np.full((h, w), -1, dtype=np.int16)
    parent_y = np.full((h, w), -1, dtype=np.int16)
    dist[gx, gy] = 0.0
    q = [(0.0, gx, gy)]
    max_it = int(max(20000, h * w * 12))
    it = 0
    while q and it < max_it:
        it += 1
        dcur, cx, cy = heapq.heappop(q)
        if dcur > float(dist[cx, cy]) + 1e-8:
            continue
        for dx, dy, mv in _ASTAR_NEIGHBORS:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or nx >= h or ny < 0 or ny >= w:
                continue
            if not bool(ridge_mask[nx, ny]):
                continue
            # mild tie-break: prefer higher clearance on ridge.
            clear = float(clearance_map[nx, ny])
            penalty = 0.03 / max(clear, 1e-3)
            nd = float(dcur) + float(mv) + float(penalty)
            if nd + 1e-8 < float(dist[nx, ny]):
                dist[nx, ny] = nd
                parent_x[nx, ny] = np.int16(cx)
                parent_y[nx, ny] = np.int16(cy)
                heapq.heappush(q, (nd, nx, ny))
    return dist, parent_x, parent_y


def _trace_ridge_tree_path(start_r, goal_r, parent_x, parent_y):
    if parent_x is None or parent_y is None:
        return None
    sx, sy = int(start_r[0]), int(start_r[1])
    gx, gy = int(goal_r[0]), int(goal_r[1])
    path = [(sx, sy)]
    visited = {(sx, sy)}
    max_steps = int(max(300, 6 * (parent_x.shape[0] + parent_x.shape[1])))
    cx, cy = sx, sy
    for _ in range(max_steps):
        if cx == gx and cy == gy:
            return np.asarray(path, dtype=np.int32)
        nx = int(parent_x[cx, cy])
        ny = int(parent_y[cx, cy])
        if nx < 0 or ny < 0:
            return None
        if (nx, ny) in visited:
            return None
        path.append((nx, ny))
        visited.add((nx, ny))
        cx, cy = nx, ny
    return None


def _plan_path2_gvd(grid_map, subgoal, final_goal, resolution, astar_max_iter, clearance_map, voro_score):
    cache = _gvd_cache_get_or_build(grid_map, clearance_map, voro_score, resolution)
    ridge = np.asarray(cache["ridge"], dtype=bool)
    h = int(grid_map.shape[0])

    g_r = _nearest_ridge_cell(final_goal, ridge, grid_map, clearance_map, resolution)

    tree_key = _gvd_tree_key(grid_map, resolution, g_r)
    tree_val = _GVD_TREE_CACHE.get(tree_key)
    if tree_val is None:
        dist_map, parent_x, parent_y = _build_ridge_goal_tree(ridge, g_r, clearance_map)
        tree_val = (dist_map, parent_x, parent_y)
        _GVD_TREE_CACHE[tree_key] = tree_val
        if len(_GVD_TREE_CACHE) > int(_GVD_TREE_CACHE_MAX):
            first = next(iter(_GVD_TREE_CACHE.keys()))
            _GVD_TREE_CACHE.pop(first, None)
    else:
        dist_map, parent_x, parent_y = tree_val

    s_r = _nearest_ridge_cell(subgoal, ridge, grid_map, clearance_map, resolution, dist_map=dist_map)

    ridge_path_idx = None
    if dist_map is not None and np.isfinite(float(dist_map[s_r[0], s_r[1]])):
        ridge_path_idx = _trace_ridge_tree_path(s_r, g_r, parent_x, parent_y)
    if ridge_path_idx is None or len(ridge_path_idx) == 0:
        ridge_path_idx = _astar_on_mask(ridge, s_r, g_r, max_iter=max(int(10 * astar_max_iter), 12000))
        if ridge_path_idx is None or len(ridge_path_idx) == 0:
            # fallback to existing planner when skeleton graph is disconnected.
            return _astar_with_voronoi_guidance_retry(
                grid_map,
                subgoal,
                final_goal,
                resolution,
                astar_max_iter,
                clearance_map,
                voro_score,
            )

    s_r_w = _grid_to_world(np.asarray([s_r], dtype=np.int32), resolution, h)[0]
    g_r_w = _grid_to_world(np.asarray([g_r], dtype=np.int32), resolution, h)[0]
    ridge_world = _grid_to_world(ridge_path_idx, resolution, h)

    max_conn_iter = int(max(800, float(astar_max_iter) * float(_GVD_CONNECT_MAX_ITER_SCALE)))
    conn1 = None
    if np.linalg.norm(np.asarray(subgoal, dtype=np.float32) - s_r_w) > (1.6 * float(resolution)):
        conn1 = _astar_with_retry(grid_map, subgoal, s_r_w, resolution, max_conn_iter)
    else:
        conn1 = np.asarray([np.asarray(subgoal, dtype=np.float32), s_r_w], dtype=np.float32)

    conn2 = None
    if np.linalg.norm(g_r_w - np.asarray(final_goal, dtype=np.float32)) > (1.6 * float(resolution)):
        conn2 = _astar_with_retry(grid_map, g_r_w, final_goal, resolution, max_conn_iter)
    else:
        conn2 = np.asarray([g_r_w, np.asarray(final_goal, dtype=np.float32)], dtype=np.float32)

    path2 = _concat_paths([conn1, ridge_world, conn2])
    if path2 is None or len(path2) < 2:
        return _astar_with_voronoi_guidance_retry(
            grid_map,
            subgoal,
            final_goal,
            resolution,
            astar_max_iter,
            clearance_map,
            voro_score,
        )
    return np.asarray(path2, dtype=np.float32)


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


def _path2_soft_start_scale(point_idx):
    rel_lin = float(np.clip((point_idx - 1) / max(float(_PATH2_SOFT_START_POINTS), 1.0), 0.0, 1.0))
    rel = rel_lin ** float(max(_PATH2_SOFT_START_POWER, 1.0))
    return float(_PATH2_SOFT_START_MIN_SCALE + (1.0 - _PATH2_SOFT_START_MIN_SCALE) * rel)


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
            start_scale = _path2_soft_start_scale(i)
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
                    - (_CENTER_REFINE_W_ANCHOR * (1.15 - 0.15 * start_scale)) * anchor_pen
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
            start_scale = _path2_soft_start_scale(i)
            p = refined[i]
            g = np.rint((p + center) / float(resolution)).astype(np.int32)
            gx, gy = int(g[0]), int(g[1])
            if gx < 0 or gx >= h or gy < 0 or gy >= w:
                continue
            best_score = None
            best = (gx, gy)
            local_offsets = (
                offsets if i > int(_PATH2_SOFT_START_POINTS) else _get_local_offsets(_PATH2_SOFT_START_RADIUS_CELLS)
            )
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
                    - (_RIDGE_SNAP_W_ANCHOR * (1.15 - 0.15 * start_scale)) * anchor_pen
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


def _fix_very_sharp_turns(path, grid_map, clearance_map, voro_score, resolution):
    if path is None or len(path) < 5:
        return path
    pts = np.asarray(path, dtype=np.float32).copy()
    hs = int(max(_SHARP_FIX_HEAD_SKIP, 0))
    for i in range(1 + hs, len(pts) - 1):
        ang = _turn_angle_deg(pts[i - 1], pts[i], pts[i + 1])
        if ang <= float(_SHARP_FIX_TURN_DEG):
            continue
        target = 0.5 * (pts[i - 1] + pts[i + 1])
        pts[i] = _project_to_local_free(
            target=target,
            reference=pts[i],
            grid_map=grid_map,
            clearance_map=clearance_map,
            voro_score=voro_score,
            resolution=resolution,
            radius_cells=_SHARP_FIX_RADIUS_CELLS,
            w_voro=_SHARP_FIX_W_VORO,
            w_clear=_SHARP_FIX_W_CLEAR,
            w_target=_SHARP_FIX_W_TARGET,
            w_ref=_SHARP_FIX_W_REF,
        )
    return pts


def _smooth_path2_curvature(path, grid_map, clearance_map, voro_score, resolution):
    if path is None or len(path) < 6:
        return path
    pts = np.asarray(path, dtype=np.float32).copy()
    passes = int(max(_CURVE_SMOOTH_PASSES, 0))
    if passes <= 0:
        return pts
    head = int(max(_CURVE_SMOOTH_HEAD_SKIP, 0))
    tail = int(max(_CURVE_SMOOTH_TAIL_SKIP, 0))
    n = len(pts)
    end_i = max(n - 1 - tail, 1)
    for _ in range(passes):
        ref = pts.copy()
        for i in range(1 + head, end_i):
            if i - 1 < 0 or i + 1 >= n:
                continue
            target = 0.25 * ref[i - 1] + 0.50 * ref[i] + 0.25 * ref[i + 1]
            pts[i] = _project_to_local_free(
                target=target,
                reference=ref[i],
                grid_map=grid_map,
                clearance_map=clearance_map,
                voro_score=voro_score,
                resolution=resolution,
                radius_cells=_CURVE_SMOOTH_RADIUS_CELLS,
                w_voro=_CURVE_SMOOTH_W_VORO,
                w_clear=_CURVE_SMOOTH_W_CLEAR,
                w_target=_CURVE_SMOOTH_W_TARGET,
                w_ref=_CURVE_SMOOTH_W_REF,
            )
    return pts


def _snap_narrow_mid_segment(path, grid_map, clearance_map, voro_score, resolution):
    if path is None or len(path) < 8:
        return path
    pts = np.asarray(path, dtype=np.float32).copy()
    ref = pts.copy()
    h = int(grid_map.shape[0])
    half = (h * float(resolution)) / 2.0
    n = len(pts)
    hs = int(max(_NARROW_MID_HEAD_SKIP, 1))
    ts = int(max(_NARROW_MID_TAIL_SKIP, 1))
    hs = min(hs, max(n - 2, 1))
    end_i = max(n - 1 - ts, hs + 1)
    for i in range(hs, end_i):
        g = np.rint((ref[i] + half) / float(resolution)).astype(np.int32)
        gx = int(np.clip(g[0], 0, h - 1))
        gy = int(np.clip(g[1], 0, h - 1))
        if float(clearance_map[gx, gy]) > float(_NARROW_MID_CLEAR_THRESH):
            continue
        target = 0.5 * (ref[i - 1] + ref[i + 1])
        pts[i] = _project_to_local_free(
            target=target,
            reference=ref[i],
            grid_map=grid_map,
            clearance_map=clearance_map,
            voro_score=voro_score,
            resolution=resolution,
            radius_cells=_NARROW_MID_RADIUS_CELLS,
            w_voro=_NARROW_MID_W_VORO,
            w_clear=_NARROW_MID_W_CLEAR,
            w_target=_NARROW_MID_W_TARGET,
            w_ref=_NARROW_MID_W_REF,
        )
    return pts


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
    cache_key = _replan_cache_key(grid_map, final_goal, resolution)
    goal_potential, goal_idx, goal_parent_x, goal_parent_y = _build_goal_reverse_potential(
        grid_map,
        final_goal,
        resolution,
        clearance_map,
        voro_score,
    )

    constrained_base = None
    constrained_clearance_map = None
    constrained_voro_score = None
    constrained_start_free = False
    if enforce_first_segment_inside:
        constrained_base = _constrained_map_by_intention(
            grid_map,
            intention_local,
            resolution,
            margin=cone_tol,
        )
        constrained_base = np.array(constrained_base, copy=False)
        # Precompute once to limit runtime overhead when path1 uses guided planner.
        constrained_clearance_map = _build_clearance_map(constrained_base, resolution)
        constrained_voro_score = _build_voronoi_edge_score(constrained_clearance_map, resolution)

    grid_size = int(grid_map.shape[0])
    sidx = tuple(world_to_grid(current_pos, resolution, grid_size))
    if enforce_first_segment_inside:
        constrained_start_free = bool(constrained_base[sidx] == 0)

    def _try_candidates(order_idx):
        for k in order_idx:
            subgoal = candidates[int(k)]

            first_map = grid_map
            first_clearance = clearance_map
            first_voro = voro_score
            if enforce_first_segment_inside:
                gidx = tuple(world_to_grid(subgoal, resolution, grid_size))
                if constrained_start_free and bool(constrained_base[gidx] == 0):
                    # Fast path: no patching needed, reuse shared constrained map.
                    first_map = constrained_base
                    first_clearance = constrained_clearance_map
                    first_voro = constrained_voro_score
                else:
                    # Numerical boundary case: patch start/goal cells only when needed.
                    first_map = np.array(constrained_base, copy=True)
                    first_map[sidx] = 0
                    first_map[gidx] = 0
                    # Rare fallback branch: rebuild maps only when patched map differs.
                    first_clearance = _build_clearance_map(first_map, resolution)
                    first_voro = _build_voronoi_edge_score(first_clearance, resolution)

            path1 = _astar_with_voronoi_guidance_retry(
                first_map,
                current_pos,
                subgoal,
                resolution,
                astar_max_iter,
                first_clearance,
                first_voro,
                w_obs=_PATH1_PLAN_W_OBS,
                w_notridge=_PATH1_PLAN_W_NOTRIDGE,
                w_lowclear=_PATH1_PLAN_W_LOWCLEAR,
                pref_clear_m=_PATH1_PLAN_PREF_CLEAR_M,
                near_goal_radius_cells=1.0,
            )
            if path1 is None or len(path1) == 0:
                continue
            path1 = _shortcut_path_by_los(path1, first_map, resolution, max_skip=10)
            path1 = _resample_polyline(path1, step=resolution)
            path1 = _refine_to_centerline(
                path1,
                first_map,
                first_clearance,
                first_voro,
                resolution,
            )

            if bool(_GVD_ENABLE_FOR_PATH2):
                path2_gvd = _plan_path2_gvd(
                    grid_map=grid_map,
                    subgoal=subgoal,
                    final_goal=final_goal,
                    resolution=resolution,
                    astar_max_iter=astar_max_iter,
                    clearance_map=clearance_map,
                    voro_score=voro_score,
                )
                path2_raw = _astar_with_voronoi_guidance_retry(
                    grid_map,
                    subgoal,
                    final_goal,
                    resolution,
                    astar_max_iter,
                    clearance_map,
                    voro_score,
                )
                path2 = path2_gvd
                if path2_raw is not None and len(path2_raw) > 0 and path2_gvd is not None and len(path2_gvd) > 0:
                    path2 = _merge_path2_head_with_tree(
                        raw_path=path2_raw,
                        tree_path=path2_gvd,
                        resolution=resolution,
                        keep_points=_GVD_HEAD_KEEP_POINTS,
                    )
            else:
                path2_tree = _trace_path2_on_potential(
                    grid_map=grid_map,
                    start=subgoal,
                    goal_idx=goal_idx,
                    resolution=resolution,
                    potential=goal_potential,
                    parent_x=goal_parent_x,
                    parent_y=goal_parent_y,
                    clearance_map=clearance_map,
                    voro_score=voro_score,
                )
                path2_raw = _astar_with_voronoi_guidance_retry(
                    grid_map,
                    subgoal,
                    final_goal,
                    resolution,
                    astar_max_iter,
                    clearance_map,
                    voro_score,
                )
                path2 = path2_raw
                if path2_raw is not None and len(path2_raw) > 0 and path2_tree is not None and len(path2_tree) > 0:
                    p10_clear = _path_clearance_p10(path2_raw, clearance_map, resolution)
                    if p10_clear <= float(_PATH2_CENTER_MERGE_CLEAR_THRESH):
                        path2 = _merge_path2_head_with_tree(
                            raw_path=path2_raw,
                            tree_path=path2_tree,
                            resolution=resolution,
                            keep_points=_PATH2_HEAD_KEEP_POINTS,
                        )
            if path2 is None or len(path2) == 0:
                continue
            path2 = _shortcut_path_by_los(path2, grid_map, resolution, max_skip=12)
            path2 = _resample_polyline(path2, step=resolution)
            if not bool(_GVD_ENABLE_FOR_PATH2):
                path2 = _refine_to_centerline(
                    path2,
                    grid_map,
                    clearance_map,
                    voro_score,
                    resolution,
                )
                path2 = _snap_narrow_mid_segment(
                    path2,
                    grid_map,
                    clearance_map,
                    voro_score,
                    resolution,
                )
            path2 = _smooth_path2_curvature(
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
            path2 = _fix_very_sharp_turns(
                path2,
                grid_map,
                clearance_map,
                voro_score,
                resolution,
            )
            # Keep lightweight cache merge as mild stabilizer only in non-GVD legacy mode.
            if (not bool(_GVD_ENABLE_FOR_PATH2)) and _path_clearance_p10(path2, clearance_map, resolution) <= float(_REPLAN_CACHE_CLEAR_THRESH):
                cached_path = _cache_get_path(cache_key)
                path2 = _merge_with_cached_path(path2, cached_path, grid_map, resolution)
                path2 = _smooth_sharp_turns(
                    path2,
                    grid_map,
                    clearance_map,
                    voro_score,
                    resolution,
                )
                path2 = _fix_very_sharp_turns(
                    path2,
                    grid_map,
                    clearance_map,
                    voro_score,
                    resolution,
                )
            _cache_put_path(cache_key, path2)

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
