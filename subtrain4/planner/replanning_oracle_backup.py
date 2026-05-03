import heapq
import math
import os
import numpy as np
import scipy.ndimage as ndimage
import zlib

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
_GVD_LABEL_ENABLED = True
_GVD_LABEL_RIDGE_SIGMA = 0.75
_GVD_LABEL_RIDGE_CLEAR_MIN = 0.10
_GVD_LABEL_SCORE_W_RIDGE = 0.90
_GVD_LABEL_SCORE_W_CLEAR = 0.10
_RIDGE_SNAP_RADIUS_CELLS = 3
_RIDGE_SNAP_PASSES = 1
_RIDGE_SNAP_W_VORO = 0.95
_RIDGE_SNAP_W_CLEAR = 0.55
_RIDGE_SNAP_W_ANCHOR = 0.22
_ENTRY_BLEND_POINTS = 14
_ENTRY_BLEND_TURN_DEG = 18.0
_ENTRY_BLEND_RADIUS_CELLS = 3
_TURN_SMOOTH_PASSES = 4
_TURN_SMOOTH_TURN_DEG = 45.0
_TURN_SMOOTH_RADIUS_CELLS = 2
_TURN_SMOOTH_W_VORO = 0.25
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
_NARROW_MID_W_VORO = 0.70
_NARROW_MID_W_CLEAR = 0.80
_NARROW_MID_W_TARGET = 1.30
_NARROW_MID_W_REF = 0.90

_REPLAN_CACHE = {}
_REPLAN_CACHE_MAX = 64
_REPLAN_CACHE_HEAD_SKIP = 20
_REPLAN_CACHE_CLEAR_THRESH = 0.45
_REPLAN_CACHE_MERGE_MAX_DIST_M = 0.35
_REPLAN_CACHE_MAX_STRETCH = 1.01

_CLEAR_VORO_CACHE = {}
_CLEAR_VORO_CACHE_MAX = 32
_GOAL_POT_CACHE = {}
_GOAL_POT_CACHE_MAX = 64
_PATH2_CANONICAL_TAIL_CACHE = {}
_PATH2_CANONICAL_TAIL_CACHE_MAX = 64

_SHARP_FIX_TURN_DEG = 125.0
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
_POT_TRACE_W_TURN = 0.80

# Mild curvature smoothing after centerline tracing.
_CURVE_SMOOTH_PASSES = 7
_CURVE_SMOOTH_HEAD_SKIP = 6
_CURVE_SMOOTH_TAIL_SKIP = 3
_CURVE_SMOOTH_RADIUS_CELLS = 3
_CURVE_SMOOTH_W_VORO = 0.22
_CURVE_SMOOTH_W_CLEAR = 0.55
_CURVE_SMOOTH_W_TARGET = 1.45
_CURVE_SMOOTH_W_REF = 0.92

# Aggressive Voronoi-guided weighted A* for second segment.
_VORO_PLAN_W_OBS = 1.35
_VORO_PLAN_W_NOTRIDGE = 1.90
_VORO_PLAN_W_LOWCLEAR = 1.10
_VORO_PLAN_SIGMA_M = 0.23
_VORO_PLAN_PREF_CLEAR_M = 0.42

# Corridor + TEB-like optimizer for path2 (paper-style alignment with human generator).
_PATH2_CORRIDOR_TEB_ENABLED = False
_PATH2_CORRIDOR_STEP_M = 0.35
_PATH2_CORRIDOR_RADIUS_MIN = 0.12
_PATH2_CORRIDOR_RADIUS_MAX = 0.65
_PATH2_TEB_ITERS = 70
_PATH2_TEB_SAFE_CLEAR = 0.08
_PATH2_TEB_MAX_MOVE = 0.018
_PATH2_TEB_MAX_POINTS = 260
_PATH2_TEB_ANCHOR_KEEP = 14
_PATH2_TEB_VIA_KEEP = 22

# Lightweight canonical-tail mode (fast + deterministic convergence on path2 mid/late).
_PATH2_CANONICAL_TAIL_ENABLED = True
_PATH2_CANONICAL_HEAD_RATIO = 0.20
_PATH2_CANONICAL_BRANCH_LOOKAHEAD_STEPS = 18
_PATH2_CANONICAL_MATCH_RADIUS_CELLS = 8
_PATH2_CANONICAL_TAIL_MIN_POINTS = 10
_PATH2_CANONICAL_TAIL_SMOOTH_PASSES = 4
_PATH2_TREE_FALLBACK_CLEAR_THRESH = 0.28
_PATH2_CANONICAL_RIDGE_SNAP_RADIUS = 3

_REPLANNER_MODE_CHOICES = (
    "current",
    "paper_simple",
    "no_canonical_tail",
    "astar_path2",
)
_DEFAULT_REPLANNER_MODE = "current"


def _normalize_replanner_mode(mode):
    if mode is None:
        return _DEFAULT_REPLANNER_MODE
    m = str(mode).strip().lower()
    if m == "":
        return _DEFAULT_REPLANNER_MODE
    if m not in _REPLANNER_MODE_CHOICES:
        raise ValueError(
            f"Unknown replanner_mode='{mode}'. choices={_REPLANNER_MODE_CHOICES}"
        )
    return m


def set_default_replanner_mode(mode):
    global _DEFAULT_REPLANNER_MODE
    _DEFAULT_REPLANNER_MODE = _normalize_replanner_mode(mode)


def get_default_replanner_mode():
    return _DEFAULT_REPLANNER_MODE


def resolve_replanner_mode(mode=None):
    if mode is not None:
        return _normalize_replanner_mode(mode)
    env_mode = os.environ.get("SUBTRAIN3_REPLANNER_MODE", "").strip()
    if env_mode != "":
        return _normalize_replanner_mode(env_mode)
    return _normalize_replanner_mode(_DEFAULT_REPLANNER_MODE)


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
            obs_pen = math.exp(-clear / sigma)
            low_clear = max(d_pref - clear, 0.0) / d_pref
            low_clear_pen = low_clear * low_clear
            ridge_pen = 1.0 - ridge
            step_pen = (
                _VORO_PLAN_W_OBS * obs_pen
                + _VORO_PLAN_W_NOTRIDGE * ridge_pen
                + _VORO_PLAN_W_LOWCLEAR * low_clear_pen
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


def _map_signature(grid_map):
    return int(zlib.adler32(np.asarray(grid_map, dtype=np.uint8).tobytes()) & 0xFFFFFFFF)


def _replan_cache_key(grid_map, final_goal, resolution):
    h = int(grid_map.shape[0])
    goal_idx = world_to_grid(final_goal, resolution, h)
    sig = _map_signature(grid_map)
    return (sig, h, int(goal_idx[0]), int(goal_idx[1]), float(resolution))


def _clear_voro_key(grid_map, resolution):
    h = int(grid_map.shape[0])
    sig = _map_signature(grid_map)
    return (sig, h, float(resolution))


def _cache_get_clearance_voro(grid_map, resolution):
    key = _clear_voro_key(grid_map, resolution)
    val = _CLEAR_VORO_CACHE.get(key)
    if val is not None:
        return val[0], val[1]
    clearance_map = _build_clearance_map(grid_map, resolution)
    voro_score = _build_voronoi_edge_score(clearance_map, resolution, grid_map=grid_map)
    _CLEAR_VORO_CACHE[key] = (
        np.asarray(clearance_map, dtype=np.float32),
        np.asarray(voro_score, dtype=np.float32),
    )
    if len(_CLEAR_VORO_CACHE) > int(_CLEAR_VORO_CACHE_MAX):
        first = next(iter(_CLEAR_VORO_CACHE.keys()))
        _CLEAR_VORO_CACHE.pop(first, None)
    return _CLEAR_VORO_CACHE[key][0], _CLEAR_VORO_CACHE[key][1]


def _cache_get_goal_potential(grid_map, final_goal, resolution, clearance_map, voro_score):
    key = _replan_cache_key(grid_map, final_goal, resolution)
    val = _GOAL_POT_CACHE.get(key)
    if val is not None:
        return val[0], val[1], val[2], val[3]
    goal_potential, goal_idx, goal_parent_x, goal_parent_y = _build_goal_reverse_potential(
        grid_map,
        final_goal,
        resolution,
        clearance_map,
        voro_score,
    )
    _GOAL_POT_CACHE[key] = (
        goal_potential,
        goal_idx,
        goal_parent_x,
        goal_parent_y,
    )
    if len(_GOAL_POT_CACHE) > int(_GOAL_POT_CACHE_MAX):
        first = next(iter(_GOAL_POT_CACHE.keys()))
        _GOAL_POT_CACHE.pop(first, None)
    return _GOAL_POT_CACHE[key][0], _GOAL_POT_CACHE[key][1], _GOAL_POT_CACHE[key][2], _GOAL_POT_CACHE[key][3]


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


def _build_voronoi_edge_score(clearance_map, resolution, grid_map=None):
    clear = np.asarray(clearance_map, dtype=np.float32)
    if clear.size == 0:
        return clear

    # Obstacle-labeled Voronoi/GVD approximation:
    # free cells are on ridge if nearest obstacle label differs across neighbors.
    if bool(_GVD_LABEL_ENABLED) and grid_map is not None:
        occ = (np.asarray(grid_map, dtype=np.uint8) == 1)
        labels, num_labels = ndimage.label(occ)
        if int(num_labels) >= 2:
            free = (np.asarray(grid_map, dtype=np.uint8) == 0)
            free01 = free.astype(np.uint8)
            _, idx = ndimage.distance_transform_edt(free01, return_indices=True)
            nearest_lbl = labels[idx[0], idx[1]]

            ridge = np.zeros_like(free, dtype=bool)
            nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
            for dx, dy in nbrs:
                nb_lbl = np.roll(nearest_lbl, shift=(dx, dy), axis=(0, 1))
                nb_free = np.roll(free, shift=(dx, dy), axis=(0, 1))
                diff = free & nb_free & (nearest_lbl > 0) & (nb_lbl > 0) & (nearest_lbl != nb_lbl)
                ridge |= diff

            ridge_clear_min = float(max(_GVD_LABEL_RIDGE_CLEAR_MIN, _CENTER_REFINE_RIDGE_MIN_CLEAR, 1.8 * float(resolution)))
            ridge &= (clear >= ridge_clear_min)
            ridge_soft = ndimage.gaussian_filter(ridge.astype(np.float32), sigma=float(max(_GVD_LABEL_RIDGE_SIGMA, 0.1)))

            cmax = float(np.max(clear))
            clear_norm = (clear / cmax) if cmax > 1e-6 else np.zeros_like(clear, dtype=np.float32)
            score = (
                float(_GVD_LABEL_SCORE_W_RIDGE) * ridge_soft
                + float(_GVD_LABEL_SCORE_W_CLEAR) * clear_norm
            ).astype(np.float32)
            return score

    # Fallback: local-max ridge on EDT.
    local_max = ndimage.maximum_filter(clear, size=3, mode="nearest")
    ridge_mask = clear >= (local_max - 1e-6)
    ridge_mask &= clear >= float(max(_CENTER_REFINE_RIDGE_MIN_CLEAR, 1.5 * float(resolution)))
    ridge_soft = ndimage.gaussian_filter(ridge_mask.astype(np.float32), sigma=0.7)
    cmax = float(np.max(clear))
    clear_norm = (clear / cmax) if cmax > 1e-6 else np.zeros_like(clear, dtype=np.float32)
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


def _dedupe_path(path, eps=1e-5):
    if path is None:
        return None
    pts = np.asarray(path, dtype=np.float32)
    if len(pts) <= 1:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts)):
        if float(np.linalg.norm(pts[i] - out[-1])) > float(eps):
            out.append(pts[i])
    return np.asarray(out, dtype=np.float32)


def _world_to_grid_clamped(pos, resolution, h, w):
    half_extent = (float(h) * float(resolution)) / 2.0
    g = np.rint((np.asarray(pos, dtype=np.float32) + half_extent) / float(resolution)).astype(np.int32)
    return int(np.clip(g[0], 0, h - 1)), int(np.clip(g[1], 0, w - 1))


def _is_world_free(grid_map, pos, resolution):
    h, w = int(grid_map.shape[0]), int(grid_map.shape[1])
    gx, gy = _world_to_grid_clamped(pos, resolution, h, w)
    return bool(grid_map[gx, gy] == 0)


def _clearance_grad_world(clearance_map, pos, resolution):
    h, w = int(clearance_map.shape[0]), int(clearance_map.shape[1])
    x, y = _world_to_grid_clamped(pos, resolution, h, w)
    x0, x1 = max(0, x - 1), min(h - 1, x + 1)
    y0, y1 = max(0, y - 1), min(w - 1, y + 1)
    gx = float(clearance_map[x1, y] - clearance_map[x0, y]) / max(1e-6, float((x1 - x0) * resolution))
    gy = float(clearance_map[x, y1] - clearance_map[x, y0]) / max(1e-6, float((y1 - y0) * resolution))
    g = np.asarray([gx, gy], dtype=np.float32)
    ng = float(np.linalg.norm(g))
    if ng <= 1e-8:
        return np.zeros((2,), dtype=np.float32)
    return (g / ng).astype(np.float32)


def _score_grad_world(score_map, pos, resolution):
    h, w = int(score_map.shape[0]), int(score_map.shape[1])
    x, y = _world_to_grid_clamped(pos, resolution, h, w)
    x0, x1 = max(0, x - 1), min(h - 1, x + 1)
    y0, y1 = max(0, y - 1), min(w - 1, y + 1)
    gx = float(score_map[x1, y] - score_map[x0, y]) / max(1e-6, float((x1 - x0) * resolution))
    gy = float(score_map[x, y1] - score_map[x, y0]) / max(1e-6, float((y1 - y0) * resolution))
    return np.asarray([gx, gy], dtype=np.float32)


def _sparse_anchor_points(points, max_keep):
    pts = _dedupe_path(points)
    if pts is None or len(pts) <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    k = int(max(2, max_keep))
    if len(pts) <= k:
        return pts.astype(np.float32)
    idx = np.linspace(0.0, float(len(pts) - 1), k, dtype=np.float32)
    idx = np.unique(np.clip(np.rint(idx).astype(np.int32), 0, len(pts) - 1))
    if len(idx) < 2:
        idx = np.asarray([0, len(pts) - 1], dtype=np.int32)
    return pts[idx].astype(np.float32)


def _build_monotone_anchor_map(path_points, anchors):
    pts = np.asarray(path_points, dtype=np.float32)
    anc = np.asarray(anchors, dtype=np.float32)
    if len(pts) <= 0 or len(anc) <= 0:
        return {}
    out_idx = []
    start_i = 0
    for a in anc:
        d = np.linalg.norm(pts[start_i:] - a[None, :], axis=1)
        if len(d) <= 0:
            out_idx.append(start_i)
            continue
        j = int(np.argmin(d))
        k = int(np.clip(start_i + j, 0, len(pts) - 1))
        out_idx.append(k)
        start_i = k
    if len(out_idx) > 0:
        out_idx[0] = 0
        out_idx[-1] = len(pts) - 1
    return {int(i): anc[min(k, len(anc) - 1)] for k, i in enumerate(out_idx)}


def _build_corridors_from_seed_path(seed_path, clearance_map, resolution):
    pts = _dedupe_path(seed_path)
    if pts is None or len(pts) <= 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    pts = _resample_polyline(pts, step=max(float(_PATH2_CORRIDOR_STEP_M), 3.0 * float(resolution)))
    pts = _dedupe_path(pts)
    if pts is None or len(pts) <= 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    h, w = int(clearance_map.shape[0]), int(clearance_map.shape[1])
    rr = []
    for p in pts:
        gx, gy = _world_to_grid_clamped(p, resolution, h, w)
        clear = float(clearance_map[gx, gy])
        # Keep conservative safe margin; corridor is soft-constrained in optimizer.
        rad = float(np.clip(clear - float(_PATH2_TEB_SAFE_CLEAR), _PATH2_CORRIDOR_RADIUS_MIN, _PATH2_CORRIDOR_RADIUS_MAX))
        rr.append(rad)
    return np.asarray(pts, dtype=np.float32), np.asarray(rr, dtype=np.float32)


def _optimize_path2_corridor_teb(
    seed_points,
    start_pos,
    goal_pos,
    corridor_centers,
    corridor_radii,
    grid_map,
    clearance_map,
    voro_score,
    resolution,
):
    pts = _dedupe_path(seed_points)
    start = np.asarray(start_pos, dtype=np.float32)
    goal = np.asarray(goal_pos, dtype=np.float32)
    if pts is None or len(pts) < 2:
        pts = np.asarray([start, goal], dtype=np.float32)
    pts[0] = start
    pts[-1] = goal

    pts = _resample_polyline(pts, step=max(float(resolution), 1e-3))
    pts = _dedupe_path(pts)
    if pts is None or len(pts) < 3:
        return np.asarray([start, goal], dtype=np.float32)

    if len(pts) > int(_PATH2_TEB_MAX_POINTS):
        stride = int(np.ceil(float(len(pts)) / float(_PATH2_TEB_MAX_POINTS)))
        pts = pts[:: max(1, stride)]
        if len(pts) < 3:
            pts = np.asarray([start, 0.5 * (start + goal), goal], dtype=np.float32)
        pts[0] = start
        pts[-1] = goal

    corr_c = np.asarray(corridor_centers, dtype=np.float32) if corridor_centers is not None else np.zeros((0, 2), dtype=np.float32)
    corr_r = np.asarray(corridor_radii, dtype=np.float32) if corridor_radii is not None else np.zeros((0,), dtype=np.float32)
    via = _sparse_anchor_points(corr_c, max_keep=int(_PATH2_TEB_VIA_KEEP))
    anchors = _sparse_anchor_points(corr_c, max_keep=int(_PATH2_TEB_ANCHOR_KEEP))
    anchor_map = _build_monotone_anchor_map(pts, anchors)

    w_smooth = 1.62
    w_via = 0.34
    w_via_anchor = 1.10
    w_corr = 0.78
    w_obs = 1.20
    w_voro = 0.10
    lr_pos = 0.13
    lr_obs = 0.17
    lr_voro = 0.05
    safe_clear = float(max(_PATH2_TEB_SAFE_CLEAR, 1.5 * float(resolution)))
    max_move = float(max(_PATH2_TEB_MAX_MOVE, 0.18 * float(resolution)))
    local_radius = int(max(2, round(_PATH2_CORRIDOR_STEP_M / max(float(resolution), 1e-6) * 0.35)))

    for _ in range(int(max(_PATH2_TEB_ITERS, 1))):
        nxt = pts.copy()
        for i in range(1, len(pts) - 1):
            xi = pts[i]
            grad = w_smooth * (2.0 * xi - pts[i - 1] - pts[i + 1]).astype(np.float32)

            if i in anchor_map:
                grad += w_via_anchor * (xi - np.asarray(anchor_map[i], dtype=np.float32)).astype(np.float32)
            elif len(via) > 0:
                dv = xi[None, :] - via
                jv = int(np.argmin(np.sum(dv * dv, axis=1)))
                grad += w_via * (xi - via[jv]).astype(np.float32)

            if len(corr_c) > 0:
                dc = xi[None, :] - corr_c
                d2 = np.sum(dc * dc, axis=1)
                jc = int(np.argmin(d2))
                dist = float(np.sqrt(max(float(d2[jc]), 1e-12)))
                rr = float(corr_r[min(jc, len(corr_r) - 1)]) if len(corr_r) > 0 else 0.20
                lim = max(0.05, 0.90 * rr)
                if dist > lim:
                    grad += w_corr * ((dist - lim) / max(dist, 1e-6)) * dc[jc].astype(np.float32)

            obs_push = np.zeros((2,), dtype=np.float32)
            h, w = int(grid_map.shape[0]), int(grid_map.shape[1])
            gx, gy = _world_to_grid_clamped(xi, resolution, h, w)
            clear_i = float(clearance_map[gx, gy])
            if clear_i < safe_clear:
                obs_push = ((safe_clear - clear_i) * _clearance_grad_world(clearance_map, xi, resolution)).astype(np.float32)

            voro_push = np.zeros((2,), dtype=np.float32)
            if voro_score is not None and np.size(voro_score) > 0:
                voro_push = _score_grad_world(voro_score, xi, resolution).astype(np.float32)

            step = (-lr_pos * grad + lr_obs * w_obs * obs_push + lr_voro * w_voro * voro_push).astype(np.float32)
            sn = float(np.linalg.norm(step))
            if sn > max_move:
                step = step * (max_move / (sn + 1e-9))
            cand = (xi + step).astype(np.float32)
            if not _is_world_free(grid_map, cand, resolution):
                cand = _project_to_local_free(
                    target=cand,
                    reference=xi,
                    grid_map=grid_map,
                    clearance_map=clearance_map,
                    voro_score=voro_score,
                    resolution=resolution,
                    radius_cells=local_radius,
                    w_voro=1.8,
                    w_clear=0.8,
                    w_target=1.3,
                    w_ref=0.3,
                )
            nxt[i] = cand.astype(np.float32)

        nxt[0] = start
        nxt[-1] = goal
        pts = nxt

    pts = _dedupe_path(pts)
    if pts is None or len(pts) < 2:
        return np.asarray([start, goal], dtype=np.float32)
    pts = _resample_polyline(pts, step=max(float(resolution), 1e-3))
    pts = _dedupe_path(pts)
    if pts is None or len(pts) < 2:
        return np.asarray([start, goal], dtype=np.float32)
    pts[0] = start
    pts[-1] = goal

    # Defensive collision repair without changing semantics.
    for i in range(1, len(pts) - 1):
        if _is_world_free(grid_map, pts[i], resolution):
            continue
        pts[i] = _project_to_local_free(
            target=pts[i],
            reference=pts[i],
            grid_map=grid_map,
            clearance_map=clearance_map,
            voro_score=voro_score,
            resolution=resolution,
            radius_cells=local_radius,
            w_voro=1.8,
            w_clear=0.8,
            w_target=1.0,
            w_ref=0.0,
        )
    return np.asarray(pts, dtype=np.float32)


def _refine_path2_with_corridor_teb(
    path2_seed,
    start_pos,
    goal_pos,
    grid_map,
    clearance_map,
    voro_score,
    resolution,
):
    if path2_seed is None or len(path2_seed) < 2:
        return path2_seed
    seed = _resample_polyline(path2_seed, step=max(float(resolution), 1e-3))
    seed = _dedupe_path(seed)
    if seed is None or len(seed) < 2:
        return path2_seed

    corr_c, corr_r = _build_corridors_from_seed_path(seed, clearance_map, resolution)
    if len(corr_c) < 2:
        return seed

    opt = _optimize_path2_corridor_teb(
        seed_points=seed,
        start_pos=start_pos,
        goal_pos=goal_pos,
        corridor_centers=corr_c,
        corridor_radii=corr_r,
        grid_map=grid_map,
        clearance_map=clearance_map,
        voro_score=voro_score,
        resolution=resolution,
    )
    if opt is None or len(opt) < 2:
        return seed
    opt = _shortcut_path_by_los(opt, grid_map, resolution, max_skip=10)
    opt = _resample_polyline(opt, step=max(float(resolution), 1e-3))
    opt = _dedupe_path(opt)
    if opt is None or len(opt) < 2:
        return seed
    opt[0] = np.asarray(start_pos, dtype=np.float32)
    opt[-1] = np.asarray(goal_pos, dtype=np.float32)
    return np.asarray(opt, dtype=np.float32)


def _parent_advance_cell(start_cell, parent_x, parent_y, max_steps):
    h, w = int(parent_x.shape[0]), int(parent_x.shape[1])
    cx, cy = int(start_cell[0]), int(start_cell[1])
    if cx < 0 or cx >= h or cy < 0 or cy >= w:
        return None
    out = (cx, cy)
    for _ in range(int(max_steps)):
        nx = int(parent_x[out[0], out[1]])
        ny = int(parent_y[out[0], out[1]])
        if nx < 0 or ny < 0 or nx >= h or ny >= w:
            break
        out = (nx, ny)
    return out


def _snap_cell_to_ridge(cell, voro_score, grid_map, radius_cells):
    h, w = int(grid_map.shape[0]), int(grid_map.shape[1])
    cx = int(np.clip(cell[0], 0, h - 1))
    cy = int(np.clip(cell[1], 0, w - 1))
    r = int(max(radius_cells, 0))
    best = (cx, cy)
    best_score = -1e18
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            nx = cx + dx
            ny = cy + dy
            if nx < 0 or nx >= h or ny < 0 or ny >= w:
                continue
            if grid_map[nx, ny] != 0:
                continue
            d2 = float(dx * dx + dy * dy)
            s = float(voro_score[nx, ny]) - 1e-3 * d2
            if s > best_score:
                best_score = s
                best = (nx, ny)
    return best


def _lookup_or_create_canonical_tail(
    cache_key,
    probe_cell,
    grid_map,
    goal_idx,
    resolution,
    potential,
    parent_x,
    parent_y,
    clearance_map,
    voro_score,
):
    entry_list = _PATH2_CANONICAL_TAIL_CACHE.get(cache_key, [])
    best_i = -1
    best_d2 = None
    for i, e in enumerate(entry_list):
        cx, cy = int(e["cell"][0]), int(e["cell"][1])
        dx = float(cx - probe_cell[0])
        dy = float(cy - probe_cell[1])
        d2 = dx * dx + dy * dy
        if d2 <= float(_PATH2_CANONICAL_MATCH_RADIUS_CELLS) ** 2:
            if (best_d2 is None) or (d2 < best_d2):
                best_d2 = d2
                best_i = i
    if best_i >= 0:
        return np.asarray(entry_list[best_i]["tail"], dtype=np.float32)

    h = int(grid_map.shape[0])
    half = (h * float(resolution)) / 2.0
    probe_world = (np.asarray([probe_cell[0], probe_cell[1]], dtype=np.float32) * float(resolution)) - half
    tail = _trace_path2_on_potential(
        grid_map=grid_map,
        start=probe_world,
        goal_idx=goal_idx,
        resolution=resolution,
        potential=potential,
        parent_x=parent_x,
        parent_y=parent_y,
        clearance_map=clearance_map,
        voro_score=voro_score,
    )
    if tail is None or len(tail) < int(_PATH2_CANONICAL_TAIL_MIN_POINTS):
        return None
    tail = _resample_polyline(tail, step=max(float(resolution), 1e-3))
    tail = _dedupe_path(tail)
    if tail is None or len(tail) < int(_PATH2_CANONICAL_TAIL_MIN_POINTS):
        return None
    entry_list.append({"cell": (int(probe_cell[0]), int(probe_cell[1])), "tail": np.asarray(tail, dtype=np.float32)})
    _PATH2_CANONICAL_TAIL_CACHE[cache_key] = entry_list
    if len(_PATH2_CANONICAL_TAIL_CACHE) > int(_PATH2_CANONICAL_TAIL_CACHE_MAX):
        first = next(iter(_PATH2_CANONICAL_TAIL_CACHE.keys()))
        _PATH2_CANONICAL_TAIL_CACHE.pop(first, None)
    return np.asarray(tail, dtype=np.float32)


def _smooth_path_tail_only(path, start_idx, grid_map, clearance_map, voro_score, resolution):
    pts = _dedupe_path(path)
    if pts is None or len(pts) < 6:
        return path
    pts = np.asarray(pts, dtype=np.float32).copy()
    n = len(pts)
    i0 = int(np.clip(start_idx, 1, n - 3))
    if i0 >= (n - 2):
        return pts
    radius = 1
    for _ in range(int(max(_PATH2_CANONICAL_TAIL_SMOOTH_PASSES, 0))):
        ref = pts.copy()
        for i in range(i0, n - 1):
            target = (0.25 * ref[i - 1] + 0.50 * ref[i] + 0.25 * ref[i + 1]).astype(np.float32)
            pts[i] = _project_to_local_free(
                target=target,
                reference=ref[i],
                grid_map=grid_map,
                clearance_map=clearance_map,
                voro_score=voro_score,
                resolution=resolution,
                radius_cells=radius,
                w_voro=0.90,
                w_clear=1.05,
                w_target=1.55,
                w_ref=0.75,
            )
    return np.asarray(pts, dtype=np.float32)


def _refine_path2_with_canonical_tail(
    path2_seed,
    start_pos,
    goal_pos,
    grid_map,
    clearance_map,
    voro_score,
    resolution,
    potential,
    goal_idx,
    parent_x,
    parent_y,
    cache_key,
):
    seed = _dedupe_path(_resample_polyline(path2_seed, step=max(float(resolution), 1e-3)))
    if seed is None or len(seed) < 3:
        return path2_seed

    n = len(seed)
    keep = int(np.clip(round(float(_PATH2_CANONICAL_HEAD_RATIO) * float(max(n - 1, 1))), 1, n - 2))
    head = np.asarray(seed[: keep + 1], dtype=np.float32)
    anchor = np.asarray(head[-1], dtype=np.float32)

    h, w = int(grid_map.shape[0]), int(grid_map.shape[1])
    anchor_cell = _world_to_grid_clamped(anchor, resolution, h, w)
    probe_cell = _parent_advance_cell(
        anchor_cell,
        parent_x=parent_x,
        parent_y=parent_y,
        max_steps=int(max(_PATH2_CANONICAL_BRANCH_LOOKAHEAD_STEPS, 1)),
    )
    if probe_cell is None:
        return seed
    probe_cell = _snap_cell_to_ridge(
        probe_cell,
        voro_score=voro_score,
        grid_map=grid_map,
        radius_cells=int(max(_PATH2_CANONICAL_RIDGE_SNAP_RADIUS, 0)),
    )

    canonical_tail = _lookup_or_create_canonical_tail(
        cache_key=cache_key,
        probe_cell=probe_cell,
        grid_map=grid_map,
        goal_idx=goal_idx,
        resolution=resolution,
        potential=potential,
        parent_x=parent_x,
        parent_y=parent_y,
        clearance_map=clearance_map,
        voro_score=voro_score,
    )
    if canonical_tail is None or len(canonical_tail) < 2:
        return seed

    d = np.linalg.norm(canonical_tail - anchor[None, :], axis=1)
    j = int(np.argmin(d))
    tail = np.asarray(canonical_tail[j:], dtype=np.float32)
    if len(tail) < 2:
        tail = np.asarray(canonical_tail, dtype=np.float32)
    if len(tail) < 2:
        return seed

    connector = None
    if not _segment_collision_free(anchor, tail[0], grid_map, resolution):
        connector = _astar_with_voronoi_guidance_retry(
            grid_map=grid_map,
            start=anchor,
            goal=tail[0],
            resolution=resolution,
            max_iter=1200,
            clearance_map=clearance_map,
            voro_score=voro_score,
        )
        if connector is None or len(connector) < 2:
            return seed

    if connector is not None:
        merged = np.vstack((head, connector[1:], tail[1:]))
    else:
        merged = np.vstack((head, tail[1:]))

    merged = _shortcut_path_by_los(merged, grid_map, resolution, max_skip=10)
    merged = _resample_polyline(merged, step=max(float(resolution), 1e-3))
    merged = _dedupe_path(merged)
    if merged is None or len(merged) < 2:
        return seed
    merged[0] = np.asarray(start_pos, dtype=np.float32)
    merged[-1] = np.asarray(goal_pos, dtype=np.float32)
    merged = _smooth_path_tail_only(
        merged,
        start_idx=int(keep + 1),
        grid_map=grid_map,
        clearance_map=clearance_map,
        voro_score=voro_score,
        resolution=resolution,
    )
    merged = _resample_polyline(merged, step=max(float(resolution), 1e-3))
    merged = _dedupe_path(merged)
    if merged is None or len(merged) < 2:
        return seed
    merged[0] = np.asarray(start_pos, dtype=np.float32)
    merged[-1] = np.asarray(goal_pos, dtype=np.float32)
    return np.asarray(merged, dtype=np.float32)


def _replan_path_paper_simple(
    grid_map,
    current_pos,
    final_goal,
    intention,
    resolution,
    sample_count,
    astar_max_iter,
    enforce_first_segment_inside,
):
    intention_local = dict(intention)
    intention_local["apex"] = np.asarray(current_pos, dtype=np.float32)
    h = max(float(intention_local["h"]), 1e-3)
    r = max(float(intention_local["r"]), 1e-3)
    half_extent = (grid_map.shape[0] * resolution) / 2.0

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
        return None, None, None, None
    idx_v = idx[valid]
    pts_v = pts[valid]
    free = grid_map[idx_v[:, 0], idx_v[:, 1]] == 0
    if not np.any(free):
        return None, None, None, None
    idx_f = idx_v[free]
    pts_f = pts_v[free].astype(np.float32, copy=False)

    flat = (idx_f[:, 0] * grid_map.shape[1]) + idx_f[:, 1]
    _, first_idx = np.unique(flat, return_index=True)
    keep = np.sort(first_idx)
    candidates = pts_f[keep]
    if len(candidates) <= 0:
        return None, None, None, None

    final_goal_arr = np.asarray(final_goal, dtype=np.float32)
    d2 = np.sum((candidates - final_goal_arr[None, :]) ** 2, axis=1)
    order = np.argsort(d2)

    cone_tol = max(1e-3, float(resolution))
    constrained_base = None
    constrained_start_free = False
    grid_size = int(grid_map.shape[0])
    sidx = tuple(world_to_grid(current_pos, resolution, grid_size))
    if bool(enforce_first_segment_inside):
        constrained_base = _constrained_map_by_intention(
            grid_map,
            intention_local,
            resolution,
            margin=cone_tol,
        )
        constrained_base = np.array(constrained_base, copy=False)
        constrained_start_free = bool(constrained_base[sidx] == 0)

    for k in order.tolist():
        subgoal = candidates[int(k)]
        first_map = grid_map
        if bool(enforce_first_segment_inside):
            gidx = tuple(world_to_grid(subgoal, resolution, grid_size))
            if constrained_start_free and bool(constrained_base[gidx] == 0):
                first_map = constrained_base
            else:
                first_map = np.array(constrained_base, copy=True)
                first_map[sidx] = 0
                first_map[gidx] = 0

        path1 = _astar_with_retry(first_map, current_pos, subgoal, resolution, astar_max_iter)
        if path1 is None or len(path1) < 2:
            continue
        if bool(enforce_first_segment_inside) and (not _path_inside_intention(path1, intention_local)):
            continue

        path2 = _astar_with_retry(grid_map, subgoal, final_goal, resolution, astar_max_iter)
        if path2 is None or len(path2) < 2:
            continue

        path1 = _resample_polyline(path1, step=max(float(resolution), 1e-3))
        path2 = _resample_polyline(path2, step=max(float(resolution), 1e-3))
        path1 = _dedupe_path(path1)
        path2 = _dedupe_path(path2)
        if path1 is None or path2 is None or len(path1) < 2 or len(path2) < 2:
            continue

        best = np.vstack((path1, path2[1:]))
        best = _dedupe_path(best)
        if best is None or len(best) < 2:
            continue
        best[0] = np.asarray(current_pos, dtype=np.float32)
        best[-1] = np.asarray(final_goal, dtype=np.float32)
        return (
            np.asarray(best, dtype=np.float32),
            np.asarray(path1, dtype=np.float32),
            np.asarray(path2, dtype=np.float32),
            np.asarray(subgoal, dtype=np.float32),
        )
    return None, None, None, None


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
    no_intention_planner="astar",
    replanner_mode=None,
):
    """Algorithm 1: intention-aware two-stage replanning.

    replanner_mode:
      - current: keep existing engineering-enhanced behavior.
      - no_canonical_tail: disable canonical-tail/cache attraction.
      - astar_path2: keep constrained path1, switch path2 to plain A*.
      - paper_simple: minimal two-stage A* close to paper Algorithm 1.
    """
    def _format_result(path, path1=None, path2=None, subgoal=None):
        if not bool(return_segments):
            return path
        return {
            "path": path,
            "path1": path1,
            "path2": path2,
            "subgoal": subgoal,
        }

    mode = resolve_replanner_mode(replanner_mode)
    cone_tol = max(1e-3, float(resolution))
    if intention is None:
        if mode == "paper_simple":
            path0 = _astar_with_retry(grid_map, current_pos, final_goal, resolution, astar_max_iter)
        else:
            planner_mode = str(no_intention_planner).lower().strip()
            if planner_mode in ("gvd", "gvd_v5", "v5"):
                path0 = replan_path_no_intention_gvd(
                    grid_map=grid_map,
                    current_pos=current_pos,
                    final_goal=final_goal,
                    resolution=resolution,
                    astar_max_iter=astar_max_iter,
                )
            else:
                path0 = _astar_with_retry(grid_map, current_pos, final_goal, resolution, astar_max_iter)
        return _format_result(path0, path1=path0, path2=None, subgoal=None)

    if mode == "paper_simple":
        best_path, path1_raw, path2_raw, subgoal_raw = _replan_path_paper_simple(
            grid_map=grid_map,
            current_pos=current_pos,
            final_goal=final_goal,
            intention=intention,
            resolution=resolution,
            sample_count=sample_count,
            astar_max_iter=astar_max_iter,
            enforce_first_segment_inside=enforce_first_segment_inside,
        )
        if best_path is None:
            return None
        return _format_result(best_path, path1=path1_raw, path2=path2_raw, subgoal=subgoal_raw)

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

    mode_astar_path2 = bool(mode == "astar_path2")
    mode_no_canonical_tail = bool(mode == "no_canonical_tail")
    mode_current = bool(mode == "current")
    need_voro_stack = bool((not mode_astar_path2) and (mode_no_canonical_tail or mode_current))

    clearance_map = None
    voro_score = None
    cache_key = None
    goal_potential = None
    goal_idx = None
    goal_parent_x = None
    goal_parent_y = None
    if need_voro_stack:
        clearance_map, voro_score = _cache_get_clearance_voro(grid_map, resolution)
        cache_key = _replan_cache_key(grid_map, final_goal, resolution)
        goal_potential, goal_idx, goal_parent_x, goal_parent_y = _cache_get_goal_potential(
            grid_map=grid_map,
            final_goal=final_goal,
            resolution=resolution,
            clearance_map=clearance_map,
            voro_score=voro_score,
        )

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

            path2 = None
            path2_tree = None
            if mode_astar_path2:
                path2 = _astar_with_retry(grid_map, subgoal, final_goal, resolution, astar_max_iter)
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
                if path2_tree is not None and len(path2_tree) > 0:
                    path2 = np.asarray(path2_tree, dtype=np.float32)
                    # Rare fallback: when traced tree is too close to obstacles.
                    if _path_clearance_p10(path2, clearance_map, resolution) < float(_PATH2_TREE_FALLBACK_CLEAR_THRESH):
                        path2_raw = _astar_with_voronoi_guidance_retry(
                            grid_map,
                            subgoal,
                            final_goal,
                            resolution,
                            astar_max_iter,
                            clearance_map,
                            voro_score,
                        )
                        if path2_raw is not None and len(path2_raw) > 0:
                            path2 = _merge_path2_head_with_tree(
                                raw_path=path2_raw,
                                tree_path=path2_tree,
                                resolution=resolution,
                                keep_points=_PATH2_HEAD_KEEP_POINTS,
                            )
                else:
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
            if mode_astar_path2:
                path2 = _shortcut_path_by_los(path2, grid_map, resolution, max_skip=18)
                path2 = _resample_polyline(path2, step=max(float(resolution), 1e-3))
                path2 = _dedupe_path(path2)
                if path2 is None or len(path2) < 2:
                    continue
            elif mode_no_canonical_tail:
                # Remove canonical tail/cache attraction and keep a minimal
                # post-process to avoid path explosion.
                path2 = _shortcut_path_by_los(path2, grid_map, resolution, max_skip=12)
                path2 = _resample_polyline(path2, step=max(float(resolution), 1e-3))
                path2 = _dedupe_path(path2)
                if path2 is None or len(path2) < 2:
                    continue
            else:
                if bool(_PATH2_CORRIDOR_TEB_ENABLED):
                    path2 = _refine_path2_with_corridor_teb(
                        path2_seed=path2,
                        start_pos=subgoal,
                        goal_pos=final_goal,
                        grid_map=grid_map,
                        clearance_map=clearance_map,
                        voro_score=voro_score,
                        resolution=resolution,
                    )
                    if path2 is None or len(path2) == 0:
                        continue
                    if _path_clearance_p10(path2, clearance_map, resolution) <= float(_REPLAN_CACHE_CLEAR_THRESH):
                        cached_path = _cache_get_path(cache_key)
                        path2 = _merge_with_cached_path(path2, cached_path, grid_map, resolution)
                elif bool(_PATH2_CANONICAL_TAIL_ENABLED):
                    path2 = _refine_path2_with_canonical_tail(
                        path2_seed=path2,
                        start_pos=subgoal,
                        goal_pos=final_goal,
                        grid_map=grid_map,
                        clearance_map=clearance_map,
                        voro_score=voro_score,
                        resolution=resolution,
                        potential=goal_potential,
                        goal_idx=goal_idx,
                        parent_x=goal_parent_x,
                        parent_y=goal_parent_y,
                        cache_key=cache_key,
                    )
                    if path2 is None or len(path2) == 0:
                        continue
                    if _path_clearance_p10(path2, clearance_map, resolution) <= float(_REPLAN_CACHE_CLEAR_THRESH):
                        cached_path = _cache_get_path(cache_key)
                        path2 = _merge_with_cached_path(path2, cached_path, grid_map, resolution)
                else:
                    path2 = _shortcut_path_by_los(path2, grid_map, resolution, max_skip=18)
                    path2 = _resample_polyline(path2, step=resolution)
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
                    if _path_clearance_p10(path2, clearance_map, resolution) <= float(_REPLAN_CACHE_CLEAR_THRESH):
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


def replan_path_no_intention_gvd(
    grid_map,
    current_pos,
    final_goal,
    resolution,
    astar_max_iter=3000,
):
    """
    No-intention-domain replanning with the same v5 GVD/canonical-tail core
    used by path2 in intention-aware mode.
    """
    clearance_map, voro_score = _cache_get_clearance_voro(grid_map, resolution)
    cache_key = _replan_cache_key(grid_map, final_goal, resolution)
    goal_potential, goal_idx, goal_parent_x, goal_parent_y = _cache_get_goal_potential(
        grid_map=grid_map,
        final_goal=final_goal,
        resolution=resolution,
        clearance_map=clearance_map,
        voro_score=voro_score,
    )

    path_seed = _trace_path2_on_potential(
        grid_map=grid_map,
        start=current_pos,
        goal_idx=goal_idx,
        resolution=resolution,
        potential=goal_potential,
        parent_x=goal_parent_x,
        parent_y=goal_parent_y,
        clearance_map=clearance_map,
        voro_score=voro_score,
    )

    if path_seed is not None and len(path_seed) > 0:
        path = np.asarray(path_seed, dtype=np.float32)
        if _path_clearance_p10(path, clearance_map, resolution) < float(_PATH2_TREE_FALLBACK_CLEAR_THRESH):
            raw = _astar_with_voronoi_guidance_retry(
                grid_map=grid_map,
                start=current_pos,
                goal=final_goal,
                resolution=resolution,
                max_iter=astar_max_iter,
                clearance_map=clearance_map,
                voro_score=voro_score,
            )
            if raw is not None and len(raw) > 0:
                path = _merge_path2_head_with_tree(
                    raw_path=raw,
                    tree_path=path_seed,
                    resolution=resolution,
                    keep_points=_PATH2_HEAD_KEEP_POINTS,
                )
    else:
        path = _astar_with_voronoi_guidance_retry(
            grid_map=grid_map,
            start=current_pos,
            goal=final_goal,
            resolution=resolution,
            max_iter=astar_max_iter,
            clearance_map=clearance_map,
            voro_score=voro_score,
        )

    if path is None or len(path) == 0:
        return _astar_with_retry(grid_map, current_pos, final_goal, resolution, astar_max_iter)

    if bool(_PATH2_CORRIDOR_TEB_ENABLED):
        path = _refine_path2_with_corridor_teb(
            path2_seed=path,
            start_pos=current_pos,
            goal_pos=final_goal,
            grid_map=grid_map,
            clearance_map=clearance_map,
            voro_score=voro_score,
            resolution=resolution,
        )
        if path is None or len(path) == 0:
            return _astar_with_retry(grid_map, current_pos, final_goal, resolution, astar_max_iter)
        if _path_clearance_p10(path, clearance_map, resolution) <= float(_REPLAN_CACHE_CLEAR_THRESH):
            cached_path = _cache_get_path(cache_key)
            path = _merge_with_cached_path(path, cached_path, grid_map, resolution)
    elif bool(_PATH2_CANONICAL_TAIL_ENABLED):
        path = _refine_path2_with_canonical_tail(
            path2_seed=path,
            start_pos=current_pos,
            goal_pos=final_goal,
            grid_map=grid_map,
            clearance_map=clearance_map,
            voro_score=voro_score,
            resolution=resolution,
            potential=goal_potential,
            goal_idx=goal_idx,
            parent_x=goal_parent_x,
            parent_y=goal_parent_y,
            cache_key=cache_key,
        )
        if path is None or len(path) == 0:
            return _astar_with_retry(grid_map, current_pos, final_goal, resolution, astar_max_iter)
        if _path_clearance_p10(path, clearance_map, resolution) <= float(_REPLAN_CACHE_CLEAR_THRESH):
            cached_path = _cache_get_path(cache_key)
            path = _merge_with_cached_path(path, cached_path, grid_map, resolution)
    else:
        path = _shortcut_path_by_los(path, grid_map, resolution, max_skip=18)
        path = _resample_polyline(path, step=resolution)
        path = _refine_to_centerline(
            path,
            grid_map,
            clearance_map,
            voro_score,
            resolution,
        )
        path = _snap_narrow_mid_segment(
            path,
            grid_map,
            clearance_map,
            voro_score,
            resolution,
        )
        path = _smooth_path2_curvature(
            path,
            grid_map,
            clearance_map,
            voro_score,
            resolution,
        )
        path = _smooth_sharp_turns(
            path,
            grid_map,
            clearance_map,
            voro_score,
            resolution,
        )
        path = _fix_very_sharp_turns(
            path,
            grid_map,
            clearance_map,
            voro_score,
            resolution,
        )
        if _path_clearance_p10(path, clearance_map, resolution) <= float(_REPLAN_CACHE_CLEAR_THRESH):
            cached_path = _cache_get_path(cache_key)
            path = _merge_with_cached_path(path, cached_path, grid_map, resolution)
            path = _smooth_sharp_turns(
                path,
                grid_map,
                clearance_map,
                voro_score,
                resolution,
            )
            path = _fix_very_sharp_turns(
                path,
                grid_map,
                clearance_map,
                voro_score,
                resolution,
            )
    _cache_put_path(cache_key, path)
    return np.asarray(path, dtype=np.float32)
