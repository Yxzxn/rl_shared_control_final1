import heapq
import math

import numpy as np
import scipy.ndimage as ndimage

from planner.astar import astar_grid, world_to_grid

_GRID_COORD_CACHE = {}
_SQRT2 = 1.4142135623730951
_SECOND_SEG_CLEARANCE_SIGMA_M = 0.36
_SECOND_SEG_CLEARANCE_ALPHA = 1.75
_SUBGOAL_CENTER_BIAS_W = 6.0
_SUBGOAL_CENTER_KEEP_RATIO_1 = 0.22
_SUBGOAL_CENTER_KEEP_RATIO_2 = 0.38
_SUBGOAL_CENTER_HARD_BIAS_1 = 18.0
_SUBGOAL_CENTER_HARD_BIAS_2 = 28.0
_NEIGHBORS = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (-1, -1, _SQRT2),
)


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


def _reconstruct_grid_path(came_from, start_idx, current_idx, resolution, grid_size):
    path = []
    cur = current_idx
    while cur in came_from:
        path.append(cur)
        cur = came_from[cur]
    path.append(start_idx)
    path.reverse()
    path_arr = np.asarray(path, dtype=np.float32)
    center = float(grid_size // 2)
    return (path_arr - center) * float(resolution)


def _build_clearance_penalty_map(grid_map, resolution, sigma_m=_SECOND_SEG_CLEARANCE_SIGMA_M):
    free = (np.asarray(grid_map, dtype=np.uint8) == 0).astype(np.uint8)
    dist_m = ndimage.distance_transform_edt(free).astype(np.float32) * float(resolution)
    sigma = max(float(sigma_m), max(float(resolution), 1e-3))
    # Near obstacles -> high penalty; corridor center -> low penalty.
    penalty = np.exp(-dist_m / sigma).astype(np.float32)
    return penalty


def _astar_with_clearance_cost(
    grid_map,
    start,
    goal,
    resolution,
    max_iter,
    penalty_map,
    alpha=_SECOND_SEG_CLEARANCE_ALPHA,
):
    grid_map = np.asarray(grid_map, dtype=np.uint8)
    h, w = grid_map.shape
    if h <= 0 or w <= 0:
        return None
    start_idx = tuple(world_to_grid(start, resolution, h))
    goal_idx = tuple(world_to_grid(goal, resolution, h))
    if grid_map[start_idx] == 1 or grid_map[goal_idx] == 1:
        return None

    goal_x, goal_y = int(goal_idx[0]), int(goal_idx[1])
    near_goal_radius = 3.0
    max_iter = int(max_iter)

    open_set = []
    heapq.heappush(open_set, (0.0, start_idx))
    came_from = {}
    g_score = {start_idx: 0.0}
    visited = set()
    iter_count = 0

    def _hxy(x, y):
        return math.hypot(x - goal_x, y - goal_y)

    while open_set:
        iter_count += 1
        if iter_count > max_iter:
            break
        _, current = heapq.heappop(open_set)
        cx, cy = int(current[0]), int(current[1])
        if _hxy(cx, cy) < near_goal_radius:
            return _reconstruct_grid_path(came_from, start_idx, current, resolution, h)

        visited.add(current)
        g_curr = float(g_score[current])
        for dx, dy, step_cost in _NEIGHBORS:
            nx = cx + dx
            ny = cy + dy
            if nx < 0 or nx >= h or ny < 0 or ny >= w:
                continue
            if grid_map[nx, ny] == 1:
                continue
            neighbor = (nx, ny)
            pen = float(penalty_map[nx, ny])
            tentative_g = g_curr + float(step_cost) + float(alpha) * pen
            if neighbor in visited and tentative_g >= g_score.get(neighbor, np.inf):
                continue
            if tentative_g < g_score.get(neighbor, np.inf):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                heapq.heappush(open_set, (tentative_g + _hxy(nx, ny), neighbor))
    return None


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


def _astar_with_clearance_retry(
    grid_map,
    start,
    goal,
    resolution,
    max_iter,
    penalty_map,
    alpha=_SECOND_SEG_CLEARANCE_ALPHA,
):
    path = _astar_with_clearance_cost(
        grid_map,
        start,
        goal,
        resolution,
        max_iter,
        penalty_map,
        alpha=alpha,
    )
    if path is not None and len(path) > 0:
        return path
    # Fallback to vanilla A* to avoid false-invalid due to weighted search budget.
    return _astar_with_retry(grid_map, start, goal, resolution, max_iter)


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
    ts_v = ts[valid]
    free = grid_map[idx_v[:, 0], idx_v[:, 1]] == 0
    if not np.any(free):
        return None
    idx_f = idx_v[free]
    pts_f = pts_v[free].astype(np.float32, copy=False)
    ts_f = ts_v[free].astype(np.float32, copy=False)

    # De-duplicate by grid cell while preserving first occurrence order.
    flat = (idx_f[:, 0] * grid_map.shape[1]) + idx_f[:, 1]
    _, first_idx = np.unique(flat, return_index=True)
    keep = np.sort(first_idx)
    candidates = pts_f[keep]
    candidates_t = ts_f[keep]

    # Algorithm 1 (aggressive deterministic variant): keep center candidates first,
    # then choose by goal distance + strong center bias.
    final_goal_arr = np.asarray(final_goal, dtype=np.float32)
    d2 = np.sum((candidates - final_goal_arr[None, :]) ** 2, axis=1)
    center_ratio = np.abs(candidates_t) / max(r, 1e-6)
    # Keep all candidates for robustness; strongly penalize off-center choices.
    outside_1 = np.maximum(center_ratio - float(_SUBGOAL_CENTER_KEEP_RATIO_1), 0.0)
    outside_2 = np.maximum(center_ratio - float(_SUBGOAL_CENTER_KEEP_RATIO_2), 0.0)
    center_bias = _SUBGOAL_CENTER_BIAS_W * np.square(center_ratio)
    hard_bias = (
        float(_SUBGOAL_CENTER_HARD_BIAS_1) * outside_1
        + float(_SUBGOAL_CENTER_HARD_BIAS_2) * outside_2
    )
    score = d2 + center_bias.astype(np.float32) + hard_bias.astype(np.float32)
    order_full = np.argsort(score, kind="mergesort")
    if max_astar_candidates is not None and int(max_astar_candidates) > 0:
        order = order_full[: int(max_astar_candidates)]
    else:
        order = order_full

    # Build once per replanning call; reused across candidate second-stage A*.
    penalty_map = _build_clearance_penalty_map(
        grid_map,
        resolution,
        sigma_m=_SECOND_SEG_CLEARANCE_SIGMA_M,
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

            path2 = _astar_with_clearance_retry(
                grid_map,
                subgoal,
                final_goal,
                resolution,
                astar_max_iter,
                penalty_map,
                alpha=_SECOND_SEG_CLEARANCE_ALPHA,
            )
            if path2 is None or len(path2) == 0:
                continue

            best_path = np.vstack((path1, path2[1:]))
            return (
                np.asarray(best_path, dtype=np.float32),
                np.asarray(path1, dtype=np.float32),
                np.asarray(path2, dtype=np.float32),
                np.asarray(subgoal, dtype=np.float32),
            )
        return None, None, None, None

    best_path, path1_raw, path2_raw, subgoal_raw = _try_candidates(order.tolist())
    if best_path is not None:
        return _format_result(best_path, path1=path1_raw, path2=path2_raw, subgoal=subgoal_raw)

    # Failure-only fallback: expand to all base candidates.
    if len(order) < len(order_full):
        remaining = [int(k) for k in order_full.tolist() if int(k) not in set(order.tolist())]
        best_path, path1_raw, path2_raw, subgoal_raw = _try_candidates(remaining)
        if best_path is not None:
            return _format_result(best_path, path1=path1_raw, path2=path2_raw, subgoal=subgoal_raw)

    return None
