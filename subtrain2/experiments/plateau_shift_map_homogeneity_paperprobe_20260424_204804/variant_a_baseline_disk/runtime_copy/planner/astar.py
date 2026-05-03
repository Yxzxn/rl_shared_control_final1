import heapq
import math
import os

import numpy as np
import scipy.ndimage as ndimage


_SQRT2 = 1.4142135623730951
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


def world_to_grid(pos, res, grid_size):
    center = grid_size // 2
    # Use nearest-cell mapping to avoid directional truncation bias.
    idx = np.rint(np.array(pos, dtype=np.float32) / float(res) + float(center)).astype(int)
    return np.clip(idx, 0, grid_size - 1)


def grid_to_world(idx, res, grid_size):
    center = grid_size // 2
    return (np.array(idx) - center) * res


def _reconstruct_path(parent_x, parent_y, start_idx, end_idx, res, grid_size):
    sx, sy = int(start_idx[0]), int(start_idx[1])
    cx, cy = int(end_idx[0]), int(end_idx[1])
    path = [(cx, cy)]
    guard = int(grid_size * grid_size) + 5
    while (cx != sx or cy != sy) and guard > 0:
        guard -= 1
        px = int(parent_x[cx, cy])
        py = int(parent_y[cx, cy])
        if px < 0 or py < 0:
            return None
        cx, cy = px, py
        path.append((cx, cy))
    if guard <= 0:
        return None
    path.reverse()
    path_arr = np.asarray(path, dtype=np.float32)
    center = float(grid_size // 2)
    return (path_arr - center) * float(res)


def _astar_grid_fast(grid_map, start, goal, res, inflate_obstacles=True, max_iter=5000):
    """
    Fast A* with equivalent search semantics:
    - 8-neighborhood
    - obstacle avoidance
    - near-goal stopping radius
    """
    if inflate_obstacles:
        grid_map = ndimage.binary_dilation(grid_map, iterations=2).astype(np.uint8)
    else:
        grid_map = np.asarray(grid_map, dtype=np.uint8)
    H, W = grid_map.shape
    if H <= 0 or W <= 0:
        return None

    s = world_to_grid(start, res, H)
    g = world_to_grid(goal, res, H)
    sx, sy = int(s[0]), int(s[1])
    gx, gy = int(g[0]), int(g[1])

    if grid_map[sx, sy] == 1 or grid_map[gx, gy] == 1:
        return None

    max_iter = int(max_iter)
    near_goal_radius2 = 3.0 * 3.0

    g_score = np.full((H, W), np.inf, dtype=np.float32)
    g_score[sx, sy] = 0.0
    closed = np.zeros((H, W), dtype=np.uint8)
    parent_x = np.full((H, W), -1, dtype=np.int32)
    parent_y = np.full((H, W), -1, dtype=np.int32)

    open_heap = []
    heapq.heappush(open_heap, (0.0, sx, sy))

    iter_count = 0
    while open_heap:
        iter_count += 1
        if iter_count > max_iter:
            break

        _, cx, cy = heapq.heappop(open_heap)
        if closed[cx, cy] != 0:
            continue
        closed[cx, cy] = 1

        dxg = float(cx - gx)
        dyg = float(cy - gy)
        if (dxg * dxg + dyg * dyg) < near_goal_radius2:
            return _reconstruct_path(parent_x, parent_y, (sx, sy), (cx, cy), res, H)

        g_curr = float(g_score[cx, cy])
        for dx, dy, step_cost in _NEIGHBORS:
            nx = cx + dx
            ny = cy + dy
            if nx < 0 or nx >= H or ny < 0 or ny >= W:
                continue
            if grid_map[nx, ny] == 1:
                continue
            tentative_g = g_curr + float(step_cost)
            old_g = float(g_score[nx, ny])
            if closed[nx, ny] != 0 and tentative_g >= old_g:
                continue
            if tentative_g >= old_g:
                continue

            parent_x[nx, ny] = cx
            parent_y[nx, ny] = cy
            g_score[nx, ny] = tentative_g
            if closed[nx, ny] != 0:
                closed[nx, ny] = 0
            f = tentative_g + math.hypot(float(nx - gx), float(ny - gy))
            heapq.heappush(open_heap, (f, nx, ny))

    return None


def _astar_grid_legacy(grid_map, start, goal, res, inflate_obstacles=True, max_iter=5000):
    if inflate_obstacles:
        grid_map = ndimage.binary_dilation(grid_map, iterations=2).astype(int)
    H, W = grid_map.shape

    start_idx = tuple(world_to_grid(start, res, H))
    goal_idx = tuple(world_to_grid(goal, res, H))
    if grid_map[start_idx] == 1 or grid_map[goal_idx] == 1:
        return None

    goal_x, goal_y = int(goal_idx[0]), int(goal_idx[1])
    max_iter = int(max_iter)
    near_goal_radius = 3.0

    def heuristic_xy(x, y):
        return math.hypot(x - goal_x, y - goal_y)

    open_set = []
    heapq.heappush(open_set, (0.0, start_idx))

    came_from = {}
    g_score = {start_idx: 0.0}

    visited = set()
    iter_count = 0

    while open_set:
        iter_count += 1
        if iter_count > max_iter:
            break
        _, current = heapq.heappop(open_set)
        cx, cy = int(current[0]), int(current[1])

        if heuristic_xy(cx, cy) < near_goal_radius:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start_idx)
            path.reverse()

            path_arr = np.asarray(path, dtype=np.float32)
            center = float(H // 2)
            return (path_arr - center) * float(res)

        visited.add(current)
        g_curr = g_score[current]

        for dx, dy, step_cost in _NEIGHBORS:
            nx = cx + dx
            ny = cy + dy
            if nx < 0 or nx >= H or ny < 0 or ny >= W:
                continue
            if grid_map[nx, ny] == 1:
                continue

            neighbor = (nx, ny)
            tentative_g = g_curr + step_cost
            if neighbor in visited and tentative_g >= g_score.get(neighbor, np.inf):
                continue

            if tentative_g < g_score.get(neighbor, np.inf):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                heapq.heappush(open_set, (tentative_g + heuristic_xy(nx, ny), neighbor))

    return None


def _astar_grid_legacy_opt(grid_map, start, goal, res, inflate_obstacles=True, max_iter=5000):
    """
    Legacy-equivalent A* with lower Python overhead.
    Search semantics intentionally match `_astar_grid_legacy`:
    - same 8-neighborhood costs
    - same near-goal stopping rule (heuristic < 3.0)
    - same "visited can be reopened if better g" behavior
    """
    if inflate_obstacles:
        grid_map = ndimage.binary_dilation(grid_map, iterations=2).astype(np.uint8)
    else:
        grid_map = np.asarray(grid_map, dtype=np.uint8)
    H, W = grid_map.shape

    start_idx = tuple(world_to_grid(start, res, H))
    goal_idx = tuple(world_to_grid(goal, res, H))
    if grid_map[start_idx] == 1 or grid_map[goal_idx] == 1:
        return None

    goal_x, goal_y = int(goal_idx[0]), int(goal_idx[1])
    sx, sy = int(start_idx[0]), int(start_idx[1])
    max_iter = int(max_iter)
    near_goal_radius = 3.0

    open_set = []
    heapq.heappush(open_set, (0.0, (sx, sy)))

    g_score = np.full((H, W), np.inf, dtype=np.float64)
    g_score[sx, sy] = 0.0
    parent_x = np.full((H, W), -1, dtype=np.int32)
    parent_y = np.full((H, W), -1, dtype=np.int32)
    visited = np.zeros((H, W), dtype=np.uint8)

    iter_count = 0
    heuristic = math.hypot

    while open_set:
        iter_count += 1
        if iter_count > max_iter:
            break
        _, current = heapq.heappop(open_set)
        cx, cy = int(current[0]), int(current[1])

        if heuristic(cx - goal_x, cy - goal_y) < near_goal_radius:
            return _reconstruct_path(parent_x, parent_y, (sx, sy), (cx, cy), res, H)

        visited[cx, cy] = 1
        g_curr = float(g_score[cx, cy])

        for dx, dy, step_cost in _NEIGHBORS:
            nx = cx + dx
            ny = cy + dy
            if nx < 0 or nx >= H or ny < 0 or ny >= W:
                continue
            if grid_map[nx, ny] == 1:
                continue

            tentative_g = g_curr + float(step_cost)
            old_g = float(g_score[nx, ny])
            if visited[nx, ny] != 0 and tentative_g >= old_g:
                continue

            if tentative_g < old_g:
                parent_x[nx, ny] = cx
                parent_y[nx, ny] = cy
                g_score[nx, ny] = tentative_g
                heapq.heappush(open_set, (tentative_g + heuristic(nx - goal_x, ny - goal_y), (nx, ny)))

    return None


def astar_grid(grid_map, start, goal, res, inflate_obstacles=True, max_iter=5000):
    # Keep explicit switch for the experimental fast variant.
    if os.environ.get("ASTAR_USE_FAST", "0") == "1":
        return _astar_grid_fast(grid_map, start, goal, res, inflate_obstacles, max_iter)
    # Optional switch for the array-backed legacy-equivalent implementation.
    if os.environ.get("ASTAR_USE_LEGACY_OPT", "0") == "1":
        return _astar_grid_legacy_opt(grid_map, start, goal, res, inflate_obstacles, max_iter)
    # Safety-first default: keep the reference legacy implementation.
    return _astar_grid_legacy(grid_map, start, goal, res, inflate_obstacles, max_iter)
