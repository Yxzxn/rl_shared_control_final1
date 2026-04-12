import numpy as np
import scipy.ndimage as ndimage
from skimage.morphology import skeletonize
import heapq


class VoronoiTrajectoryGenerator:
    """Algorithm 2: Voronoi-based Human Trajectory Generation"""

    def __init__(self, grid_map, resolution=0.1, robot_radius=0.2):
        self.grid_map = grid_map
        self.res = resolution
        self.robot_radius = robot_radius
        self.grid_size = grid_map.shape[0]
        # Drop narrow Voronoi branches that are unsafe for robot passage.
        self.min_edge_clearance = float(self.robot_radius + 0.05)
        self._nearest_seed_label = np.zeros_like(self.grid_map, dtype=np.int16)
        self._boundary_seed_labels = np.zeros((4,), dtype=np.int32)
        self.graph_nodes_idx = np.zeros((0, 2), dtype=np.int32)
        self.graph_edges = []
        self.graph_adj = {}
        self._edge_lookup = {}
        self.last_debug = {}
        self._build_voronoi()
        self._build_voronoi_graph()

    def _build_voronoi(self):
        occ = (self.grid_map > 0).astype(np.uint8)

        # Seed labels: obstacle components + four map boundaries.
        seed_labels = np.zeros_like(occ, dtype=np.int32)
        comp, n_comp = ndimage.label(occ, structure=np.ones((3, 3), dtype=np.uint8))
        if int(n_comp) > 0:
            seed_labels[comp > 0] = comp[comp > 0]
        next_lbl = int(max(1, n_comp) + 1)
        top_lbl = next_lbl
        seed_labels[0, :] = top_lbl       # top boundary
        next_lbl += 1
        bottom_lbl = next_lbl
        seed_labels[-1, :] = bottom_lbl   # bottom boundary
        next_lbl += 1
        left_lbl = next_lbl
        seed_labels[:, 0] = left_lbl      # left boundary
        next_lbl += 1
        right_lbl = next_lbl
        seed_labels[:, -1] = right_lbl    # right boundary
        self._boundary_seed_labels = np.asarray([top_lbl, bottom_lbl, left_lbl, right_lbl], dtype=np.int32)

        occ_seed = (seed_labels > 0).astype(np.uint8)
        empty_space = (1 - occ_seed).astype(np.uint8)
        dist_cells, nearest_idx = ndimage.distance_transform_edt(
            empty_space, return_indices=True
        )
        self.dist_map = dist_cells.astype(np.float32) * float(self.res)
        free_mask = (occ_seed == 0) & (self.dist_map > self.robot_radius + 1e-4)

        nearest_lbl = seed_labels[nearest_idx[0], nearest_idx[1]].astype(np.int32)
        self._nearest_seed_label = nearest_lbl.astype(np.int16)
        dvd = np.zeros_like(self.grid_map, dtype=np.uint8)
        for dx, dy in (
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ):
            x0 = max(0, dx)
            x1 = min(self.grid_size, self.grid_size + dx)
            y0 = max(0, dy)
            y1 = min(self.grid_size, self.grid_size + dy)
            if x1 <= x0 or y1 <= y0:
                continue
            a = nearest_lbl[x0:x1, y0:y1]
            b = nearest_lbl[x0 - dx : x1 - dx, y0 - dy : y1 - dy]
            dvd[x0:x1, y0:y1] |= (a != b).astype(np.uint8)
        dvd = (dvd > 0) & free_mask

        # Thin DVD to graph-like skeleton and prune very narrow branches.
        self.skeleton = skeletonize(dvd).astype(np.uint8)
        if int(np.sum(self.skeleton)) == 0:
            safe_space = (self.dist_map > self.min_edge_clearance).astype(np.uint8)
            self.skeleton = skeletonize(safe_space).astype(np.uint8)
        if int(np.sum(self.skeleton)) == 0:
            self.skeleton = free_mask.astype(np.uint8)
        self.skel_coords = np.argwhere(self.skeleton > 0).astype(np.int32)

    def _build_voronoi_graph(self):
        """Convert skeleton pixels to a compact node-edge Voronoi graph."""
        skel = (self.skeleton > 0).astype(np.uint8)
        if int(np.sum(skel)) == 0:
            self.graph_nodes_idx = np.zeros((0, 2), dtype=np.int32)
            self.graph_edges = []
            self.graph_adj = {}
            self._edge_lookup = {}
            return

        # Degree on 8-neighborhood within skeleton.
        deg = np.zeros_like(skel, dtype=np.int16)
        for x, y in np.argwhere(skel > 0):
            cnt = 0
            for nx, ny in self._neighbors8((int(x), int(y))):
                if skel[nx, ny] > 0:
                    cnt += 1
            deg[int(x), int(y)] = int(cnt)

        # Voronoi graph nodes: branch points / endpoints.
        node_mask = (skel > 0) & (deg != 2)
        node_coords = np.argwhere(node_mask > 0).astype(np.int32)

        # Pure cycle fallback: if all degree==2, inject two anchors.
        if len(node_coords) == 0 and len(self.skel_coords) > 0:
            p0 = self.skel_coords[0]
            d2 = np.sum((self.skel_coords.astype(np.float32) - p0.astype(np.float32)[None, :]) ** 2, axis=1)
            p1 = self.skel_coords[int(np.argmax(d2))]
            node_coords = np.asarray([p0, p1], dtype=np.int32)

        if len(node_coords) == 0:
            self.graph_nodes_idx = np.zeros((0, 2), dtype=np.int32)
            self.graph_edges = []
            self.graph_adj = {}
            self._edge_lookup = {}
            return

        node_tuples = [tuple(int(v) for v in p.tolist()) for p in node_coords]
        node_set = set(node_tuples)
        node_id = {p: i for i, p in enumerate(node_tuples)}

        visited_link = set()  # directed pixel-links
        edges = []
        adj = {i: [] for i in range(len(node_tuples))}

        def _pixel_neighbors(px):
            out = []
            for n in self._neighbors8(px):
                if skel[n[0], n[1]] > 0 and self.dist_map[n[0], n[1]] > self.min_edge_clearance:
                    out.append((int(n[0]), int(n[1])))
            return out

        for p in node_tuples:
            u = node_id[p]
            for n in _pixel_neighbors(p):
                if (p, n) in visited_link:
                    continue

                path = [p, n]
                seg_pairs = [(p, n)]
                prev = p
                cur = n

                # Walk until next node.
                ok = True
                for _ in range(4096):
                    if cur in node_set:
                        break
                    nbrs = [q for q in _pixel_neighbors(cur) if q != prev]
                    if len(nbrs) <= 0:
                        ok = False
                        break
                    # Keep along chain; if multiple choices appear, pick nearest to
                    # current direction to avoid branching drift.
                    if len(nbrs) == 1:
                        nxt = nbrs[0]
                    else:
                        dcur = np.asarray(cur, dtype=np.float32) - np.asarray(prev, dtype=np.float32)
                        best = None
                        best_cos = -1e9
                        for cand in nbrs:
                            dc = np.asarray(cand, dtype=np.float32) - np.asarray(cur, dtype=np.float32)
                            nc = float(np.linalg.norm(dc) * np.linalg.norm(dcur) + 1e-9)
                            cs = float(np.dot(dc, dcur) / nc)
                            if cs > best_cos:
                                best_cos = cs
                                best = cand
                        nxt = best
                    path.append(nxt)
                    seg_pairs.append((cur, nxt))
                    prev, cur = cur, nxt
                if (not ok) or (cur not in node_set):
                    for a, b in seg_pairs:
                        visited_link.add((a, b))
                        visited_link.add((b, a))
                    continue

                v = node_id[cur]
                if u == v:
                    for a, b in seg_pairs:
                        visited_link.add((a, b))
                        visited_link.add((b, a))
                    continue

                pix = np.asarray(path, dtype=np.int32)
                if len(pix) < 2:
                    for a, b in seg_pairs:
                        visited_link.add((a, b))
                        visited_link.add((b, a))
                    continue
                clear = float(np.min(self.dist_map[pix[:, 0], pix[:, 1]]))
                if clear <= self.min_edge_clearance:
                    for a, b in seg_pairs:
                        visited_link.add((a, b))
                        visited_link.add((b, a))
                    continue
                seg = np.linalg.norm(np.diff(pix.astype(np.float32), axis=0), axis=1)
                length_m = float(np.sum(seg) * float(self.res))
                eid = len(edges)
                edges.append(
                    {
                        "u": int(u),
                        "v": int(v),
                        "pixels_idx": pix,
                        "length_m": length_m,
                        "min_clearance_m": clear,
                    }
                )
                adj[u].append((int(v), int(eid)))
                adj[v].append((int(u), int(eid)))

                for a, b in seg_pairs:
                    visited_link.add((a, b))
                    visited_link.add((b, a))

        # Keep largest connected component for stable path sampling.
        if len(edges) > 0:
            comp_id = np.full((len(node_tuples),), -1, dtype=np.int32)
            cid = 0
            for i in range(len(node_tuples)):
                if comp_id[i] >= 0:
                    continue
                stack = [i]
                comp_id[i] = cid
                while stack:
                    cur = stack.pop()
                    for nb, _ in adj.get(cur, []):
                        if comp_id[nb] < 0:
                            comp_id[nb] = cid
                            stack.append(nb)
                cid += 1
            sizes = np.bincount(comp_id[comp_id >= 0])
            keep_c = int(np.argmax(sizes)) if len(sizes) > 0 else 0
            keep_nodes = set(np.where(comp_id == keep_c)[0].tolist())
            node_old2new = {}
            kept_coords = []
            for oi in sorted(keep_nodes):
                node_old2new[int(oi)] = len(kept_coords)
                kept_coords.append(node_coords[int(oi)])
            kept_edges = []
            kept_adj = {i: [] for i in range(len(kept_coords))}
            for e in edges:
                if int(e["u"]) not in keep_nodes or int(e["v"]) not in keep_nodes:
                    continue
                nu = int(node_old2new[int(e["u"])])
                nv = int(node_old2new[int(e["v"])])
                if nu == nv:
                    continue
                eid = len(kept_edges)
                kept_edges.append(
                    {
                        "u": nu,
                        "v": nv,
                        "pixels_idx": np.asarray(e["pixels_idx"], dtype=np.int32),
                        "length_m": float(e["length_m"]),
                        "min_clearance_m": float(e["min_clearance_m"]),
                    }
                )
                kept_adj[nu].append((nv, eid))
                kept_adj[nv].append((nu, eid))
            node_coords = np.asarray(kept_coords, dtype=np.int32) if len(kept_coords) > 0 else np.zeros((0, 2), dtype=np.int32)
            edges = kept_edges
            adj = kept_adj

        self.graph_nodes_idx = np.asarray(node_coords, dtype=np.int32)
        self.graph_edges = edges
        self.graph_adj = adj
        self._edge_lookup = {}
        for eid, e in enumerate(self.graph_edges):
            u = int(e["u"])
            v = int(e["v"])
            self._edge_lookup[(u, v)] = (eid, 1)
            self._edge_lookup[(v, u)] = (eid, -1)

    def generate_human_like_trajectory(self, start_pos, goal_pos):
        start_pos = np.asarray(start_pos, dtype=np.float32)
        goal_pos = np.asarray(goal_pos, dtype=np.float32)
        start_idx = self._pos_to_idx(start_pos)
        goal_idx = self._pos_to_idx(goal_pos)
        self.last_debug = {
            "start_idx": np.asarray(start_idx, dtype=np.int32),
            "goal_idx": np.asarray(goal_idx, dtype=np.int32),
            "start_node_idx": np.asarray(start_idx, dtype=np.int32),
            "goal_node_idx": np.asarray(goal_idx, dtype=np.int32),
            "start_node_world": np.asarray(start_pos, dtype=np.float32),
            "goal_node_world": np.asarray(goal_pos, dtype=np.float32),
            "nearest_seed_label": self._nearest_seed_label.astype(np.int16),
            "boundary_seed_labels": self._boundary_seed_labels.astype(np.int32),
            "dvd": self.skeleton.astype(np.uint8),
            "sampled_nodes_idx": np.zeros((0, 2), dtype=np.int32),
            "goal_to_start_path_idx": np.zeros((0, 2), dtype=np.int32),
            "start_to_goal_path_idx": np.zeros((0, 2), dtype=np.int32),
            "selected_path_idx": np.zeros((0, 2), dtype=np.int32),
            "loop_path_idx": np.zeros((0, 2), dtype=np.int32),
            "init_path_world": np.zeros((0, 2), dtype=np.float32),
            "corridor_centers_world": np.zeros((0, 2), dtype=np.float32),
            "corridor_radii_m": np.zeros((0,), dtype=np.float32),
            "via_points_world": np.zeros((0, 2), dtype=np.float32),
            "smooth_path_world": np.zeros((0, 2), dtype=np.float32),
            "dense_path_world": np.zeros((0, 2), dtype=np.float32),
            "voronoi_graph_nodes_idx": np.asarray(self.graph_nodes_idx, dtype=np.int32),
            "voronoi_graph_edge_endpoints_idx": np.asarray(
                [[int(e["u"]), int(e["v"])] for e in self.graph_edges], dtype=np.int32
            )
            if len(self.graph_edges) > 0
            else np.zeros((0, 2), dtype=np.int32),
        }

        start_gid = self._nearest_graph_node_id(start_idx)
        goal_gid = self._nearest_graph_node_id(goal_idx)
        if start_gid is None or goal_gid is None or len(self.graph_edges) <= 0:
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
            self.last_debug["dense_path_world"] = dense
            self.last_debug["smooth_path_world"] = dense.copy()
            return dense
        start_node = tuple(int(x) for x in self.graph_nodes_idx[int(start_gid)].tolist())
        goal_node = tuple(int(x) for x in self.graph_nodes_idx[int(goal_gid)].tolist())
        start_node_arr = np.asarray(start_node, dtype=np.int32)
        goal_node_arr = np.asarray(goal_node, dtype=np.int32)
        start_on_voro = self._idx_to_pos(start_node_arr).astype(np.float32)
        goal_on_voro = self._idx_to_pos(goal_node_arr).astype(np.float32)
        self.last_debug["start_node_idx"] = start_node_arr
        self.last_debug["goal_node_idx"] = goal_node_arr
        self.last_debug["start_node_world"] = start_on_voro
        self.last_debug["goal_node_world"] = goal_on_voro

        # 1) Graph-level paper-faithful loop construction:
        # sample one simple path goal->start and another start->goal on the
        # Voronoi graph, then concatenate into a loop.
        goal_to_start_nodes = self._sample_one_simple_path_graph(goal_gid, start_gid, max_tries=16)
        if goal_to_start_nodes is None:
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
            self.last_debug["dense_path_world"] = dense
            self.last_debug["smooth_path_world"] = dense.copy()
            return dense
        avoid_e = self._edge_ids_from_node_path(goal_to_start_nodes)
        start_to_goal_nodes = self._sample_one_simple_path_graph(
            start_gid,
            goal_gid,
            max_tries=16,
            avoid_edges=avoid_e,
        )
        if start_to_goal_nodes is None:
            start_to_goal_nodes = self._sample_one_simple_path_graph(start_gid, goal_gid, max_tries=8, avoid_edges=None)
        if start_to_goal_nodes is None:
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
            self.last_debug["dense_path_world"] = dense
            self.last_debug["smooth_path_world"] = dense.copy()
            return dense

        goal_to_start = self._expand_graph_node_path(goal_to_start_nodes)
        start_to_goal = self._expand_graph_node_path(start_to_goal_nodes)
        if len(goal_to_start) < 3 or len(start_to_goal) < 3:
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
            self.last_debug["dense_path_world"] = dense
            self.last_debug["smooth_path_world"] = dense.copy()
            return dense
        self.last_debug["goal_to_start_path_idx"] = np.asarray(goal_to_start, dtype=np.int32)
        self.last_debug["start_to_goal_path_idx"] = np.asarray(start_to_goal, dtype=np.int32)

        sampled_nodes = []
        for node_path in (goal_to_start_nodes, start_to_goal_nodes):
            for gid in node_path:
                if gid < 0 or gid >= len(self.graph_nodes_idx):
                    continue
                sampled_nodes.append(self.graph_nodes_idx[int(gid)])
        if len(sampled_nodes) > 0:
            sampled_nodes = np.asarray(sampled_nodes, dtype=np.int32)
            sampled_nodes = np.unique(sampled_nodes, axis=0)
            if len(sampled_nodes) > 10:
                take = np.sort(np.random.choice(len(sampled_nodes), size=10, replace=False))
                sampled_nodes = sampled_nodes[take]
            self.last_debug["sampled_nodes_idx"] = sampled_nodes

        loop_path = self._build_closed_loop(goal_to_start, start_to_goal)
        self.last_debug["loop_path_idx"] = np.asarray(loop_path, dtype=np.int32)
        path_idx = self._derive_detour_start_to_goal(goal_to_start, start_to_goal)
        if len(path_idx) < 3:
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
            self.last_debug["dense_path_world"] = dense
            self.last_debug["smooth_path_world"] = dense.copy()
            return dense
        path_idx_arr = np.asarray(path_idx, dtype=np.int32)
        self.last_debug["selected_path_idx"] = path_idx_arr
        init_world = np.asarray([self._idx_to_pos(p) for p in path_idx], dtype=np.float32)
        self.last_debug["init_path_world"] = init_world

        # 2) Corridor sampling on selected skeleton path.
        via_points, cor_centers, cor_radii = self._corridor_via_points(
            path_idx, start_on_voro, goal_on_voro
        )
        self.last_debug["corridor_centers_world"] = np.asarray(cor_centers, dtype=np.float32)
        self.last_debug["corridor_radii_m"] = np.asarray(cor_radii, dtype=np.float32)
        via_points = self._remove_duplicates(np.asarray(via_points, dtype=np.float32))
        self.last_debug["via_points_world"] = via_points
        if len(via_points) < 3:
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
            self.last_debug["dense_path_world"] = dense
            self.last_debug["smooth_path_world"] = dense.copy()
            return dense

        # 3) Smooth + dense equidistant resampling.
        smooth = self._smooth_path(via_points)
        self.last_debug["smooth_path_world"] = smooth
        dense = self._resample_equidistant(smooth, step=max(float(self.res), 1e-3))
        if len(dense) < 2:
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)

        # Enforce start/goal anchors and repair collisions on segments.
        dense = self._attach_endpoints_and_repair(dense, start_pos, goal_pos)
        dense = self._resample_equidistant(dense, step=max(float(self.res), 1e-3))
        if len(dense) < 2:
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
        dense[0] = start_pos
        dense[-1] = goal_pos
        dense = self._repair_dense_path(dense)
        self.last_debug["dense_path_world"] = dense
        return dense.astype(np.float32)

    def _pos_to_idx(self, pos):
        center = self.grid_size / 2.0
        idx = np.clip(np.rint(np.array(pos, dtype=np.float32) / self.res + center), 0, self.grid_size - 1)
        return int(idx[0]), int(idx[1])

    def _idx_to_pos(self, idx):
        center = self.grid_size / 2.0
        pos = (np.array(idx) - center) * self.res
        return pos

    def _remove_duplicates(self, pts):
        if len(pts) <= 1:
            return pts
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        valid = np.insert(diffs > 1e-3, 0, True)
        return pts[valid]

    def _neighbors8(self, node):
        x, y = int(node[0]), int(node[1])
        out = []
        for i, j in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = x + i, y + j
            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                out.append((nx, ny))
        return out

    def _skeleton_neighbors(self, node):
        nbrs = []
        for n in self._neighbors8(node):
            if (
                self.skeleton[n[0], n[1]] > 0
                and self.grid_map[n[0], n[1]] == 0
                and self.dist_map[n[0], n[1]] > self.min_edge_clearance
            ):
                nbrs.append(n)
        return nbrs

    def _nearest_skeleton_node(self, node):
        x, y = int(node[0]), int(node[1])
        if 0 <= x < self.grid_size and 0 <= y < self.grid_size and self.skeleton[x, y] > 0:
            return (x, y)
        if len(self.skel_coords) == 0:
            return None
        dif = self.skel_coords - np.asarray([x, y], dtype=np.int32)[None, :]
        d2 = np.sum(dif.astype(np.float32) ** 2, axis=1)
        best = self.skel_coords[int(np.argmin(d2))]
        return (int(best[0]), int(best[1]))

    def _nearest_graph_node_id(self, node_idx):
        if self.graph_nodes_idx is None or len(self.graph_nodes_idx) == 0:
            return None
        n = np.asarray(node_idx, dtype=np.int32)
        d2 = np.sum((self.graph_nodes_idx.astype(np.float32) - n.astype(np.float32)[None, :]) ** 2, axis=1)
        return int(np.argmin(d2))

    def _edge_ids_from_node_path(self, node_path):
        out = []
        if node_path is None or len(node_path) < 2:
            return out
        for i in range(len(node_path) - 1):
            u = int(node_path[i])
            v = int(node_path[i + 1])
            item = self._edge_lookup.get((u, v), None)
            if item is not None:
                out.append(int(item[0]))
        return out

    def _expand_graph_node_path(self, node_path):
        if node_path is None or len(node_path) == 0:
            return []
        if len(node_path) == 1:
            u = int(node_path[0])
            if u < 0 or u >= len(self.graph_nodes_idx):
                return []
            p = self.graph_nodes_idx[u]
            return [(int(p[0]), int(p[1]))]

        pix = []
        for i in range(len(node_path) - 1):
            u = int(node_path[i])
            v = int(node_path[i + 1])
            item = self._edge_lookup.get((u, v), None)
            if item is None:
                return []
            eid, sign = int(item[0]), int(item[1])
            epx = np.asarray(self.graph_edges[eid]["pixels_idx"], dtype=np.int32)
            if sign < 0:
                epx = epx[::-1]
            if len(epx) <= 0:
                continue
            if len(pix) == 0:
                pix.extend([tuple(int(x) for x in p.tolist()) for p in epx])
            else:
                pix.extend([tuple(int(x) for x in p.tolist()) for p in epx[1:]])
        return self._compress_loops(pix)

    def _single_prob_dfs_graph(self, start_node, goal_node, avoid_edges=None, max_steps=3000):
        avoid = set() if avoid_edges is None else set(int(e) for e in avoid_edges)
        path = [int(start_node)]
        in_path = {int(start_node)}
        steps = [0]

        def _dfs(cur):
            if steps[0] >= int(max_steps):
                return False
            steps[0] += 1
            if int(cur) == int(goal_node):
                return True
            nbrs = []
            for nb, eid in self.graph_adj.get(int(cur), []):
                if int(eid) in avoid:
                    continue
                if int(nb) in in_path:
                    continue
                nbrs.append((int(nb), int(eid)))
            if len(nbrs) <= 0:
                return False
            order = np.random.permutation(len(nbrs))
            for oi in order.tolist():
                nb = int(nbrs[oi][0])
                path.append(nb)
                in_path.add(nb)
                if _dfs(nb):
                    return True
                in_path.remove(nb)
                path.pop()
            return False

        ok = _dfs(int(start_node))
        if ok and len(path) >= 2:
            return [int(x) for x in path]
        return None

    def _shortest_path_graph(self, start_node, goal_node, avoid_edges=None):
        avoid = set() if avoid_edges is None else set(int(e) for e in avoid_edges)
        start = int(start_node)
        goal = int(goal_node)
        if start == goal:
            return [start]

        heap = [(0.0, start)]
        came = {}
        dist = {start: 0.0}
        closed = set()
        while heap:
            gc, cur = heapq.heappop(heap)
            cur = int(cur)
            if cur in closed:
                continue
            if cur == goal:
                path = [cur]
                while cur in came:
                    cur = int(came[cur])
                    path.append(cur)
                return path[::-1]
            closed.add(cur)
            for nb, eid in self.graph_adj.get(cur, []):
                nb = int(nb)
                if int(eid) in avoid:
                    continue
                w = float(self.graph_edges[int(eid)]["length_m"])
                ng = float(gc + w)
                if ng < float(dist.get(nb, np.inf)):
                    dist[nb] = ng
                    came[nb] = cur
                    heapq.heappush(heap, (ng, nb))
        return None

    def _sample_one_simple_path_graph(self, start_node, goal_node, max_tries=16, avoid_edges=None):
        if start_node is None or goal_node is None:
            return None
        if int(start_node) == int(goal_node):
            return [int(start_node)]
        for _ in range(int(max(1, max_tries))):
            p = self._single_prob_dfs_graph(
                int(start_node),
                int(goal_node),
                avoid_edges=avoid_edges,
                max_steps=max(120, 5 * max(1, len(self.graph_nodes_idx))),
            )
            if p is not None and len(p) >= 2:
                return p
        p = self._shortest_path_graph(int(start_node), int(goal_node), avoid_edges=avoid_edges)
        if p is not None and len(p) >= 2:
            return p
        if avoid_edges is not None and len(avoid_edges) > 0:
            p = self._shortest_path_graph(int(start_node), int(goal_node), avoid_edges=None)
            if p is not None and len(p) >= 2:
                return p
        return None

    def _sample_probabilistic_paths(self, start, goal, num_paths=6):
        uniq = set()
        paths = []
        for _ in range(int(max(1, num_paths))):
            p = self._single_prob_dfs(start, goal, max_steps=2200)
            if not p or len(p) < 3:
                continue
            p = self._compress_loops(p)
            key = tuple(p[:: max(1, len(p) // 40)])
            if key in uniq:
                continue
            uniq.add(key)
            paths.append(p)

        # Fallback with deterministic graph search for robustness.
        if len(paths) == 0:
            p = self._astar_skeleton(start, goal)
            if p:
                paths.append(self._compress_loops(p))
        return paths

    def _sample_one_simple_path(self, start, goal, max_tries=8):
        for _ in range(int(max(1, max_tries))):
            p = self._single_prob_dfs(start, goal, max_steps=2200)
            if p and len(p) >= 3:
                return self._compress_loops(p)
        p = self._astar_skeleton(start, goal)
        if p and len(p) >= 3:
            return self._compress_loops(p)
        return None

    def _build_closed_loop(self, goal_to_start, start_to_goal):
        if len(goal_to_start) == 0:
            return list(start_to_goal)
        if len(start_to_goal) == 0:
            return list(goal_to_start)
        # goal->start + start->goal => closed loop around two homotopy paths.
        loop = list(goal_to_start) + list(start_to_goal[1:])
        return self._compress_loops(loop)

    def _derive_detour_start_to_goal(self, goal_to_start, start_to_goal):
        # Two start->goal alternatives from loop constituents:
        # route_a: reverse(goal->start), route_b: start->goal.
        route_a = list(goal_to_start[::-1])
        route_b = list(start_to_goal)
        if len(route_a) < 3:
            return route_b
        if len(route_b) < 3:
            return route_a

        # Build common-node correspondence list (ia, ib, node) in interior ranges.
        idx_b = {}
        for i, n in enumerate(route_b):
            idx_b.setdefault(n, []).append(i)

        la = max(1, len(route_a) - 1)
        lb = max(1, len(route_b) - 1)
        cand = []
        for ia, n in enumerate(route_a):
            if ia <= int(0.12 * la) or ia >= int(0.90 * la):
                continue
            ib_list = idx_b.get(n, [])
            for ib in ib_list:
                if ib <= int(0.12 * lb) or ib >= int(0.90 * lb):
                    continue
                fa = float(ia) / float(la)
                fb = float(ib) / float(lb)
                # Keep switches roughly aligned in progress on both routes.
                if abs(fa - fb) > 0.22:
                    continue
                cand.append((ia, ib, n))

        if len(cand) == 0:
            # fallback: use longer route when no valid crossing exists
            return route_a if len(route_a) > len(route_b) else route_b

        # Select 2~3 monotone switches to emulate temporary deviations/recoveries.
        target_fracs = [0.28, 0.52, 0.72]
        min_step_a = max(6, int(0.10 * la))
        min_step_b = max(6, int(0.10 * lb))
        selected = []
        last_ia = -10**9
        last_ib = -10**9
        for tf in target_fracs:
            best = None
            best_s = 1e9
            for ia, ib, n in cand:
                if ia <= last_ia + min_step_a or ib <= last_ib + min_step_b:
                    continue
                fa = float(ia) / float(la)
                fb = float(ib) / float(lb)
                s = abs(fa - tf) + abs(fb - tf) + 0.35 * abs(fa - fb)
                if s < best_s:
                    best_s = s
                    best = (ia, ib, n)
            if best is not None:
                selected.append(best)
                last_ia, last_ib = int(best[0]), int(best[1])

        if len(selected) == 0:
            # Single-switch fallback.
            best = min(
                cand,
                key=lambda x: abs(float(x[0]) / float(la) - 0.52)
                + abs(float(x[1]) / float(lb) - 0.52)
                + 0.45 * abs(float(x[0]) / float(la) - float(x[1]) / float(lb)),
            )
            selected = [best]

        # Build a single start->goal path with multi-segment route switching.
        out = [route_a[0]]
        on_a = True
        pa = 0
        pb = 0
        for ia, ib, _ in selected:
            ia = int(np.clip(ia, pa, len(route_a) - 2))
            ib = int(np.clip(ib, pb, len(route_b) - 2))
            if on_a:
                out.extend(route_a[pa + 1 : ia + 1])
                pa = ia
                pb = ib
                on_a = False
            else:
                out.extend(route_b[pb + 1 : ib + 1])
                pb = ib
                pa = ia
                on_a = True

        if on_a:
            out.extend(route_a[pa + 1 :])
        else:
            out.extend(route_b[pb + 1 :])

        mixed = self._compress_loops(out)
        if len(mixed) >= 3:
            return mixed
        return route_a if len(route_a) > len(route_b) else route_b

    def _single_prob_dfs(self, start, goal, max_steps=1800):
        goal_arr = np.asarray(goal, dtype=np.float32)
        stack = [tuple(start)]
        visited = {tuple(start)}
        steps = 0
        goal_tol = 1.5

        while len(stack) > 0 and steps < int(max_steps):
            steps += 1
            cur = stack[-1]
            if np.linalg.norm(np.asarray(cur, dtype=np.float32) - goal_arr) <= goal_tol and len(stack) >= 6:
                return list(stack)

            nbrs = self._skeleton_neighbors(cur)
            cand = [n for n in nbrs if n not in visited]

            if len(cand) == 0:
                visited.discard(cur)
                stack.pop()
                continue

            next_node = self._choose_probabilistic_next(cand)
            stack.append(next_node)
            visited.add(next_node)

        return None

    def _choose_probabilistic_next(self, candidates):
        # Paper-style probabilistic DFS: uniformly choose an unvisited neighbor.
        idx = int(np.random.randint(0, len(candidates)))
        return candidates[idx]

    def _merge_paths_with_switch(self, path_a, path_b):
        if len(path_a) < 3:
            return path_b
        if len(path_b) < 3:
            return path_a
        arr_a = np.asarray(path_a, dtype=np.int32)
        arr_b = np.asarray(path_b, dtype=np.int32)
        # Switch around the middle section to emulate temporary deviation.
        cut_a = int(np.clip(np.random.randint(max(1, len(arr_a) // 3), max(2, (2 * len(arr_a)) // 3)), 1, len(arr_a) - 2))
        pivot = arr_a[cut_a]
        d2 = np.sum((arr_b - pivot[None, :]) ** 2, axis=1)
        cut_b = int(np.argmin(d2))
        merged = np.vstack((arr_a[: cut_a + 1], arr_b[cut_b + 1 :]))
        merged_list = [tuple(int(x) for x in p) for p in merged.tolist()]
        merged_list = self._compress_loops(merged_list)
        if len(merged_list) < 3:
            return path_a if len(path_a) <= len(path_b) else path_b
        return merged_list

    def _compress_loops(self, path):
        out = []
        pos = {}
        for node in path:
            if node in pos:
                cut = pos[node]
                out = out[: cut + 1]
                pos = {n: i for i, n in enumerate(out)}
            else:
                pos[node] = len(out)
                out.append(node)
        return out

    def _path_score(self, path, goal):
        arr = np.asarray(path, dtype=np.float32)
        if len(arr) <= 1:
            return 1e9
        seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        length = float(np.sum(seg))
        clear = float(np.mean([self.dist_map[int(p[0]), int(p[1])] for p in path]))
        goal_err = float(np.linalg.norm(arr[-1] - np.asarray(goal, dtype=np.float32)))
        return length + 0.8 * goal_err - 0.6 * clear

    def _select_path(self, candidates, goal):
        scored = sorted(((self._path_score(p, goal), p) for p in candidates), key=lambda x: x[0])
        topk = min(3, len(scored))
        if topk <= 1:
            return scored[0][1]
        pick = int(np.random.randint(0, topk))
        return scored[pick][1]

    def _is_world_free(self, pos):
        idx = self._pos_to_idx(pos)
        # Enforce footprint-aware clearance to avoid trajectories grazing obstacles.
        min_clear = float(self.robot_radius + 0.02)
        return (self.grid_map[idx[0], idx[1]] == 0) and (float(self.dist_map[idx[0], idx[1]]) >= min_clear)

    def _nearest_free_world(self, pos):
        idx = self._pos_to_idx(pos)
        min_clear = float(self.robot_radius + 0.02)
        if (self.grid_map[idx[0], idx[1]] == 0) and (float(self.dist_map[idx[0], idx[1]]) >= min_clear):
            return self._idx_to_pos(idx).astype(np.float32)
        cx, cy = int(idx[0]), int(idx[1])
        for rad in range(1, 7):
            x0, x1 = max(0, cx - rad), min(self.grid_size - 1, cx + rad)
            y0, y1 = max(0, cy - rad), min(self.grid_size - 1, cy + rad)
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    if (self.grid_map[x, y] == 0) and (float(self.dist_map[x, y]) >= min_clear):
                        return self._idx_to_pos((x, y)).astype(np.float32)
        return self._idx_to_pos(idx).astype(np.float32)

    def _nearest_free_idx(self, idx):
        x, y = int(idx[0]), int(idx[1])
        x = int(np.clip(x, 0, self.grid_size - 1))
        y = int(np.clip(y, 0, self.grid_size - 1))
        if self.grid_map[x, y] == 0:
            return (x, y)
        for rad in range(1, 10):
            x0, x1 = max(0, x - rad), min(self.grid_size - 1, x + rad)
            y0, y1 = max(0, y - rad), min(self.grid_size - 1, y + rad)
            for xi in range(x0, x1 + 1):
                for yi in range(y0, y1 + 1):
                    if self.grid_map[xi, yi] == 0:
                        return (xi, yi)
        return (x, y)

    def _segment_collision_free(self, a, b):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        d = float(np.linalg.norm(b - a))
        n = max(2, int(np.ceil(d / max(0.5 * float(self.res), 1e-4))) + 1)
        ts = np.linspace(0.0, 1.0, n, dtype=np.float32)
        pts = (1.0 - ts[:, None]) * a[None, :] + ts[:, None] * b[None, :]
        min_clear = float(self.robot_radius + 0.02)
        for p in pts:
            idx = self._pos_to_idx(p)
            if self.grid_map[idx[0], idx[1]] != 0:
                return False
            if float(self.dist_map[idx[0], idx[1]]) < min_clear:
                return False
        return True

    def _astar_free_idx(self, start_idx, goal_idx, max_iter=12000):
        start = self._nearest_free_idx(start_idx)
        goal = self._nearest_free_idx(goal_idx)
        if start == goal:
            return [start]
        if self.grid_map[start[0], start[1]] != 0 or self.grid_map[goal[0], goal[1]] != 0:
            return None

        def h(a, b):
            dx = float(a[0] - b[0])
            dy = float(a[1] - b[1])
            return float(np.hypot(dx, dy))

        neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        opens = []
        heapq.heappush(opens, (h(start, goal), start))
        came = {}
        g = {start: 0.0}
        closed = set()
        it = 0
        while len(opens) > 0 and it < int(max_iter):
            it += 1
            cur = heapq.heappop(opens)[1]
            if cur in closed:
                continue
            if cur == goal:
                path = [cur]
                while cur in came:
                    cur = came[cur]
                    path.append(cur)
                return path[::-1]
            closed.add(cur)
            gc = g[cur]
            for dx, dy in neighbors:
                nx, ny = cur[0] + dx, cur[1] + dy
                if nx < 0 or nx >= self.grid_size or ny < 0 or ny >= self.grid_size:
                    continue
                if self.grid_map[nx, ny] != 0:
                    continue
                nb = (nx, ny)
                step = 1.41421356237 if (dx != 0 and dy != 0) else 1.0
                gn = gc + step
                if gn < g.get(nb, np.inf):
                    came[nb] = cur
                    g[nb] = gn
                    heapq.heappush(opens, (gn + h(nb, goal), nb))
        return None

    def _bridge_points(self, a, b):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        if self._segment_collision_free(a, b):
            return np.asarray([a, b], dtype=np.float32)
        sa = self._pos_to_idx(a)
        sb = self._pos_to_idx(b)
        p_idx = self._astar_free_idx(sa, sb, max_iter=16000)
        if p_idx is None or len(p_idx) <= 1:
            return None
        return np.asarray([self._idx_to_pos(p) for p in p_idx], dtype=np.float32)

    def _repair_dense_path(self, points):
        pts = self._remove_duplicates(np.asarray(points, dtype=np.float32))
        if len(pts) <= 1:
            return pts
        # Push occupied points to nearest free first.
        for i in range(len(pts)):
            if not self._is_world_free(pts[i]):
                pts[i] = self._nearest_free_world(pts[i])

        needs_bridge = False
        for i in range(len(pts) - 1):
            if not self._segment_collision_free(pts[i], pts[i + 1]):
                needs_bridge = True
                break
        if not needs_bridge:
            return pts

        out = [pts[0].copy()]
        for i in range(1, len(pts)):
            a = out[-1]
            b = pts[i]
            if self._segment_collision_free(a, b):
                out.append(b.copy())
                continue
            bridge = self._bridge_points(a, b)
            if bridge is not None and len(bridge) > 1:
                out.extend([p.copy() for p in bridge[1:]])
            else:
                mid = self._nearest_free_world(0.5 * (a + b))
                out.append(mid.copy())
                out.append(b.copy())
        return self._remove_duplicates(np.asarray(out, dtype=np.float32))

    def _attach_endpoints_and_repair(self, dense, start_pos, goal_pos):
        pts = self._remove_duplicates(np.asarray(dense, dtype=np.float32))
        if len(pts) == 0:
            return np.asarray([start_pos, goal_pos], dtype=np.float32)

        start_pos = np.asarray(start_pos, dtype=np.float32)
        goal_pos = np.asarray(goal_pos, dtype=np.float32)

        seg_s = self._bridge_points(start_pos, pts[0])
        if seg_s is None:
            seg_s = np.asarray([start_pos, pts[0]], dtype=np.float32)
        seg_g = self._bridge_points(pts[-1], goal_pos)
        if seg_g is None:
            seg_g = np.asarray([pts[-1], goal_pos], dtype=np.float32)

        merged = np.vstack((seg_s[:-1], pts, seg_g[1:]))
        merged = self._repair_dense_path(merged)
        if len(merged) < 2:
            merged = np.asarray([start_pos, goal_pos], dtype=np.float32)
        merged[0] = start_pos
        merged[-1] = goal_pos
        return merged

    def _corridor_via_points(self, path_idx, start_pos, goal_pos):
        path_world = np.asarray([self._idx_to_pos(p) for p in path_idx], dtype=np.float32)
        if len(path_world) < 3:
            return (
                np.asarray([start_pos, goal_pos], dtype=np.float32),
                np.asarray([start_pos, goal_pos], dtype=np.float32),
                np.asarray([0.2, 0.2], dtype=np.float32),
            )

        corridor_centers, corridor_radii = self._build_corridors(path_world, path_idx)
        via = [np.asarray(start_pos, dtype=np.float32)]
        for c, rr in zip(corridor_centers, corridor_radii):
            # Keep original corridor sampling logic, but reduce lateral
            # perturbation magnitude (~25%) to avoid over-curved trajectories.
            sigma = max(0.02, 0.27 * float(rr))
            offset = np.random.randn(2).astype(np.float32) * sigma
            max_off = 0.60 * float(rr)
            if float(np.linalg.norm(offset)) > max_off:
                offset = offset / (float(np.linalg.norm(offset)) + 1e-9) * max_off
            cand = c + offset
            if self._is_world_free(cand):
                via.append(cand.astype(np.float32))
            else:
                via.append(c.astype(np.float32))
        via.append(np.asarray(goal_pos, dtype=np.float32))
        if len(corridor_centers) == 0:
            corridor_centers = [np.asarray(start_pos, dtype=np.float32), np.asarray(goal_pos, dtype=np.float32)]
            corridor_radii = [0.2, 0.2]
        return (
            np.asarray(via, dtype=np.float32),
            np.asarray(corridor_centers, dtype=np.float32),
            np.asarray(corridor_radii, dtype=np.float32),
        )

    def _build_corridors(self, path_world, path_idx):
        centers = []
        radii = []
        n = len(path_world)
        i = 0
        while i < n:
            p = path_world[i]
            idx = path_idx[i]
            clearance = float(self.dist_map[int(idx[0]), int(idx[1])] - self.robot_radius)
            rr = float(max(0.08, min(0.8, clearance)))
            centers.append(p.astype(np.float32))
            radii.append(rr)

            j = i + 1
            while j < n:
                if float(np.linalg.norm(path_world[j] - p)) > rr:
                    break
                j += 1
            if j >= n:
                break
            i = j
        return centers, radii

    def _clearance_at_world(self, pos):
        idx = self._pos_to_idx(pos)
        return float(self.dist_map[idx[0], idx[1]])

    def _clearance_grad_world(self, pos):
        idx = self._pos_to_idx(pos)
        x, y = int(idx[0]), int(idx[1])
        x0, x1 = max(0, x - 1), min(self.grid_size - 1, x + 1)
        y0, y1 = max(0, y - 1), min(self.grid_size - 1, y + 1)
        gx = float(self.dist_map[x1, y] - self.dist_map[x0, y]) / max(1e-6, float(x1 - x0) * self.res)
        gy = float(self.dist_map[x, y1] - self.dist_map[x, y0]) / max(1e-6, float(y1 - y0) * self.res)
        g = np.asarray([gx, gy], dtype=np.float32)
        ng = float(np.linalg.norm(g))
        if ng < 1e-6:
            return np.zeros((2,), dtype=np.float32)
        return (g / ng).astype(np.float32)

    def _path_collision_free(self, points):
        pts = self._remove_duplicates(np.asarray(points, dtype=np.float32))
        if len(pts) <= 1:
            return True
        for i in range(len(pts)):
            if not self._is_world_free(pts[i]):
                return False
        for i in range(len(pts) - 1):
            if not self._segment_collision_free(pts[i], pts[i + 1]):
                return False
        return True

    def _sparse_anchor_points(self, anchor_points, max_keep=10):
        anchors = self._remove_duplicates(np.asarray(anchor_points, dtype=np.float32))
        if len(anchors) <= 2:
            return anchors
        keep = [0]
        mids = int(max(0, min(int(max_keep) - 2, len(anchors) - 2)))
        if mids > 0:
            idx = np.linspace(1, len(anchors) - 2, mids, dtype=np.int32)
            keep.extend(idx.tolist())
        keep.append(len(anchors) - 1)
        keep = np.unique(np.asarray(keep, dtype=np.int32))
        return anchors[keep]

    def _optimize_path_teb_like(self, path_points, anchor_points):
        """Lightweight constrained optimization (TEB-style elastic band)."""
        pts = self._remove_duplicates(np.asarray(path_points, dtype=np.float32))
        if len(pts) < 3:
            return pts
        anchors = self._sparse_anchor_points(anchor_points, max_keep=10)
        if len(anchors) < 2:
            anchors = np.asarray([pts[0], pts[-1]], dtype=np.float32)

        traj = self._resample_equidistant(pts, step=max(float(self.res), 1e-3))
        traj = self._remove_duplicates(np.asarray(traj, dtype=np.float32))
        if len(traj) < 3:
            return pts

        # Monotone anchor assignment to keep path complexity and corridor intent.
        anchor_idx = []
        start_i = 0
        for a in anchors:
            d = np.linalg.norm(traj[start_i:] - a[None, :], axis=1)
            if len(d) <= 0:
                anchor_idx.append(start_i)
                continue
            j = int(np.argmin(d))
            k = int(np.clip(start_i + j, 0, len(traj) - 1))
            anchor_idx.append(k)
            start_i = k
        if len(anchor_idx) > 0:
            anchor_idx[0] = 0
            anchor_idx[-1] = len(traj) - 1
        anchor_map = {int(i): anchors[min(k, len(anchors) - 1)] for k, i in enumerate(anchor_idx)}

        target_clear = float(self.robot_radius + 0.10)
        max_move = float(max(0.22 * self.res, 0.008))
        for _ in range(90):
            nxt = traj.copy()
            for i in range(1, len(traj) - 1):
                if i in anchor_map:
                    # Softly hold corridor anchors.
                    nxt[i] = (0.80 * traj[i] + 0.20 * np.asarray(anchor_map[i], dtype=np.float32)).astype(np.float32)
                    continue
                smooth = (traj[i - 1] + traj[i + 1] - 2.0 * traj[i]).astype(np.float32)
                # Curvature-damping term for smoother heading transitions.
                bend = (traj[i - 1] - 2.0 * traj[i] + traj[i + 1]).astype(np.float32)
                clear_i = self._clearance_at_world(traj[i])
                grad_i = self._clearance_grad_world(traj[i])
                obs_push = np.zeros((2,), dtype=np.float32)
                if clear_i < target_clear:
                    obs_push = ((target_clear - clear_i) * grad_i).astype(np.float32)
                nxt[i] = (traj[i] + 0.26 * smooth - 0.10 * bend + 0.16 * obs_push).astype(np.float32)

            nxt[0] = traj[0]
            nxt[-1] = traj[-1]

            delta = nxt - traj
            dn = np.linalg.norm(delta, axis=1)
            over = dn > max_move
            if np.any(over):
                scale = (max_move / (dn[over] + 1e-9)).astype(np.float32)
                delta[over] = delta[over] * scale[:, None]
            traj = (traj + delta).astype(np.float32)

            for i in range(1, len(traj) - 1):
                if not self._is_world_free(traj[i]):
                    traj[i] = self._nearest_free_world(traj[i])

        # Avoid unnecessary graph-bridge repair (can create local kinks).
        if not self._path_collision_free(traj):
            traj = self._repair_dense_path(traj)
        return self._remove_duplicates(np.asarray(traj, dtype=np.float32))

    def _laplacian_fair_path(self, points, anchor_points=None, iters=40, alpha=0.24, do_repair=True):
        p = self._remove_duplicates(np.asarray(points, dtype=np.float32))
        if len(p) < 4:
            return p
        if anchor_points is None:
            anchors = np.zeros((0, 2), dtype=np.float32)
        else:
            anchors = self._sparse_anchor_points(anchor_points, max_keep=8)

        anchor_ids = {0, len(p) - 1}
        if len(anchors) >= 2:
            start_i = 0
            for a in anchors:
                d = np.linalg.norm(p[start_i:] - a[None, :], axis=1)
                if len(d) <= 0:
                    continue
                j = int(np.argmin(d))
                k = int(np.clip(start_i + j, 0, len(p) - 1))
                anchor_ids.add(k)
                start_i = k
        max_move = float(max(0.20 * self.res, 0.006))

        for _ in range(int(max(1, iters))):
            pn = p.copy()
            for i in range(1, len(p) - 1):
                if i in anchor_ids:
                    continue
                tgt = 0.5 * (p[i - 1] + p[i + 1])
                step = alpha * (tgt - p[i])
                sn = float(np.linalg.norm(step))
                if sn > max_move:
                    step = step * (max_move / (sn + 1e-9))
                cand = (p[i] + step).astype(np.float32)
                if not self._is_world_free(cand):
                    cand = self._nearest_free_world(cand)
                pn[i] = cand
            p = pn
        if do_repair and (not self._path_collision_free(p)):
            p = self._repair_dense_path(p)
        return self._remove_duplicates(np.asarray(p, dtype=np.float32))

    def _smooth_path(self, via_points):
        via_points = np.asarray(via_points, dtype=np.float32)
        if len(via_points) < 4:
            return via_points

        dense0 = self._resample_equidistant(via_points, step=max(float(self.res), 1e-3))
        if len(dense0) < 4:
            dense0 = via_points
        opt = self._optimize_path_teb_like(dense0, via_points)
        if len(opt) < 2:
            return via_points
        fair = self._laplacian_fair_path(opt, anchor_points=via_points, iters=52, alpha=0.30, do_repair=False)
        if len(fair) < 2:
            fair = opt
        # Extra light fairing pass to improve global smoothness while preserving anchors.
        fair = self._laplacian_fair_path(fair, anchor_points=via_points, iters=16, alpha=0.16, do_repair=False)
        fair = self._resample_equidistant(fair, step=max(float(self.res), 1e-3))
        if not self._path_collision_free(fair):
            fair = self._repair_dense_path(fair)
            fair = self._laplacian_fair_path(
                fair,
                anchor_points=via_points,
                iters=26,
                alpha=0.22,
                do_repair=False,
            )
        return self._remove_duplicates(np.asarray(fair, dtype=np.float32))

    def _resample_equidistant(self, points, step=0.2):
        pts = np.asarray(points, dtype=np.float32)
        if len(pts) <= 1:
            return pts
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        total = float(cum[-1])
        if total < 1e-6:
            return pts[:1]
        n = max(2, int(np.ceil(total / max(step, 1e-3))) + 1)
        targets = np.linspace(0.0, total, n, dtype=np.float32)
        out = []
        j = 0
        for s in targets:
            while j < len(cum) - 2 and cum[j + 1] < s:
                j += 1
            c0, c1 = float(cum[j]), float(cum[j + 1])
            if c1 <= c0 + 1e-9:
                out.append(pts[j].copy())
                continue
            t = float((s - c0) / (c1 - c0))
            p = (1.0 - t) * pts[j] + t * pts[j + 1]
            out.append(p.astype(np.float32))
        return self._remove_duplicates(np.asarray(out, dtype=np.float32))

    def _astar_skeleton(self, start, goal):
        def heuristic(a, b):
            return np.linalg.norm(np.array(a) - np.array(b))

        neighbors = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]

        close_set = set()
        came_from = {}
        gscore = {start: 0}
        fscore = {start: heuristic(start, goal)}
        oheap = []
        heapq.heappush(oheap, (fscore[start], start))

        while oheap:
            current = heapq.heappop(oheap)[1]
            if heuristic(current, goal) < 3.0:  # 接近目标即可
                data = [current]
                while current in came_from:
                    current = came_from[current]
                    data.append(current)
                return data[::-1]

            close_set.add(current)
            for i, j in neighbors:
                neighbor = current[0] + i, current[1] + j
                if 0 <= neighbor[0] < self.grid_size and 0 <= neighbor[1] < self.grid_size:
                    if self.grid_map[neighbor[0]][neighbor[1]] == 1:
                        continue
                    # 惩罚偏离骨架的行为，允许短距离离开骨架
                    cost = 1.0 if self.skeleton[neighbor[0], neighbor[1]] else 5.0
                    tentative_g_score = gscore[current] + cost

                    if neighbor in close_set and tentative_g_score >= gscore.get(neighbor, 0):
                        continue

                    if tentative_g_score < gscore.get(neighbor, np.inf):
                        came_from[neighbor] = current
                        gscore[neighbor] = tentative_g_score
                        fscore[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                        heapq.heappush(oheap, (fscore[neighbor], neighbor))
        return None
