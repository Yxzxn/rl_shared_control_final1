import numpy as np
import scipy.ndimage as ndimage
from skimage.morphology import skeletonize
import heapq


class VoronoiTrajectoryGenerator:
    """Algorithm 2: Voronoi-based Human Trajectory Generation"""

    def __init__(
        self,
        grid_map,
        resolution=0.1,
        robot_radius=0.2,
        via_attraction_level=5,
        paper_exact_mode=True,
        teb_backend="teb_like",
        route_switch_fallback_enabled=False,
        paper_path_len_ratio_cap=None,
        paper_force_via_level=None,
        paper_sigma_scale=None,
        paper_fair_iters=None,
        paper_fair_alpha=None,
    ):
        self.grid_map = grid_map
        self.res = resolution
        self.robot_radius = robot_radius
        self.grid_size = grid_map.shape[0]
        self.paper_exact_mode = bool(paper_exact_mode)
        self.teb_backend = str(teb_backend).strip().lower()
        if self.teb_backend == "":
            self.teb_backend = "teb_like"
        # Accept noetic naming aliases and run the local optimizer with
        # noetic-aligned default weights/iterations in paper_exact_mode.
        if self.teb_backend in ("teb_noetic", "teb_noetic_defaults", "teb_local_planner_noetic"):
            self.teb_backend = "teb_like"
        # In paper-exact mode we default to a fixed via-attraction profile.
        # Optional overrides are provided for controlled map-bank studies.
        if self.paper_exact_mode:
            if paper_force_via_level is None:
                self.via_attraction_level = 5
            else:
                self.via_attraction_level = int(np.clip(int(paper_force_via_level), 1, 5))
        else:
            self.via_attraction_level = int(np.clip(int(via_attraction_level), 1, 5))
        self.via_strength_multiplier = float(self._via_strength_multiplier_for_level(self.via_attraction_level))
        self.via_anchor_keep = int(self._via_anchor_keep_for_level(self.via_attraction_level))
        # In strict paper mode, keep simple-path sampling purely probabilistic
        # (uniform neighbor selection + backtracking) without shortest-path
        # capping or deterministic fallback bias.
        if self.paper_exact_mode:
            self.paper_path_len_ratio_cap = None
        else:
            self.paper_path_len_ratio_cap = None
        # Optional paper-mode tuning knobs for controlled difficulty studies.
        self.paper_sigma_scale = (
            float(max(1e-3, paper_sigma_scale)) if paper_sigma_scale is not None else 0.5
        )
        self.paper_fair_iters = (
            int(max(1, paper_fair_iters)) if paper_fair_iters is not None else 12
        )
        self.paper_fair_alpha = (
            float(max(1e-4, paper_fair_alpha)) if paper_fair_alpha is not None else 0.06
        )
        # Keep hand-crafted route switching as explicit fallback only.
        self.route_switch_fallback_enabled = bool(route_switch_fallback_enabled)
        # Drop narrow Voronoi branches that are unsafe for robot passage.
        # Paper-exact mode keeps topology details while still enforcing
        # footprint-aware safety margins.
        clr_margin = 0.01 if self.paper_exact_mode else 0.05
        self.min_edge_clearance = float(self.robot_radius + clr_margin)
        self._nearest_seed_label = np.zeros_like(self.grid_map, dtype=np.int16)
        self._boundary_seed_labels = np.zeros((4,), dtype=np.int32)
        self.graph_nodes_idx = np.zeros((0, 2), dtype=np.int32)
        self.graph_edges = []
        self.graph_adj = {}
        self._edge_lookup = {}
        self.last_debug = {}
        self._build_voronoi()
        self._build_voronoi_graph()

    @staticmethod
    def _via_strength_multiplier_for_level(level):
        # In strict paper-like mode we avoid extra hand-crafted per-level scaling.
        _ = int(np.clip(int(level), 1, 5))
        return 1.0

    @staticmethod
    def _via_anchor_keep_for_level(level):
        _ = int(np.clip(int(level), 1, 5))
        return 12

    def _build_voronoi(self):
        occ = (self.grid_map > 0).astype(np.uint8)

        # Seed labels: obstacle components.
        seed_labels = np.zeros_like(occ, dtype=np.int32)
        comp, n_comp = ndimage.label(occ, structure=np.ones((3, 3), dtype=np.uint8))
        if int(n_comp) > 0:
            seed_labels[comp > 0] = comp[comp > 0]
        if self.paper_exact_mode:
            self._boundary_seed_labels = np.zeros((0,), dtype=np.int32)
        else:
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
                if skel[n[0], n[1]] > 0 and self.dist_map[n[0], n[1]] >= self.min_edge_clearance:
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
                if clear < self.min_edge_clearance:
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

        # Legacy mode keeps largest component for stability.
        if (not self.paper_exact_mode) and len(edges) > 0:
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

    def _graph_edge_pixels_world(self):
        if self.graph_edges is None or len(self.graph_edges) <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        chunks = []
        for e in self.graph_edges:
            pix = np.asarray(e.get("pixels_idx", np.zeros((0, 2))), dtype=np.int32)
            if len(pix) <= 0:
                continue
            w = np.asarray([self._idx_to_pos(p) for p in pix], dtype=np.float32)
            if len(chunks) > 0:
                chunks.append(np.asarray([[np.nan, np.nan]], dtype=np.float32))
            chunks.append(w)
        if len(chunks) <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        return np.vstack(chunks).astype(np.float32)

    def _stable_unique_nodes(self, nodes_idx):
        arr = np.asarray(nodes_idx, dtype=np.int32)
        if len(arr) <= 1:
            return arr
        seen = set()
        out = []
        for p in arr.tolist():
            t = (int(p[0]), int(p[1]))
            if t in seen:
                continue
            seen.add(t)
            out.append([t[0], t[1]])
        if len(out) <= 0:
            return np.zeros((0, 2), dtype=np.int32)
        return np.asarray(out, dtype=np.int32)

    def _thin_nodes_by_distance(self, nodes_idx, min_dist_cells=2):
        arr = np.asarray(nodes_idx, dtype=np.int32)
        if len(arr) <= 1:
            return arr
        min_d2 = float(max(1, int(min_dist_cells)) ** 2)
        out = [arr[0]]
        for p in arr[1:]:
            d2 = np.sum((np.asarray(out, dtype=np.float32) - p.astype(np.float32)[None, :]) ** 2, axis=1)
            if float(np.min(d2)) >= min_d2:
                out.append(p)
        if len(out) <= 0:
            return np.zeros((0, 2), dtype=np.int32)
        return np.asarray(out, dtype=np.int32)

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
            "teb_dt": np.zeros((0,), dtype=np.float32),
            "via_attraction_level": np.asarray([self.via_attraction_level], dtype=np.int32),
            "via_strength_multiplier": np.asarray([self.via_strength_multiplier], dtype=np.float32),
            "paper_exact_mode": np.asarray([int(self.paper_exact_mode)], dtype=np.int32),
            "teb_backend_teb_like": np.asarray([int(self.teb_backend == "teb_like")], dtype=np.int32),
            "voronoi_graph_nodes_idx": np.asarray(self.graph_nodes_idx, dtype=np.int32),
            "voronoi_graph_edge_endpoints_idx": np.asarray(
                [[int(e["u"]), int(e["v"])] for e in self.graph_edges], dtype=np.int32
            )
            if len(self.graph_edges) > 0
            else np.zeros((0, 2), dtype=np.int32),
            "voronoi_graph_edge_pixels_world": self._graph_edge_pixels_world(),
        }

        start_gid = self._nearest_graph_node_id(start_idx)
        goal_gid = self._nearest_graph_node_id(goal_idx)
        # Display-only marker at top-right Voronoi region; do not use for planning.
        goal_corner_idx = self._corner_voronoi_idx((self.grid_size - 1, self.grid_size - 1))
        if start_gid is None or goal_gid is None or len(self.graph_edges) <= 0:
            if self.paper_exact_mode:
                return None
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
        goal_marker_arr = np.asarray(goal_corner_idx if goal_corner_idx is not None else goal_node_arr, dtype=np.int32)
        goal_marker_world = self._idx_to_pos(goal_marker_arr).astype(np.float32)
        self.last_debug["start_node_idx"] = start_node_arr
        self.last_debug["goal_node_idx"] = goal_node_arr
        self.last_debug["start_node_world"] = start_on_voro
        self.last_debug["goal_node_world"] = goal_on_voro
        self.last_debug["goal_marker_idx"] = goal_marker_arr
        self.last_debug["goal_marker_world"] = goal_marker_world

        # 1) Graph-level paper-faithful loop construction:
        # sample one simple path goal->start and another start->goal on the
        # Voronoi graph, then concatenate into a loop.
        goal_to_start_nodes = self._sample_one_simple_path_graph(goal_gid, start_gid, max_tries=20)
        if goal_to_start_nodes is None:
            if self.paper_exact_mode:
                return None
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
            self.last_debug["dense_path_world"] = dense
            self.last_debug["smooth_path_world"] = dense.copy()
            return dense
        # Paper constraint: sample simple paths on Voronoi graph.
        # Different homotopy classes may share common edges, so we do not
        # force edge-disjointness across the two sampled simple paths.
        # Paper Alg.2 samples two simple paths independently. Do not force
        # edge/path dissimilarity: forward/reverse can be the same path.
        if self.paper_exact_mode:
            start_to_goal_nodes = self._sample_one_simple_path_graph(start_gid, goal_gid, max_tries=20)
        else:
            start_to_goal_nodes = None
            same_reverse_backup = None
            for _ in range(10):
                cand = self._sample_one_simple_path_graph(start_gid, goal_gid, max_tries=8)
                if cand is None:
                    continue
                if self._is_reverse_same_node_path(cand, goal_to_start_nodes):
                    if same_reverse_backup is None:
                        same_reverse_backup = cand
                    continue
                start_to_goal_nodes = cand
                break
            if start_to_goal_nodes is None:
                start_to_goal_nodes = same_reverse_backup
        if start_to_goal_nodes is None:
            if self.paper_exact_mode:
                return None
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
            self.last_debug["dense_path_world"] = dense
            self.last_debug["smooth_path_world"] = dense.copy()
            return dense

        goal_to_start = self._expand_graph_node_path(goal_to_start_nodes)
        start_to_goal = self._expand_graph_node_path(start_to_goal_nodes)
        if len(goal_to_start) < 3 or len(start_to_goal) < 3:
            if self.paper_exact_mode:
                return None
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
            self.last_debug["dense_path_world"] = dense
            self.last_debug["smooth_path_world"] = dense.copy()
            return dense
        self.last_debug["goal_to_start_path_idx"] = np.asarray(goal_to_start, dtype=np.int32)
        self.last_debug["start_to_goal_path_idx"] = np.asarray(start_to_goal, dtype=np.int32)
        self.last_debug["goal_to_start_simple"] = np.asarray(
            [int(self._is_simple_node_path_graph(goal_to_start_nodes))], dtype=np.int32
        )
        self.last_debug["start_to_goal_simple"] = np.asarray(
            [int(self._is_simple_node_path_graph(start_to_goal_nodes))], dtype=np.int32
        )
        self.last_debug["simple_path_sampling_enforced"] = np.asarray([1], dtype=np.int32)

        sampled_nodes = []
        for node_path in (goal_to_start_nodes, start_to_goal_nodes):
            for gid in node_path:
                if gid < 0 or gid >= len(self.graph_nodes_idx):
                    continue
                sampled_nodes.append(self.graph_nodes_idx[int(gid)])
        if len(sampled_nodes) > 0:
            sampled_nodes = np.asarray(sampled_nodes, dtype=np.int32)
            sampled_nodes = self._stable_unique_nodes(sampled_nodes)
            # Keep full sampled-node set for real topology diagnostics.
            # Distance-thinning is visualization-only and must not affect
            # corridor/via constraints.
            self.last_debug["sampled_nodes_idx"] = sampled_nodes
            self.last_debug["sampled_nodes_plot_idx"] = self._thin_nodes_by_distance(
                sampled_nodes, min_dist_cells=2
            )

        loop_path = self._build_closed_loop(goal_to_start, start_to_goal)
        self.last_debug["loop_path_idx"] = np.asarray(loop_path, dtype=np.int32)

        # Paper-exact mode: use sampled start->goal branch as optimization
        # constraint path from the sampled loop, matching Alg.2 semantics.
        if self.paper_exact_mode:
            constraint_idx = list(loop_path) if len(loop_path) >= 3 else list(start_to_goal)
            if len(constraint_idx) < 3:
                constraint_idx = self._select_loop_subpath_start_goal(
                    loop_path,
                    start_node_arr,
                    goal_node_arr,
                )
        else:
            # Keep closed-loop semantics for corridor/via construction, but clip to
            # the first goal-reaching segment to avoid feeding post-goal return
            # branch into the same start->goal trajectory optimization.
            constraint_idx = list(loop_path) if len(loop_path) >= 3 else list(start_to_goal)
            constraint_idx = self._clip_loop_to_goal_segment(
                constraint_idx,
                start_node_arr,
                goal_node_arr,
            )
            constraint_idx = self._clip_path_to_goal_proximity(constraint_idx, goal_pos)
        if len(constraint_idx) < 3:
            if self.paper_exact_mode:
                return None
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
            self.last_debug["dense_path_world"] = dense
            self.last_debug["smooth_path_world"] = dense.copy()
            return dense

        self.last_debug["selected_path_idx"] = np.asarray(constraint_idx, dtype=np.int32)
        # Paper-style: initial trajectory is generated along sampled Voronoi edges.
        init_world = np.asarray([self._idx_to_pos(p) for p in constraint_idx], dtype=np.float32)
        init_world = self._resample_equidistant(init_world, step=max(1.5 * float(self.res), 1e-3))
        if len(init_world) < 3:
            if self.paper_exact_mode:
                return None
            line_len = float(np.linalg.norm(goal_on_voro - start_on_voro))
            n_seed = max(8, int(np.ceil(line_len / max(2.0 * float(self.res), 1e-3))) + 1)
            init_world = np.linspace(start_on_voro, goal_on_voro, n_seed, dtype=np.float32)
        self.last_debug["init_path_world"] = init_world

        # 2) Corridor sampling on selected skeleton path.
        via_points, cor_centers, cor_radii = self._corridor_via_points(
            constraint_idx, start_on_voro, goal_pos
        )
        self.last_debug["corridor_centers_world"] = np.asarray(cor_centers, dtype=np.float32)
        self.last_debug["corridor_radii_m"] = np.asarray(cor_radii, dtype=np.float32)
        via_points = self._remove_duplicates(np.asarray(via_points, dtype=np.float32))
        self.last_debug["via_points_world"] = via_points
        if len(via_points) < 3:
            if self.paper_exact_mode:
                return None
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
            self.last_debug["dense_path_world"] = dense
            self.last_debug["smooth_path_world"] = dense.copy()
            return dense

        # 3) Smooth + dense equidistant resampling.
        seed_points = np.asarray(init_world, dtype=np.float32)
        if (not self.paper_exact_mode):
            # Decouple final optimization seed from raw edge polyline to avoid
            # over-fitting to initial zig-zag geometry.
            if len(cor_centers) > 0:
                seed_points = np.vstack(
                    (
                        np.asarray(start_on_voro, dtype=np.float32)[None, :],
                        np.asarray(cor_centers, dtype=np.float32),
                        np.asarray(goal_pos, dtype=np.float32)[None, :],
                    )
                )
                seed_points = self._remove_duplicates(np.asarray(seed_points, dtype=np.float32))
                seed_points = self._resample_equidistant(
                    seed_points, step=max(1.2 * float(self.res), 1e-3)
                )
            else:
                seed_points = np.asarray(init_world, dtype=np.float32)
            if len(seed_points) < 3:
                seed_points = np.asarray(init_world, dtype=np.float32)
        smooth, teb_dt = self._smooth_path(
            via_points,
            seed_points=seed_points,
            corridor_centers=np.asarray(cor_centers, dtype=np.float32),
            corridor_radii=np.asarray(cor_radii, dtype=np.float32),
            start_pos=np.asarray(start_pos, dtype=np.float32),
            goal_pos=np.asarray(goal_pos, dtype=np.float32),
        )

        if (not self.paper_exact_mode):
            # Fallback-1: original sampled-edge seed.
            if len(smooth) < 3:
                smooth, teb_dt = self._smooth_path(
                    via_points,
                    seed_points=init_world,
                    corridor_centers=np.asarray(cor_centers, dtype=np.float32),
                    corridor_radii=np.asarray(cor_radii, dtype=np.float32),
                    start_pos=np.asarray(start_pos, dtype=np.float32),
                    goal_pos=np.asarray(goal_pos, dtype=np.float32),
                )
            # Fallback-2: direct graph path.
            if len(smooth) < 3:
                fb_idx = list(start_to_goal) if len(start_to_goal) >= 3 else list(goal_to_start[::-1])
                if len(fb_idx) >= 3:
                    fb_seed = np.asarray([self._idx_to_pos(p) for p in fb_idx], dtype=np.float32)
                    smooth, teb_dt = self._smooth_path(
                        via_points,
                        seed_points=fb_seed,
                        corridor_centers=np.asarray(cor_centers, dtype=np.float32),
                        corridor_radii=np.asarray(cor_radii, dtype=np.float32),
                        start_pos=np.asarray(start_pos, dtype=np.float32),
                        goal_pos=np.asarray(goal_pos, dtype=np.float32),
                    )
        self.last_debug["smooth_path_world"] = smooth
        self.last_debug["teb_dt"] = np.asarray(teb_dt, dtype=np.float32)
        if self.paper_exact_mode and len(smooth) < 3:
            return None
        dense = self._resample_equidistant(smooth, step=max(float(self.res), 1e-3))
        if len(dense) < 2:
            if self.paper_exact_mode:
                return None
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)

        if self.paper_exact_mode:
            # Paper chain: TEB output is final trajectory (resampled at map resolution).
            dense = self._remove_duplicates(np.asarray(dense, dtype=np.float32))
            if len(dense) >= 2 and (not self._path_collision_free(dense)):
                return None
        else:
            # Keep default flow minimal: TEB output -> endpoint/collision repair
            # -> dense resample. Avoid stacking many shape-altering filters.
            dense = self._attach_endpoints_and_repair(dense, start_pos, goal_pos)
            dense = self._resample_equidistant(dense, step=max(float(self.res), 1e-3))
            dense = self._remove_duplicates(np.asarray(dense, dtype=np.float32))
            if not self._path_collision_free(dense):
                dense = self._repair_dense_path(dense)
                dense = self._remove_duplicates(np.asarray(dense, dtype=np.float32))
        if len(dense) < 2:
            if self.paper_exact_mode:
                return None
            dense = np.asarray([start_pos, goal_pos], dtype=np.float32)
        dense[0] = start_pos
        dense[-1] = goal_pos
        seg_dense = np.linalg.norm(np.diff(dense, axis=0), axis=1).astype(np.float32) if len(dense) > 1 else np.zeros((0,), dtype=np.float32)
        v_ref = 0.40 if self.paper_exact_mode else 0.55
        self.last_debug["teb_dt"] = np.clip(seg_dense / max(v_ref, 1e-3), 0.05, 0.60).astype(np.float32)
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
                and self.dist_map[n[0], n[1]] >= self.min_edge_clearance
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

    def _reachable_graph_node_ids(self, start_gid):
        if start_gid is None or len(self.graph_nodes_idx) <= 0:
            return np.zeros((0,), dtype=np.int32)
        q = [int(start_gid)]
        seen = {int(start_gid)}
        while len(q) > 0:
            cur = int(q.pop())
            for nb, _eid in self.graph_adj.get(cur, []):
                nb = int(nb)
                if nb in seen:
                    continue
                seen.add(nb)
                q.append(nb)
        return np.asarray(sorted(list(seen)), dtype=np.int32)

    def _corner_graph_node_id(self, corner_idx, restrict_ids=None):
        if self.graph_nodes_idx is None or len(self.graph_nodes_idx) <= 0:
            return None
        if restrict_ids is not None and len(np.asarray(restrict_ids)) > 0:
            ids = np.asarray(restrict_ids, dtype=np.int32)
            ids = ids[(ids >= 0) & (ids < len(self.graph_nodes_idx))]
        else:
            ids = np.arange(len(self.graph_nodes_idx), dtype=np.int32)
        if len(ids) <= 0:
            return None
        corner = np.asarray(corner_idx, dtype=np.float32).reshape(1, 2)
        pts = self.graph_nodes_idx[ids].astype(np.float32)
        d2 = np.sum((pts - corner) ** 2, axis=1)
        return int(ids[int(np.argmin(d2))])

    def _corner_voronoi_idx(self, corner_idx):
        c = np.asarray(corner_idx, dtype=np.float32).reshape(1, 2)
        if hasattr(self, "skel_coords") and self.skel_coords is not None and len(self.skel_coords) > 0:
            pts = self.skel_coords.astype(np.float32)
            d2 = np.sum((pts - c) ** 2, axis=1)
            p = self.skel_coords[int(np.argmin(d2))]
            return (int(p[0]), int(p[1]))
        gid = self._corner_graph_node_id(corner_idx, restrict_ids=None)
        if gid is None:
            return None
        p = self.graph_nodes_idx[int(gid)]
        return (int(p[0]), int(p[1]))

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

    def _is_simple_node_path_graph(self, node_path):
        if node_path is None:
            return False
        seq = [int(x) for x in node_path]
        if len(seq) < 2:
            return False
        if len(set(seq)) != len(seq):
            return False
        for i in range(len(seq) - 1):
            if (int(seq[i]), int(seq[i + 1])) not in self._edge_lookup:
                return False
        return True

    def _is_reverse_same_node_path(self, a, b):
        if a is None or b is None:
            return False
        aa = [int(x) for x in a]
        bb = [int(x) for x in b]
        if len(aa) != len(bb):
            return False
        return aa == bb[::-1]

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
        if self.paper_exact_mode:
            for _ in range(int(max(1, max_tries))):
                p = self._single_prob_dfs_graph(
                    int(start_node),
                    int(goal_node),
                    avoid_edges=avoid_edges,
                    max_steps=max(120, 5 * max(1, len(self.graph_nodes_idx))),
                )
                if p is None or len(p) < 2 or (not self._is_simple_node_path_graph(p)):
                    continue
                return p
            return None
        shortest = self._shortest_path_graph(int(start_node), int(goal_node), avoid_edges=avoid_edges)
        shortest_len = self._graph_node_path_length(shortest)
        cap = float("inf")
        if self.paper_exact_mode and shortest_len > 1e-6 and self.paper_path_len_ratio_cap is not None:
            cap = float(self.paper_path_len_ratio_cap) * float(shortest_len)

        best = None
        best_len = float("inf")
        for _ in range(int(max(1, max_tries))):
            p = self._single_prob_dfs_graph(
                int(start_node),
                int(goal_node),
                avoid_edges=avoid_edges,
                max_steps=max(120, 5 * max(1, len(self.graph_nodes_idx))),
            )
            if p is None or len(p) < 2 or (not self._is_simple_node_path_graph(p)):
                continue
            plen = self._graph_node_path_length(p)
            if plen < best_len:
                best = p
                best_len = plen
            if plen <= cap + 1e-6:
                return p

        if best is not None:
            return best
        p = shortest
        if p is not None and len(p) >= 2 and self._is_simple_node_path_graph(p):
            return p
        return None

    def _graph_node_path_length(self, node_path):
        if node_path is None or len(node_path) < 2:
            return 0.0
        total = 0.0
        for i in range(len(node_path) - 1):
            u = int(node_path[i])
            v = int(node_path[i + 1])
            item = self._edge_lookup.get((u, v), None)
            if item is None:
                return float("inf")
            eid = int(item[0])
            total += float(self.graph_edges[eid]["length_m"])
        return float(total)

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
        # Paper-style closed loop: start->goal, then goal->start.
        # Keep loop topology (do not run cycle-compression here).
        loop = list(start_to_goal) + list(goal_to_start[1:])
        out = [loop[0]]
        for n in loop[1:]:
            if n != out[-1]:
                out.append(n)
        return out

    def _derive_detour_start_to_goal(self, goal_to_start, start_to_goal):
        if not self.route_switch_fallback_enabled:
            route_a = list(goal_to_start[::-1])
            route_b = list(start_to_goal)
            if len(route_a) >= 3 and len(route_b) >= 3:
                return route_a if len(route_a) >= len(route_b) else route_b
            if len(route_a) >= 3:
                return route_a
            return route_b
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
        if not self.route_switch_fallback_enabled:
            if len(path_a) < 3:
                return path_b
            if len(path_b) < 3:
                return path_a
            return path_a if len(path_a) >= len(path_b) else path_b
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
        max_rad = max(2, int(self.grid_size))
        for rad in range(1, max_rad + 1):
            x0, x1 = max(0, cx - rad), min(self.grid_size - 1, cx + rad)
            y0, y1 = max(0, cy - rad), min(self.grid_size - 1, cy + rad)
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    if (self.grid_map[x, y] == 0) and (float(self.dist_map[x, y]) >= min_clear):
                        return self._idx_to_pos((x, y)).astype(np.float32)
        # Global fallback: choose nearest free cell by Euclidean distance.
        free = np.argwhere((self.grid_map == 0) & (self.dist_map >= min_clear))
        if len(free) > 0:
            d2 = np.sum((free.astype(np.float32) - np.asarray([cx, cy], dtype=np.float32)[None, :]) ** 2, axis=1)
            best = free[int(np.argmin(d2))]
            return self._idx_to_pos((int(best[0]), int(best[1]))).astype(np.float32)
        free_occ = np.argwhere(self.grid_map == 0)
        if len(free_occ) > 0:
            d2 = np.sum((free_occ.astype(np.float32) - np.asarray([cx, cy], dtype=np.float32)[None, :]) ** 2, axis=1)
            best = free_occ[int(np.argmin(d2))]
            return self._idx_to_pos((int(best[0]), int(best[1]))).astype(np.float32)
        return self._idx_to_pos(idx).astype(np.float32)

    def _nearest_free_idx(self, idx):
        x, y = int(idx[0]), int(idx[1])
        x = int(np.clip(x, 0, self.grid_size - 1))
        y = int(np.clip(y, 0, self.grid_size - 1))
        min_clear = float(self.robot_radius + 0.02)
        if (self.grid_map[x, y] == 0) and (float(self.dist_map[x, y]) >= min_clear):
            return (x, y)
        max_rad = max(2, int(self.grid_size))
        for rad in range(1, max_rad + 1):
            x0, x1 = max(0, x - rad), min(self.grid_size - 1, x + rad)
            y0, y1 = max(0, y - rad), min(self.grid_size - 1, y + rad)
            for xi in range(x0, x1 + 1):
                for yi in range(y0, y1 + 1):
                    if (self.grid_map[xi, yi] == 0) and (float(self.dist_map[xi, yi]) >= min_clear):
                        return (xi, yi)
        free = np.argwhere((self.grid_map == 0) & (self.dist_map >= min_clear))
        if len(free) > 0:
            d2 = np.sum((free.astype(np.float32) - np.asarray([x, y], dtype=np.float32)[None, :]) ** 2, axis=1)
            best = free[int(np.argmin(d2))]
            return (int(best[0]), int(best[1]))
        free_occ = np.argwhere(self.grid_map == 0)
        if len(free_occ) > 0:
            d2 = np.sum((free_occ.astype(np.float32) - np.asarray([x, y], dtype=np.float32)[None, :]) ** 2, axis=1)
            best = free_occ[int(np.argmin(d2))]
            return (int(best[0]), int(best[1]))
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
        min_clear = float(self.robot_radius + 0.02)
        if float(self.dist_map[start[0], start[1]]) < min_clear or float(self.dist_map[goal[0], goal[1]]) < min_clear:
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
                if float(self.dist_map[nx, ny]) < min_clear:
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

    def _clip_loop_to_goal_segment(self, path_idx, start_idx, goal_idx):
        path = [tuple(int(v) for v in np.asarray(p, dtype=np.int32).tolist()) for p in path_idx]
        if len(path) < 3:
            return path
        start_t = tuple(int(v) for v in np.asarray(start_idx, dtype=np.int32).tolist())
        goal_t = tuple(int(v) for v in np.asarray(goal_idx, dtype=np.int32).tolist())

        if path[0] != start_t:
            # Rotate to start at start-node when possible.
            try:
                i0 = path.index(start_t)
                path = path[i0:] + path[:i0]
            except ValueError:
                pass

        j_goal = -1
        for j, p in enumerate(path):
            if p == goal_t:
                j_goal = j
                break
        if j_goal < 0:
            arr = np.asarray(path, dtype=np.int32)
            d2 = np.sum((arr.astype(np.float32) - np.asarray(goal_t, dtype=np.float32)[None, :]) ** 2, axis=1)
            j_goal = int(np.argmin(d2))

        clipped = path[: max(2, j_goal + 1)]
        if len(clipped) < 2:
            clipped = [path[0], goal_t]
        if clipped[-1] != goal_t:
            clipped.append(goal_t)
        clipped = self._compress_loops(clipped)
        if len(clipped) < 3:
            return path
        return clipped

    def _select_loop_subpath_start_goal(self, loop_path, start_idx, goal_idx):
        path = [tuple(int(v) for v in np.asarray(p, dtype=np.int32).tolist()) for p in loop_path]
        if len(path) < 3:
            return path
        # Remove adjacent duplicates only.
        compact = [path[0]]
        for p in path[1:]:
            if p != compact[-1]:
                compact.append(p)
        path = compact
        if len(path) < 3:
            return path

        start_t = tuple(int(v) for v in np.asarray(start_idx, dtype=np.int32).tolist())
        goal_t = tuple(int(v) for v in np.asarray(goal_idx, dtype=np.int32).tolist())

        cyc = list(path)
        if cyc[0] != cyc[-1]:
            cyc.append(cyc[0])
        n = len(cyc)
        if n < 4:
            return path

        start_pos = [i for i, p in enumerate(cyc[:-1]) if p == start_t]
        goal_pos = [i for i, p in enumerate(cyc[:-1]) if p == goal_t]
        if len(start_pos) <= 0 or len(goal_pos) <= 0:
            return path

        cand = []
        seen = set()
        for s in start_pos:
            for g in goal_pos:
                if s == g:
                    continue
                if g > s:
                    seg = cyc[s : g + 1]
                else:
                    seg = cyc[s:] + cyc[1 : g + 1]
                if len(seg) < 3:
                    continue
                if seg[0] != start_t or seg[-1] != goal_t:
                    continue
                seg = self._compress_loops(seg)
                if len(seg) < 3:
                    continue
                if seg[0] != start_t or seg[-1] != goal_t:
                    continue
                key = tuple(seg)
                if key in seen:
                    continue
                seen.add(key)
                arr = np.asarray(seg, dtype=np.float32)
                length = float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1))) if len(arr) > 1 else 0.0
                cand.append((length, seg))

        if len(cand) <= 0:
            return path
        cand = sorted(cand, key=lambda x: x[0])
        # Paper-exact: deterministically prefer shorter segment to match
        # "favoring shorter trajectories" and reduce extra randomness.
        if self.paper_exact_mode:
            return list(cand[0][1])
        topk = min(3, len(cand))
        if topk == 1:
            return list(cand[0][1])
        ranks = np.arange(topk, dtype=np.float32)
        w = np.exp(-0.8 * ranks)
        w = w / np.sum(w)
        pick = int(np.random.choice(np.arange(topk), p=w))
        return list(cand[pick][1])

    def _clip_path_to_goal_proximity(self, path_idx, goal_pos):
        path = [tuple(int(v) for v in np.asarray(p, dtype=np.int32).tolist()) for p in path_idx]
        if len(path) < 3:
            return path
        g = np.asarray(goal_pos, dtype=np.float32).reshape(1, 2)
        w = np.asarray([self._idx_to_pos(p) for p in path], dtype=np.float32)
        if len(w) < 3:
            return path
        d = np.linalg.norm(w - g, axis=1)
        near_r = max(0.45, 3.0 * float(self.res))
        near_idx = np.where(d <= near_r)[0]
        if len(near_idx) > 0:
            j = int(near_idx[0])
        else:
            j = int(np.argmin(d))
        if j < 2:
            return path
        clipped = path[: j + 1]
        clipped = self._compress_loops(clipped)
        if len(clipped) < 3:
            return path
        return clipped

    def _corridor_via_points(self, path_idx, start_pos, goal_pos):
        path_world = np.asarray([self._idx_to_pos(p) for p in path_idx], dtype=np.float32)
        if len(path_world) < 3:
            return (
                np.asarray([start_pos, goal_pos], dtype=np.float32),
                np.asarray([start_pos, goal_pos], dtype=np.float32),
                np.asarray([0.2, 0.2], dtype=np.float32),
            )

        corridor_centers, corridor_radii = self._build_corridors(path_world, path_idx)
        via = []
        if self.paper_exact_mode:
            # Paper: sample via-points from 2D Gaussian within each corridor.
            for c, rr in zip(corridor_centers, corridor_radii):
                cand = self._sample_gaussian_in_circle(np.asarray(c, dtype=np.float32), float(rr))
                if self._is_world_free(cand):
                    via.append(cand.astype(np.float32))
                else:
                    via.append(np.asarray(c, dtype=np.float32))
        else:
            via = [np.asarray(start_pos, dtype=np.float32)]
            for c, rr in zip(corridor_centers, corridor_radii):
                # Paper-consistent corridor sampling with bounded lateral offsets.
                sigma = max(0.012, 0.16 * float(rr))
                offset = np.random.randn(2).astype(np.float32) * sigma
                max_off = 0.30 * float(rr)
                if float(np.linalg.norm(offset)) > max_off:
                    offset = offset / (float(np.linalg.norm(offset)) + 1e-9) * max_off
                cand = c + offset
                if self._is_world_free(cand):
                    via.append(cand.astype(np.float32))
                else:
                    via.append(c.astype(np.float32))
            via.append(np.asarray(goal_pos, dtype=np.float32))
            # Keep key via-points with minimum spacing for smoother TEB constraints.
            if len(via) > 3:
                compact = [via[0]]
                min_spacing = max(0.30, 6.0 * float(self.res))
                for p in via[1:-1]:
                    if float(np.linalg.norm(np.asarray(p, dtype=np.float32) - np.asarray(compact[-1], dtype=np.float32))) >= min_spacing:
                        compact.append(np.asarray(p, dtype=np.float32))
                compact.append(via[-1])
                via = compact
            via = self._enforce_via_goal_consistency(via, goal_pos)
        if len(corridor_centers) == 0:
            corridor_centers = [np.asarray(start_pos, dtype=np.float32), np.asarray(goal_pos, dtype=np.float32)]
            corridor_radii = [0.2, 0.2]
        via_arr = self._remove_duplicates(np.asarray(via, dtype=np.float32))
        if len(via_arr) <= 0:
            via_arr = np.asarray([start_pos, goal_pos], dtype=np.float32)
        return (
            via_arr,
            np.asarray(corridor_centers, dtype=np.float32),
            np.asarray(corridor_radii, dtype=np.float32),
        )

    def _enforce_via_goal_consistency(self, via_points, goal_pos):
        via = self._remove_duplicates(np.asarray(via_points, dtype=np.float32))
        if len(via) < 3:
            return via
        g = np.asarray(goal_pos, dtype=np.float32)
        d = np.linalg.norm(via - g[None, :], axis=1)
        near_r = max(0.9, 14.0 * float(self.res))
        idx = np.where(d < near_r)[0]
        if len(idx) <= 0:
            return via
        s = int(idx[0])
        tol = max(0.02, 0.35 * float(self.res))

        out = [p.copy() for p in via[: s + 1]]
        prev_d = float(np.linalg.norm(out[-1] - g))
        for i in range(s + 1, len(via)):
            if i == len(via) - 1:
                break
            cur = np.asarray(via[i], dtype=np.float32)
            di = float(np.linalg.norm(cur - g))
            if di <= prev_d + tol:
                out.append(cur)
                prev_d = di
        out.append(g.copy())
        out = self._remove_duplicates(np.asarray(out, dtype=np.float32))
        if len(out) < 2:
            out = np.asarray([via[0], g], dtype=np.float32)
        out[0] = via[0]
        out[-1] = g
        return out

    def _sample_gaussian_in_circle(self, center, radius, max_trials=20):
        c = np.asarray(center, dtype=np.float32)
        rr = float(max(1e-4, radius))
        # Paper-mode keeps local uncertainty but avoids over-wiggly samples.
        sigma_scale = self.paper_sigma_scale if self.paper_exact_mode else 0.5
        sigma = max(1e-4, sigma_scale * rr)
        for _ in range(int(max(1, max_trials))):
            p = (c + np.random.randn(2).astype(np.float32) * sigma).astype(np.float32)
            if float(np.linalg.norm(p - c)) <= rr:
                return p
        # Rejection fallback: clamp the last sample into circle interior.
        v = (np.random.randn(2).astype(np.float32) * sigma).astype(np.float32)
        nv = float(np.linalg.norm(v))
        if nv < 1e-9:
            return c.copy()
        return (c + v * (0.95 * rr / nv)).astype(np.float32)

    def _build_corridors(self, path_world, path_idx):
        pts = np.asarray(path_world, dtype=np.float32)
        idxs = np.asarray(path_idx, dtype=np.int32)
        if len(pts) <= 0:
            return [], []
        if len(pts) == 1:
            idx = idxs[0] if len(idxs) > 0 else np.asarray(self._pos_to_idx(pts[0]), dtype=np.int32)
            clearance = float(self.dist_map[int(idx[0]), int(idx[1])] - self.robot_radius)
            rr = float(max(1e-4, clearance))
            return [pts[0].astype(np.float32)], [rr]

        if self.paper_exact_mode:
            # Paper: center_{k+1} is first path point outside corridor_k.
            centers = []
            radii = []
            i = 0
            n = int(len(pts))
            while i < n:
                c = pts[i].astype(np.float32)
                idx = idxs[min(i, len(idxs) - 1)]
                clearance = float(self.dist_map[int(idx[0]), int(idx[1])] - self.robot_radius)
                rr = float(max(1e-4, clearance))
                centers.append(c)
                radii.append(rr)
                if i >= n - 1:
                    break
                j = i + 1
                while j < n:
                    if float(np.linalg.norm(pts[j] - c)) > rr:
                        break
                    j += 1
                if j >= n:
                    break
                i = int(j)
            return centers, radii

        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        total = float(cum[-1])
        if total < 1e-6:
            idx = idxs[0] if len(idxs) > 0 else np.asarray(self._pos_to_idx(pts[0]), dtype=np.int32)
            clearance = float(self.dist_map[int(idx[0]), int(idx[1])] - self.robot_radius)
            rr = float(np.clip(clearance, 0.12, 0.8))
            return [pts[0].astype(np.float32)], [rr]

        step_m = max(0.45, 8.0 * float(self.res))
        targets = np.arange(0.0, total + 1e-6, step_m, dtype=np.float32)
        if len(targets) <= 0 or float(targets[-1]) < total:
            targets = np.concatenate((targets, np.asarray([total], dtype=np.float32)))

        centers = []
        radii = []
        j = 0
        for s in targets.tolist():
            while j < len(cum) - 2 and float(cum[j + 1]) < float(s):
                j += 1
            c0 = float(cum[j])
            c1 = float(cum[j + 1])
            if c1 <= c0 + 1e-9:
                p = pts[j].astype(np.float32)
                idx = idxs[min(j, len(idxs) - 1)]
            else:
                t = float((float(s) - c0) / (c1 - c0))
                p = ((1.0 - t) * pts[j] + t * pts[j + 1]).astype(np.float32)
                idx = idxs[min(j + (1 if t >= 0.5 else 0), len(idxs) - 1)]
            clearance = float(self.dist_map[int(idx[0]), int(idx[1])] - self.robot_radius)
            rr = float(np.clip(clearance, 0.12, 0.8))
            centers.append(p)
            radii.append(rr)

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

    def _laplacian_fair_path(
        self,
        points,
        anchor_points=None,
        iters=40,
        alpha=0.24,
        do_repair=True,
        anchor_keep=8,
    ):
        p = self._remove_duplicates(np.asarray(points, dtype=np.float32))
        if len(p) < 4:
            return p
        if anchor_points is None:
            anchors = np.zeros((0, 2), dtype=np.float32)
        else:
            anchors = self._sparse_anchor_points(anchor_points, max_keep=max(2, int(anchor_keep)))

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

    def _moving_average_smooth_path(self, points, anchor_points=None, passes=3, anchor_keep=12):
        p = self._remove_duplicates(np.asarray(points, dtype=np.float32))
        if len(p) < 4:
            return p

        anchors = np.zeros((0, 2), dtype=np.float32)
        if anchor_points is not None and len(np.asarray(anchor_points)) > 0:
            anchors = self._sparse_anchor_points(anchor_points, max_keep=max(2, int(anchor_keep)))

        anchor_ids = {0, len(p) - 1}
        if len(anchors) > 0:
            start_i = 0
            for a in anchors:
                d = np.linalg.norm(p[start_i:] - a[None, :], axis=1)
                if len(d) <= 0:
                    continue
                j = int(np.argmin(d))
                k = int(np.clip(start_i + j, 0, len(p) - 1))
                anchor_ids.add(k)
                start_i = k

        for _ in range(int(max(1, passes))):
            pn = p.copy()
            for i in range(1, len(p) - 1):
                if i in anchor_ids:
                    continue
                cand = (0.25 * p[i - 1] + 0.50 * p[i] + 0.25 * p[i + 1]).astype(np.float32)
                if not self._is_world_free(cand):
                    cand = self._nearest_free_world(cand)
                pn[i] = cand
            p = pn
        if not self._path_collision_free(p):
            p = self._repair_dense_path(p)
        return self._remove_duplicates(np.asarray(p, dtype=np.float32))

    def _suppress_spike_turns(self, points, passes=2, angle_thresh_deg=72.0, short_seg_m=0.35):
        p = self._remove_duplicates(np.asarray(points, dtype=np.float32))
        if len(p) < 4:
            return p
        ang_thr = np.deg2rad(float(angle_thresh_deg))
        for _ in range(int(max(1, passes))):
            pn = p.copy()
            for i in range(1, len(p) - 1):
                v1 = (p[i] - p[i - 1]).astype(np.float32)
                v2 = (p[i + 1] - p[i]).astype(np.float32)
                n1 = float(np.linalg.norm(v1))
                n2 = float(np.linalg.norm(v2))
                if n1 < 1e-6 or n2 < 1e-6:
                    continue
                if max(n1, n2) > float(short_seg_m):
                    continue
                c = float(np.clip(np.dot(v1, v2) / (n1 * n2 + 1e-9), -1.0, 1.0))
                ang = float(np.arccos(c))
                if ang <= ang_thr:
                    continue
                cand = (0.5 * (p[i - 1] + p[i + 1])).astype(np.float32)
                if not self._is_world_free(cand):
                    cand = self._nearest_free_world(cand)
                pn[i] = cand
            p = pn
        if not self._path_collision_free(p):
            p = self._repair_dense_path(p)
        return self._remove_duplicates(np.asarray(p, dtype=np.float32))

    def _stabilize_goal_approach(self, points, goal_pos):
        p = self._remove_duplicates(np.asarray(points, dtype=np.float32))
        if len(p) < 3:
            return p
        g = np.asarray(goal_pos, dtype=np.float32)
        d = np.linalg.norm(p - g[None, :], axis=1)
        tail_radius = max(0.9, 12.0 * float(self.res))
        idx = np.where(d < tail_radius)[0]
        if len(idx) == 0:
            return p
        s = int(idx[0])
        tol = max(0.02, 0.4 * float(self.res))
        q = p.copy()
        for i in range(s, len(q) - 1):
            di = float(np.linalg.norm(q[i] - g))
            dj = float(np.linalg.norm(q[i + 1] - g))
            if dj <= di + tol:
                continue
            step = max(float(self.res), float(np.linalg.norm(q[i + 1] - q[i])))
            dirg = (g - q[i]).astype(np.float32)
            ng = float(np.linalg.norm(dirg))
            if ng < 1e-6:
                continue
            cand = (q[i] + dirg * (min(step, max(0.02, di - 0.02)) / ng)).astype(np.float32)
            if not self._is_world_free(cand):
                cand = self._nearest_free_world(cand)
            q[i + 1] = cand

        out = [q[0].copy()]
        for i in range(1, len(q)):
            if i <= s:
                out.append(q[i].copy())
                continue
            prev_d = float(np.linalg.norm(out[-1] - g))
            cur_d = float(np.linalg.norm(q[i] - g))
            if cur_d <= prev_d + tol:
                out.append(q[i].copy())
        if len(out) < 2:
            out = [p[0].copy(), g.copy()]
        out[-1] = g.copy()
        out = self._remove_duplicates(np.asarray(out, dtype=np.float32))
        if not self._path_collision_free(out):
            out = self._repair_dense_path(out)
        return self._remove_duplicates(np.asarray(out, dtype=np.float32))

    def _enforce_goal_monotonic_tail(self, points, goal_pos, tail_radius=None, tol=None):
        p = self._remove_duplicates(np.asarray(points, dtype=np.float32))
        if len(p) < 3:
            return p
        g = np.asarray(goal_pos, dtype=np.float32)
        tr = float(max(0.9, 14.0 * float(self.res))) if tail_radius is None else float(tail_radius)
        eps = float(max(0.01, 0.2 * float(self.res))) if tol is None else float(tol)
        d = np.linalg.norm(p - g[None, :], axis=1)
        idx = np.where(d < tr)[0]
        if len(idx) == 0:
            return p
        s = int(idx[0])

        out = [x.copy() for x in p[: s + 1]]
        prev_d = float(np.linalg.norm(out[-1] - g))
        for i in range(s + 1, len(p) - 1):
            di = float(np.linalg.norm(p[i] - g))
            if di <= prev_d + eps:
                out.append(p[i].copy())
                prev_d = di
                continue
            # Pull back toward goal while keeping clearance.
            last = np.asarray(out[-1], dtype=np.float32)
            vec = (g - last).astype(np.float32)
            nv = float(np.linalg.norm(vec))
            if nv < 1e-6:
                continue
            step = max(float(self.res), 0.5 * float(np.linalg.norm(p[i] - last)))
            cand = (last + vec * (min(step, max(0.02, prev_d - 0.02)) / nv)).astype(np.float32)
            if not self._is_world_free(cand):
                cand = self._nearest_free_world(cand)
            out.append(cand)
            prev_d = float(np.linalg.norm(cand - g))

        out.append(g.copy())
        out_arr = self._remove_duplicates(np.asarray(out, dtype=np.float32))
        if not self._path_collision_free(out_arr):
            out_arr = self._repair_dense_path(out_arr)
        out_arr = self._remove_duplicates(np.asarray(out_arr, dtype=np.float32))
        if len(out_arr) >= 2:
            out_arr[0] = p[0]
            out_arr[-1] = g
        return out_arr

    def _lock_goal_approach_line(self, points, goal_pos, lock_radius=None):
        p = self._remove_duplicates(np.asarray(points, dtype=np.float32))
        if len(p) < 3:
            return p
        g = np.asarray(goal_pos, dtype=np.float32)
        r = float(max(0.85, 12.0 * float(self.res))) if lock_radius is None else float(lock_radius)
        d = np.linalg.norm(p - g[None, :], axis=1)
        idx = np.where(d < r)[0]
        if len(idx) == 0:
            return p
        s = int(idx[0])
        # Find earliest tail anchor with free straight segment to goal.
        k = s
        while k < len(p) - 1 and (not self._segment_collision_free(p[k], g)):
            k += 1
        if k >= len(p):
            return p

        anchor = np.asarray(p[k], dtype=np.float32)
        seg_len = float(np.linalg.norm(g - anchor))
        n = max(2, int(np.ceil(seg_len / max(float(self.res), 1e-3))) + 1)
        tail = np.linspace(anchor, g, n, dtype=np.float32)
        out = np.vstack((p[:k], tail))
        out = self._remove_duplicates(np.asarray(out, dtype=np.float32))
        if len(out) < 2:
            return p
        out[0] = p[0]
        out[-1] = g
        return out

    @staticmethod
    def _penalty_from_below(value, lower, epsilon=0.0):
        val = float(value)
        lb = float(lower) + float(epsilon)
        if val >= lb:
            return 0.0
        return float(lb - val)

    @staticmethod
    def _penalty_to_interval(value, lower, upper, epsilon=0.0):
        val = float(value)
        lo = float(lower) + float(epsilon)
        hi = float(upper) - float(epsilon)
        if val < lo:
            return float(lo - val)
        if val <= hi:
            return 0.0
        return float(val - hi)

    def _optimize_path_teb(
        self,
        seed_points,
        via_points,
        corridor_centers,
        corridor_radii,
        start_pos,
        goal_pos,
    ):
        """Timed-Elastic-Band style optimization on (x, y, dt)."""
        pts = self._remove_duplicates(np.asarray(seed_points, dtype=np.float32))
        start_pos = np.asarray(start_pos, dtype=np.float32)
        goal_pos = np.asarray(goal_pos, dtype=np.float32)
        if len(pts) < 2:
            pts = np.asarray([start_pos, goal_pos], dtype=np.float32)
        pts[0] = start_pos
        pts[-1] = goal_pos
        pts = self._resample_equidistant(pts, step=max(float(self.res), 1e-3))
        if len(pts) < 3:
            dt = np.zeros((max(0, len(pts) - 1),), dtype=np.float32)
            return pts, dt

        # Keep optimization size bounded for stability/performance.
        if len(pts) > 420:
            stride = int(np.ceil(len(pts) / 420.0))
            pts = pts[:: max(1, stride)]
            if len(pts) < 3:
                pts = np.asarray([start_pos, 0.5 * (start_pos + goal_pos), goal_pos], dtype=np.float32)
            pts[0] = start_pos
            pts[-1] = goal_pos

        via = self._remove_duplicates(np.asarray(via_points, dtype=np.float32))
        corr_c = np.asarray(corridor_centers, dtype=np.float32) if corridor_centers is not None else np.zeros((0, 2), dtype=np.float32)
        corr_r = np.asarray(corridor_radii, dtype=np.float32) if corridor_radii is not None else np.zeros((0,), dtype=np.float32)

        # Monotone via-anchor assignment on current trajectory to strengthen
        # attraction without causing non-causal back-and-forth jumps.
        anchor_keep_eff = int(self.via_anchor_keep)
        via_anchors = (
            self._sparse_anchor_points(via, max_keep=int(anchor_keep_eff))
            if len(via) > 0
            else np.zeros((0, 2), dtype=np.float32)
        )
        via_anchor_idx = []
        if len(via_anchors) > 0:
            start_i = 0
            for a in via_anchors:
                d = np.linalg.norm(pts[start_i:] - a[None, :], axis=1)
                if len(d) <= 0:
                    via_anchor_idx.append(start_i)
                    continue
                j = int(np.argmin(d))
                k = int(np.clip(start_i + j, 0, len(pts) - 1))
                via_anchor_idx.append(k)
                start_i = k
            if len(via_anchor_idx) > 0:
                via_anchor_idx[0] = 0
                via_anchor_idx[-1] = len(pts) - 1
        via_anchor_map = {int(i): via_anchors[min(k, len(via_anchors) - 1)] for k, i in enumerate(via_anchor_idx)} if len(via_anchor_idx) > 0 else {}

        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1).astype(np.float32)
        v_ref = 0.40 if self.paper_exact_mode else 0.55
        dt = np.clip(seg / max(v_ref, 1e-3), 0.06, 0.45).astype(np.float32)
        if len(dt) != len(pts) - 1:
            dt = np.full((len(pts) - 1,), 0.10, dtype=np.float32)

        # TEB-like optimization profile (borrowed from noetic semantics):
        # outer-loop adaptive obstacle weighting + inner-loop local optimization.
        via_mult = float(self.via_strength_multiplier)
        outer_iters = 4 if self.paper_exact_mode else 3
        inner_iters = 5 if self.paper_exact_mode else 24
        weight_adapt_factor = 2.0 if self.paper_exact_mode else 1.8
        penalty_eps = 0.05 if self.paper_exact_mode else max(0.01, 0.45 * float(self.res))

        w_smooth = 2.20 if self.paper_exact_mode else 1.58
        w_kin = 0.24 if self.paper_exact_mode else 0.24
        w_shortest = 0.0 if self.paper_exact_mode else 0.05
        w_via = (1.0 if self.paper_exact_mode else 0.72) * via_mult
        w_via_anchor = (1.0 if self.paper_exact_mode else 1.30) * via_mult
        w_corr = 0.36
        w_forward = 1.0 if self.paper_exact_mode else 0.24

        # These map to the canonical TEB edge families.
        w_obs_base = 50.0 if self.paper_exact_mode else 1.10          # EdgeObstacle
        w_infl = 0.1 if self.paper_exact_mode else 0.18               # EdgeInflatedObstacle (2nd term)
        w_vel = 2.0 if self.paper_exact_mode else 1.60                # EdgeVelocity
        w_acc = 1.0 if self.paper_exact_mode else 0.95                # EdgeAcceleration
        w_time = 1.0 if self.paper_exact_mode else 0.14               # EdgeTimeOptimal
        w_vel_obs_ratio = 0.0 if self.paper_exact_mode else 0.35      # EdgeVelocityObstacleRatio

        v_max = 0.40 if self.paper_exact_mode else 1.25
        acc_lim = 1.2
        min_obstacle_dist = float(0.5 if self.paper_exact_mode else (self.robot_radius + 0.10))
        inflation_dist = float(0.6 if self.paper_exact_mode else (min_obstacle_dist + 0.10))
        prox_lb = float(min_obstacle_dist)
        prox_ub = float(min_obstacle_dist + 0.35)
        prox_ratio_max_vel = 1.0

        lr_pos = 0.13
        lr_obs = 0.20
        lr_dt = 0.018
        max_move = float(max(0.24 * self.res, 0.008))

        obs_weight = float(w_obs_base)
        for _outer in range(int(max(1, outer_iters))):
            for _inner in range(int(max(1, inner_iters))):
                nxt = pts.copy()
                for i in range(1, len(pts) - 1):
                    xi = pts[i]
                    grad_xy = np.zeros((2,), dtype=np.float32)

                    # Elastic-band smoothness.
                    grad_xy += w_smooth * (2.0 * xi - pts[i - 1] - pts[i + 1]).astype(np.float32)

                    # Path-length contraction (EdgeShortestPath-style term).
                    d_prev = (xi - pts[i - 1]).astype(np.float32)
                    d_next = (pts[i + 1] - xi).astype(np.float32)
                    n_prev = float(np.linalg.norm(d_prev))
                    n_next = float(np.linalg.norm(d_next))
                    if n_prev > 1e-6 and n_next > 1e-6:
                        grad_xy += w_shortest * ((d_prev / n_prev) - (d_next / n_next)).astype(np.float32)

                    # Time-coupled velocity consistency.
                    dt_l = max(float(dt[i - 1]), 1e-3)
                    dt_r = max(float(dt[i]), 1e-3)
                    v_l = (xi - pts[i - 1]) / dt_l
                    v_r = (pts[i + 1] - xi) / dt_r
                    grad_xy += w_kin * (v_l - v_r).astype(np.float32)

                    # Via attraction: strong on monotone anchors, soft elsewhere.
                    if i in via_anchor_map:
                        grad_xy += w_via_anchor * (xi - np.asarray(via_anchor_map[i], dtype=np.float32)).astype(np.float32)
                    elif len(via) > 0:
                        dv = xi[None, :] - via
                        jv = int(np.argmin(np.sum(dv * dv, axis=1)))
                        grad_xy += w_via * (xi - via[jv]).astype(np.float32)

                    # Corridor membership as soft set constraint.
                    if len(corr_c) > 0:
                        dc = xi[None, :] - corr_c
                        d2 = np.sum(dc * dc, axis=1)
                        jc = int(np.argmin(d2))
                        rr = float(corr_r[min(jc, len(corr_r) - 1)]) if len(corr_r) > 0 else 0.25
                        lim = max(0.08, 0.92 * rr)
                        vec = dc[jc].astype(np.float32)
                        dist = float(np.sqrt(max(d2[jc], 1e-12)))
                        if dist > lim:
                            grad_xy += w_corr * ((dist - lim) / max(dist, 1e-6)) * vec

                    # Diff-drive forward preference (EdgeKinematicsDiffDrive 2nd term).
                    h = (d_prev + d_next).astype(np.float32)
                    nh = float(np.linalg.norm(h))
                    if nh > 1e-6 and n_next > 1e-6:
                        h = h / nh
                        fwd = float(np.dot(d_next, h))
                        pen_back = self._penalty_from_below(fwd, 0.0, 0.0)
                        if pen_back > 0.0:
                            grad_xy += (-w_forward * pen_back * h).astype(np.float32)

                    # Obstacle and inflation penalties (EdgeObstacle / EdgeInflatedObstacle).
                    clear_i = self._clearance_at_world(xi)
                    g_clear = self._clearance_grad_world(xi)
                    pen_obs = self._penalty_from_below(clear_i, min_obstacle_dist, penalty_eps)
                    if pen_obs > 0.0:
                        grad_xy += (-obs_weight * pen_obs * g_clear).astype(np.float32)
                    pen_infl = self._penalty_from_below(clear_i, inflation_dist, 0.0)
                    if pen_infl > 0.0:
                        grad_xy += (-w_infl * pen_infl * g_clear).astype(np.float32)

                    obs_push = np.zeros((2,), dtype=np.float32)
                    if clear_i < min_obstacle_dist:
                        obs_push = ((min_obstacle_dist - clear_i) * g_clear).astype(np.float32)

                    step = (-lr_pos * grad_xy + lr_obs * obs_weight * obs_push).astype(np.float32)
                    sn = float(np.linalg.norm(step))
                    if sn > max_move:
                        step = step * (max_move / (sn + 1e-9))
                    cand = (xi + step).astype(np.float32)
                    if not self._is_world_free(cand):
                        cand = self._nearest_free_world(cand)
                    nxt[i] = cand

                nxt[0] = start_pos
                nxt[-1] = goal_pos
                pts = nxt

                # Time optimization over segment intervals dt:
                # EdgeTimeOptimal + EdgeVelocity + EdgeAcceleration + EdgeVelocityObstacleRatio.
                seg = np.linalg.norm(np.diff(pts, axis=0), axis=1).astype(np.float32) + 1e-6
                dt = np.clip(dt, 1e-3, None).astype(np.float32)
                vel = seg / dt
                grad_dt = np.full_like(dt, w_time, dtype=np.float32)
                vel_cap = np.full_like(vel, float(v_max), dtype=np.float32)

                if w_vel_obs_ratio > 0.0:
                    mids = 0.5 * (pts[:-1] + pts[1:])
                    clear_mid = np.asarray([self._clearance_at_world(m) for m in mids], dtype=np.float32)
                    if prox_ub <= prox_lb + 1e-6:
                        ratio = np.ones_like(clear_mid, dtype=np.float32)
                    else:
                        ratio = np.clip((clear_mid - prox_lb) / (prox_ub - prox_lb), 0.0, 1.0).astype(np.float32)
                    vel_cap_obs = np.maximum(
                        0.05,
                        ratio * float(prox_ratio_max_vel) * float(v_max),
                    ).astype(np.float32)
                    vel_cap = np.minimum(vel_cap, vel_cap_obs).astype(np.float32)

                pen_v = np.asarray(
                    [
                        self._penalty_to_interval(
                            float(vel[k]),
                            0.0,
                            float(vel_cap[k]),
                            penalty_eps,
                        )
                        for k in range(len(vel))
                    ],
                    dtype=np.float32,
                )
                over_v = vel > (vel_cap - penalty_eps)
                if np.any(over_v):
                    grad_dt[over_v] += (
                        -2.0
                        * float(w_vel + w_vel_obs_ratio)
                        * pen_v[over_v]
                        * seg[over_v]
                        / (np.clip(dt[over_v], 1e-3, None) ** 2)
                    ).astype(np.float32)

                if len(vel) > 1:
                    acc = (2.0 * (vel[1:] - vel[:-1]) / np.clip(dt[1:] + dt[:-1], 1e-3, None)).astype(np.float32)
                    pen_a = np.asarray(
                        [
                            self._penalty_to_interval(float(a), -float(acc_lim), float(acc_lim), penalty_eps)
                            for a in acc
                        ],
                        dtype=np.float32,
                    )
                    sgn = np.sign(acc).astype(np.float32)
                    grad_dt[1:] += (
                        -2.0
                        * w_acc
                        * pen_a
                        * sgn
                        * seg[1:]
                        / (np.clip(dt[1:], 1e-3, None) ** 2)
                    ).astype(np.float32)
                    grad_dt[:-1] += (
                        2.0
                        * w_acc
                        * pen_a
                        * sgn
                        * seg[:-1]
                        / (np.clip(dt[:-1], 1e-3, None) ** 2)
                    ).astype(np.float32)

                dt = (dt - lr_dt * grad_dt).astype(np.float32)
                dt = np.clip(dt, 0.05, 0.60).astype(np.float32)

            obs_weight *= float(max(1.0, weight_adapt_factor))

        pts = self._remove_duplicates(np.asarray(pts, dtype=np.float32))
        if len(pts) < 2:
            pts = np.asarray([start_pos, goal_pos], dtype=np.float32)
        pts[0] = start_pos
        pts[-1] = goal_pos

        if self.paper_exact_mode:
            pts = self._resample_equidistant(pts, step=max(float(self.res), 1e-3))
        else:
            # Minimal post-processing to avoid over-smoothing away sampled intent.
            fair_anchors = via
            if len(corr_c) > 0:
                fair_anchors = np.vstack((fair_anchors, corr_c)) if len(fair_anchors) > 0 else corr_c.copy()
            anchor_keep = int(max(4, np.ceil(0.45 * float(self.via_anchor_keep))))
            if len(pts) >= 4:
                fair_iters = self.paper_fair_iters if self.paper_exact_mode else 16
                fair_alpha = self.paper_fair_alpha if self.paper_exact_mode else 0.10
                pts = self._laplacian_fair_path(
                    pts,
                    anchor_points=fair_anchors,
                    iters=fair_iters,
                    alpha=fair_alpha,
                    do_repair=False,
                    anchor_keep=anchor_keep,
                )
            if not self._path_collision_free(pts):
                pts = self._repair_dense_path(pts)
            pts = self._resample_equidistant(pts, step=max(float(self.res), 1e-3))
            if len(pts) < 2:
                pts = np.asarray([start_pos, goal_pos], dtype=np.float32)
            pts[0] = start_pos
            pts[-1] = goal_pos
            if not self._path_collision_free(pts):
                pts = self._repair_dense_path(pts)
                if len(pts) < 2:
                    pts = np.asarray([start_pos, goal_pos], dtype=np.float32)
                    pts[0] = start_pos
                    pts[-1] = goal_pos

            # Final clearance projection to satisfy obstacle-distance constraint.
            min_clear = float(self.robot_radius + 0.02)
            for i in range(1, len(pts) - 1):
                ci = self._clearance_at_world(pts[i])
                if ci < min_clear:
                    gi = self._clearance_grad_world(pts[i])
                    cand = (pts[i] + (min_clear - ci) * gi).astype(np.float32)
                    if not self._is_world_free(cand):
                        cand = self._nearest_free_world(cand)
                    pts[i] = cand

        pts = self._remove_duplicates(np.asarray(pts, dtype=np.float32))
        if len(pts) < 2:
            pts = np.asarray([start_pos, goal_pos], dtype=np.float32)
        pts[0] = start_pos
        pts[-1] = goal_pos
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1).astype(np.float32)
        dt = np.clip(seg / max(v_ref, 1e-3), 0.05, 0.60).astype(np.float32)
        if isinstance(self.last_debug, dict):
            self.last_debug["teb_outer_iters"] = np.asarray([int(outer_iters)], dtype=np.int32)
            self.last_debug["teb_inner_iters"] = np.asarray([int(inner_iters)], dtype=np.int32)
            self.last_debug["teb_weight_adapt_factor"] = np.asarray(
                [float(weight_adapt_factor)], dtype=np.float32
            )
            self.last_debug["teb_weight_obstacle_base"] = np.asarray(
                [float(w_obs_base)], dtype=np.float32
            )
            self.last_debug["teb_weight_inflation"] = np.asarray([float(w_infl)], dtype=np.float32)
            self.last_debug["teb_weight_velocity_obstacle_ratio"] = np.asarray(
                [float(w_vel_obs_ratio)], dtype=np.float32
            )
        return pts, dt

    def _smooth_path(
        self,
        via_points,
        seed_points=None,
        corridor_centers=None,
        corridor_radii=None,
        start_pos=None,
        goal_pos=None,
    ):
        via_points = np.asarray(via_points, dtype=np.float32)
        if self.teb_backend != "teb_like":
            raise RuntimeError(
                f"TEB backend '{self.teb_backend}' is not available in this environment. "
                "Install ROS teb_local_planner and integrate a runtime bridge to use original TEB."
            )
        if start_pos is None:
            start_pos = via_points[0] if len(via_points) > 0 else np.zeros((2,), dtype=np.float32)
        if goal_pos is None:
            goal_pos = via_points[-1] if len(via_points) > 0 else np.zeros((2,), dtype=np.float32)
        start_pos = np.asarray(start_pos, dtype=np.float32)
        goal_pos = np.asarray(goal_pos, dtype=np.float32)

        if seed_points is None or len(np.asarray(seed_points)) < 2:
            seed_points = np.asarray([start_pos, goal_pos], dtype=np.float32)
        else:
            seed_points = np.asarray(seed_points, dtype=np.float32)

        if corridor_centers is None or len(np.asarray(corridor_centers)) == 0:
            corridor_centers = via_points.copy() if len(via_points) > 0 else np.asarray([start_pos, goal_pos], dtype=np.float32)
        else:
            corridor_centers = np.asarray(corridor_centers, dtype=np.float32)
        if corridor_radii is None or len(np.asarray(corridor_radii)) == 0:
            corridor_radii = np.full((len(corridor_centers),), 0.25, dtype=np.float32)
        else:
            corridor_radii = np.asarray(corridor_radii, dtype=np.float32)

        out, dt = self._optimize_path_teb(
            seed_points,
            via_points,
            corridor_centers,
            corridor_radii,
            start_pos,
            goal_pos,
        )
        if len(out) < 2:
            out = np.asarray([start_pos, goal_pos], dtype=np.float32)
            dt = np.zeros((1,), dtype=np.float32)
        out = self._remove_duplicates(np.asarray(out, dtype=np.float32))
        if len(out) < 2:
            out = np.asarray([start_pos, goal_pos], dtype=np.float32)
        out[0] = start_pos
        out[-1] = goal_pos
        seg = np.linalg.norm(np.diff(out, axis=0), axis=1).astype(np.float32)
        v_ref = 0.40 if self.paper_exact_mode else 0.55
        dt = np.clip(seg / max(v_ref, 1e-3), 0.05, 0.60).astype(np.float32)
        return out, np.asarray(dt, dtype=np.float32)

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
