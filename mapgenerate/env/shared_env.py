import cv2
import numpy as np
import os
import json
from env.trajectory_gen import VoronoiTrajectoryGenerator
from planner.replanning import replan_path
from planner.intention_domain import get_intention_domain
from planner.astar import astar_grid, world_to_grid
import scipy.ndimage as ndimage


class SharedEnv:
    _map_pool_cache = {}
    _disk_map_meta_cache = {}

    def __init__(self, config):
        self.config = config.get("env", config)
        self.rew_cfg = config.get("reward", config)
        # Optional low-value adjacent replan penalty (disabled by default).
        # Used by E-line style experiments; no effect on paper-aligned runs
        # unless explicitly enabled in reward config.
        self.low_value_replan_penalty_enabled = bool(
            self.rew_cfg.get("low_value_replan_penalty_enabled", False)
        )
        self.low_value_replan_head_points = max(
            1, int(self.rew_cfg.get("low_value_replan_head_points", 20))
        )
        self.low_value_replan_d0 = float(
            self.rew_cfg.get("low_value_replan_d0", 0.30)
        )
        self.low_value_replan_alpha_base = float(
            self.rew_cfg.get("low_value_replan_alpha_base", 0.30)
        )
        self.low_value_replan_alpha_extra = float(
            self.rew_cfg.get("low_value_replan_alpha_extra", 0.08)
        )
        _default_adj_gap = int(
            max(
                1,
                round(
                    float(self.config.get("T_decision", 0.5))
                    / max(1e-6, float(self.config.get("delta_t", 0.1)))
                ),
            )
        )
        self.low_value_replan_adjacent_gap_steps = int(
            max(
                1,
                self.rew_cfg.get("low_value_replan_adjacent_gap_steps", _default_adj_gap),
            )
        )
        self._last_success_replan_step = -10 ** 9
        self.map_size = self.config["map_size"]
        self.res = self.config["resolution"]
        # Low-level motion step (per env.step). Paper-consistent default ties
        # spatial progression to map resolution Δd.
        self.control_step_m = float(self.config.get("control_step_m", self.res))
        self.control_step_m = max(1e-3, self.control_step_m)
        self.grid_size = int(self.map_size / self.res)
        self.local_grid = int(self.config["local_map_size"] / self.res)
        self.half_map_size = self.map_size / 2.0
        self.start_pos_template = np.array([-4.0, -4.0], dtype=np.float32)
        self.goal_pos_template = np.array([4.0, 4.0], dtype=np.float32)
        # Map-size-based episode horizon (paper style): keep a reasonable
        # minimum for legacy setups while scaling with spatial step length.
        sg_dist = float(np.linalg.norm(self.goal_pos_template - self.start_pos_template))
        map_based_steps = int(np.ceil((2.0 * self.map_size) / self.control_step_m))
        path_based_steps = int(np.ceil((2.0 * sg_dist) / self.control_step_m))
        self.max_episode_steps = int(
            self.config.get("max_episode_steps", max(200, map_based_steps, path_based_steps))
        )
        
        self.H_r = self.config["H_r"]
        self.H_h = self.config["H_h"]
        self.replan_sample_count = int(self.config.get("replan_sample_count", 24))
        self.replan_max_astar_candidates = int(self.config.get("replan_max_astar_candidates", 6))
        self.replan_astar_max_iter = int(self.config.get("replan_astar_max_iter", 3000))
        self.follow_human_traj_motion = bool(self.config.get("follow_human_traj_motion", True))
        self.enforce_first_segment_inside = bool(
            self.config.get("enforce_intention_constraint_on_first_segment", True)
        )
        # Strict paper-like map generation mode:
        # - random non-overlapping circular obstacles
        # - no obstacle-distribution shaping heuristics
        # - no mandatory diverse-route filtering
        self.paper_strict_mapgen = bool(self.config.get("paper_strict_mapgen", True))
        # End-to-end semantic strictness for paper map/trajectory generation.
        # In strict mode we disable semantic extras such as prebuilt map banks
        # and robust fallback trajectories that bypass Alg.2 generation steps.
        self.paper_semantic_strict = bool(self.config.get("paper_semantic_strict", True))
        # Human trajectory generation switches (simplified):
        # - human_traj_mode: "paper" (default) or "legacy"
        # Legacy fine-grained switches are still accepted for backward compatibility.
        self.human_traj_mode = str(self.config.get("human_traj_mode", "paper")).strip().lower()
        if self.human_traj_mode in ("", "paper_exact"):
            self.human_traj_mode = "paper"
        if self.human_traj_mode == "paper":
            self.human_via_attraction_level = 5
            self.human_paper_exact_mode = True
            self.human_teb_backend = "teb_noetic"
            self.human_route_switch_fallback_enabled = False
        else:
            self.human_via_attraction_level = int(
                np.clip(int(self.config.get("human_via_attraction_level", 5)), 1, 5)
            )
            self.human_paper_exact_mode = bool(self.config.get("human_paper_exact_mode", True))
            self.human_teb_backend = str(self.config.get("human_teb_backend", "teb_like")).strip().lower()
            if self.human_teb_backend == "":
                self.human_teb_backend = "teb_like"
            self.human_route_switch_fallback_enabled = bool(
                self.config.get("human_route_switch_fallback_enabled", False)
            )
        # Human-involvement mode switch:
        # - enabled: use gated/proxy logic (legacy implementation path).
        # - disabled (default): training-style behavior, always treat as involved
        #   so gamma_h keeps updating without proxy estimation.
        self.human_involvement_gate_enabled = bool(
            self.config.get("human_involvement_gate_enabled", False)
        )
        # Proxy settings for the gated mode above.
        self.human_intervention_proxy_enabled = bool(
            self.config.get("human_intervention_proxy_enabled", True)
        )
        self.human_intervention_future_window = max(
            6,
            int(
                self.config.get(
                    "human_intervention_future_window",
                    max(10, min(int(self.H_r), 24)),
                )
            ),
        )
        self.human_intervention_local_window = max(
            2,
            int(self.config.get("human_intervention_local_window", 8)),
        )
        self.human_intervention_future_err_on = float(
            self.config.get("human_intervention_future_err_on", max(0.28, 5.5 * self.res))
        )
        self.human_intervention_future_err_off = float(
            self.config.get("human_intervention_future_err_off", max(0.18, 3.6 * self.res))
        )
        self.human_intervention_lateral_on = float(
            self.config.get("human_intervention_lateral_on", max(0.16, 3.2 * self.res))
        )
        self.human_intervention_lateral_off = float(
            self.config.get("human_intervention_lateral_off", max(0.10, 2.0 * self.res))
        )
        self.human_intervention_angle_on_deg = float(
            self.config.get("human_intervention_angle_on_deg", 18.0)
        )
        self.human_intervention_angle_off_deg = float(
            self.config.get("human_intervention_angle_off_deg", 10.0)
        )
        self.human_intervention_on_steps = max(
            1,
            int(self.config.get("human_intervention_on_steps", 3)),
        )
        self.human_intervention_off_steps = max(
            1,
            int(self.config.get("human_intervention_off_steps", 4)),
        )
        self._human_intervening = False
        self._human_intervene_on_count = 0
        self._human_intervene_off_count = 0
        self._last_intervention_metrics = {
            "future_err": 0.0,
            "lateral_err": 0.0,
            "dir_err_deg": 0.0,
            "raw_trigger": 0,
            "raw_release": 0,
        }
        # Arc-length accumulator for gamma_h sampling at spatial step Delta d.
        self._intervention_last_pos = None
        self._intervention_travel_accum = 0.0
        self.robot_path_smoothing = bool(self.config.get("robot_path_smoothing", True))
        self.robot_path_spline_s = float(self.config.get("robot_path_spline_s", 0.0065))
        # Smoothing performance controls (semantic-preserving).
        self.robot_path_smooth_max_iter = int(self.config.get("robot_path_smooth_max_iter", 45))
        self.robot_path_smooth_step_factor = float(self.config.get("robot_path_smooth_step_factor", 1.25))
        self.robot_path_smooth_max_points = int(self.config.get("robot_path_smooth_max_points", 220))
        self.robot_path_smooth_collision_check_interval = int(
            self.config.get("robot_path_smooth_collision_check_interval", 3)
        )
        self.robot_path_smooth_early_stop = float(
            self.config.get("robot_path_smooth_early_stop", max(0.0025, 0.05 * self.res))
        )
        self.robot_path_smooth_patience = int(self.config.get("robot_path_smooth_patience", 3))
        self.obstacle_count = int(self.config.get("obstacle_count", 15))
        self.obstacle_count_min = int(self.config.get("obstacle_count_min", max(12, self.obstacle_count - 3)))
        self.obstacle_count_max = int(self.config.get("obstacle_count_max", max(self.obstacle_count, 18)))
        if self.obstacle_count_max < self.obstacle_count_min:
            self.obstacle_count_max = self.obstacle_count_min
        if self.paper_strict_mapgen:
            # Keep count close to paper's scenario scale and avoid hidden shaping.
            self.obstacle_count = int(np.clip(self.obstacle_count, 10, 24))
            self.obstacle_count_min = int(np.clip(self.obstacle_count_min, 10, 24))
            self.obstacle_count_max = int(np.clip(self.obstacle_count_max, 10, 24))
            if self.obstacle_count_max < self.obstacle_count_min:
                self.obstacle_count_max = self.obstacle_count_min
        self.worker_rank = int(self.config.get("worker_rank", 0))
        self.worker_count = max(1, int(self.config.get("worker_count", 1)))
        self.map_pool_size = int(self.config.get("map_pool_size", 0))
        self.map_pool_require_diverse_routes = bool(
            self.config.get("map_pool_require_diverse_routes", False)
        )
        if self.paper_strict_mapgen:
            # Paper text does not require pre-filtering maps by route diversity.
            self.map_pool_require_diverse_routes = False
        self.use_disk_map_bank = bool(self.config.get("use_disk_map_bank", False))
        self.disk_map_bank_dir = str(self.config.get("disk_map_bank_dir", ""))
        if self.paper_strict_mapgen and self.paper_semantic_strict:
            # Paper states trajectory generation happens at each episode start;
            # disable disk/in-memory map banks in strict semantic mode.
            self.use_disk_map_bank = False
            self.map_pool_size = 0
        self.map_pool_in_memory_total = int(self.config.get("map_pool_in_memory_total", 1200))
        self.map_pool_reload_episodes = max(1, int(self.config.get("map_pool_reload_episodes", 1)))
        # Sampling consistency knobs (no extra memory):
        # - strict reload: allow shard switch once reload-episode threshold is met,
        #   without waiting for local in-memory pool exhaustion.
        # - balanced worker walk: workers walk shard ring with worker_count stride
        #   to reduce simultaneous overlap on the same shard.
        self.disk_map_bank_strict_reload_by_episodes = bool(
            self.config.get("disk_map_bank_strict_reload_by_episodes", True)
        )
        self.disk_map_bank_balanced_worker_walk = bool(
            self.config.get("disk_map_bank_balanced_worker_walk", True)
        )
        self.map_pool = []
        self._map_pool_order = np.zeros((0,), dtype=np.int32)
        self._map_pool_cursor = 0
        self._episodes_since_pool_reload = 0
        self._disk_bank_shards = []
        self._disk_bank_total_maps = 0
        self._disk_bank_reload_count = 0
        self._disk_bank_start = 0
        self._disk_bank_stride = 1
        self.last_generated_circles = []
        self._segment_ts_cache = {}
        if self.use_disk_map_bank:
            self._init_disk_map_bank()
        elif self.map_pool_size > 0:
            cache_key = (
                self.grid_size,
                self.res,
                self.obstacle_count,
                self.obstacle_count_min,
                self.obstacle_count_max,
                self.map_pool_size,
            )
            if cache_key in SharedEnv._map_pool_cache:
                self.map_pool = SharedEnv._map_pool_cache[cache_key]
            else:
                self._build_map_pool(self.map_pool_size)
                SharedEnv._map_pool_cache[cache_key] = self.map_pool
        if len(self.map_pool) > 0:
            self._reset_map_pool_cycle()

        self.reset()

    def _reset_map_pool_cycle(self):
        n = int(len(self.map_pool))
        if n <= 0:
            self._map_pool_order = np.zeros((0,), dtype=np.int32)
            self._map_pool_cursor = 0
            return
        self._map_pool_order = np.random.permutation(n).astype(np.int32)
        self._map_pool_cursor = 0

    def _sample_map_from_pool(self):
        if len(self.map_pool) == 0:
            return None
        # In disk-bank mode, optionally switch shard as soon as we reached the
        # configured episode threshold (without waiting to exhaust local pool).
        if (
            self.use_disk_map_bank
            and self.disk_map_bank_strict_reload_by_episodes
            and self._episodes_since_pool_reload >= self.map_pool_reload_episodes
        ):
            self._load_map_pool_from_disk(force=True)
        if self._map_pool_cursor >= len(self._map_pool_order):
            if self.use_disk_map_bank:
                self._load_map_pool_from_disk(force=False)
            else:
                self._reset_map_pool_cycle()
        if len(self._map_pool_order) == 0:
            return self.map_pool[int(np.random.randint(len(self.map_pool)))]
        idx = int(self._map_pool_order[self._map_pool_cursor])
        self._map_pool_cursor += 1
        self._episodes_since_pool_reload += 1
        return self.map_pool[idx]

    def _pack_pool_shard(self, maps, inflated_maps, traj_concat, traj_offsets, traj_lengths, target_local):
        n = int(maps.shape[0])
        if n <= 0:
            self.map_pool = []
            self._reset_map_pool_cycle()
            return
        target = max(1, min(int(target_local), n))
        if target < n:
            select = np.random.choice(n, size=target, replace=False).astype(np.int32)
        else:
            select = np.arange(n, dtype=np.int32)
        pool = []
        for idx in select.tolist():
            off = int(traj_offsets[idx])
            ln = int(traj_lengths[idx])
            tr = traj_concat[off : off + ln]
            if tr is None or len(tr) <= 1:
                tr = np.asarray([self.start_pos_template.copy(), self.goal_pos_template.copy()], dtype=np.float32)
            pool.append(
                {
                    "map": maps[idx].copy().astype(np.uint8),
                    "inflated_map": inflated_maps[idx].copy().astype(np.uint8),
                    "human_traj": np.asarray(tr, dtype=np.float32).copy(),
                }
            )
        self.map_pool = pool
        self._reset_map_pool_cycle()
        self._episodes_since_pool_reload = 0

    def _init_disk_map_bank(self):
        bank_dir = os.path.abspath(self.disk_map_bank_dir) if self.disk_map_bank_dir else ""
        if not bank_dir:
            raise ValueError("use_disk_map_bank=True but disk_map_bank_dir is empty.")
        meta_path = os.path.join(bank_dir, "metadata.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Disk map bank metadata not found: {meta_path}")
        meta = SharedEnv._disk_map_meta_cache.get(meta_path, None)
        if meta is None:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            SharedEnv._disk_map_meta_cache[meta_path] = meta
        shards = meta.get("shards", [])
        if not shards:
            raise RuntimeError(f"Disk map bank has no shards: {meta_path}")
        self._disk_bank_shards = [os.path.join(bank_dir, str(s["file"])) for s in shards]
        self._disk_bank_total_maps = int(meta.get("total_maps", 0))
        n_shards = max(1, len(self._disk_bank_shards))
        if self.disk_map_bank_balanced_worker_walk:
            # Balanced ring walk: spread workers over different shard phases and
            # advance by worker_count stride to reduce overlap per reload epoch.
            self._disk_bank_start = int(self.worker_rank % n_shards)
            self._disk_bank_stride = int(max(1, min(self.worker_count, n_shards)))
        else:
            # Legacy walk.
            self._disk_bank_start = int(
                (self.worker_rank * 104729 + self.grid_size + self.obstacle_count) % n_shards
            )
            self._disk_bank_stride = 1
        total_limit = max(1, int(self.map_pool_in_memory_total))
        local_limit = int(np.ceil(float(total_limit) / float(max(1, self.worker_count))))
        if self.map_pool_size > 0:
            local_limit = min(local_limit, int(self.map_pool_size))
        self.map_pool_size = max(1, local_limit)
        self._disk_bank_reload_count = 0
        self._load_map_pool_from_disk(force=True)
        print(
            f"🗂️ Disk map bank loaded | total={self._disk_bank_total_maps} | "
            f"worker={self.worker_rank}/{self.worker_count} | in-memory={len(self.map_pool)}"
        )

    def _load_map_pool_from_disk(self, force=False):
        if not self.use_disk_map_bank:
            return
        if (not force) and (self._episodes_since_pool_reload < self.map_pool_reload_episodes):
            self._reset_map_pool_cycle()
            return
        n_shards = len(self._disk_bank_shards)
        if n_shards <= 0:
            return
        sid = int((self._disk_bank_start + self._disk_bank_reload_count * self._disk_bank_stride) % n_shards)
        shard_path = self._disk_bank_shards[sid]
        if not os.path.exists(shard_path):
            raise FileNotFoundError(f"Map bank shard missing: {shard_path}")
        with np.load(shard_path, allow_pickle=False) as d:
            maps = np.asarray(d["maps"], dtype=np.uint8)
            inflated_maps = np.asarray(d["inflated_maps"], dtype=np.uint8)
            traj_concat = np.asarray(d["human_traj_concat"], dtype=np.float32)
            traj_offsets = np.asarray(d["human_traj_offsets"], dtype=np.int64)
            traj_lengths = np.asarray(d["human_traj_lengths"], dtype=np.int64)
        self._pack_pool_shard(
            maps,
            inflated_maps,
            traj_concat,
            traj_offsets,
            traj_lengths,
            target_local=self.map_pool_size,
        )
        self._disk_bank_reload_count += 1

    def _apply_boundary_obstacles(self, target_map):
        """Treat map border as occupied so planner/Voronoi respect world bounds."""
        if self.paper_strict_mapgen and self.paper_semantic_strict:
            return
        border_m = float(self.config.get("boundary_obstacle_thickness_m", self.res))
        if border_m <= 0.0:
            return
        t = max(1, int(np.ceil(border_m / float(self.res))))
        target_map[:t, :] = 1
        target_map[-t:, :] = 1
        target_map[:, :t] = 1
        target_map[:, -t:] = 1

    def _world_to_grid_idx(self, pos):
        idx = np.rint((np.asarray(pos, dtype=np.float32) + self.half_map_size) / float(self.res)).astype(np.int32)
        idx = np.clip(idx, 0, self.grid_size - 1)
        return int(idx[0]), int(idx[1])

    def _world_to_grid_idx_batch(self, points):
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim == 1:
            pts = pts[None, :]
        idx = np.rint((pts + self.half_map_size) / float(self.res)).astype(np.int32)
        np.clip(idx, 0, self.grid_size - 1, out=idx)
        return idx

    def _clear_disk(self, target_map, pos, radius_m):
        radius_cells = max(1, int(np.ceil(float(radius_m) / float(self.res))))
        cx, cy = self._world_to_grid_idx(pos)
        x0, x1 = max(0, cx - radius_cells), min(self.grid_size - 1, cx + radius_cells)
        y0, y1 = max(0, cy - radius_cells), min(self.grid_size - 1, cy + radius_cells)
        if x1 < x0 or y1 < y0:
            return
        yy, xx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
        # yy/xx order follows map[y, x] style indexing used by numpy slicing.
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_cells ** 2
        patch = target_map[x0 : x1 + 1, y0 : y1 + 1]
        patch[mask.T] = 0

    def _sanitize_start_goal_zones(self, base_map, inflated_map=None):
        if self.paper_strict_mapgen and self.paper_semantic_strict:
            return
        # Keep start/goal neighborhoods free so planner initialization is feasible.
        self._clear_disk(base_map, self.start_pos_template, radius_m=0.35)
        self._clear_disk(base_map, self.goal_pos_template, radius_m=0.35)
        if inflated_map is not None:
            self._clear_disk(inflated_map, self.start_pos_template, radius_m=0.15)
            self._clear_disk(inflated_map, self.goal_pos_template, radius_m=0.15)

    def _has_diverse_routes(self, inflated_map):
        direct = astar_grid(
            inflated_map,
            self.start_pos_template,
            self.goal_pos_template,
            self.res,
            inflate_obstacles=False,
            max_iter=self.replan_astar_max_iter,
        )
        if direct is None or len(direct) <= 1:
            return False

        diag = (self.goal_pos_template - self.start_pos_template).astype(np.float32)
        dnorm = float(np.linalg.norm(diag) + 1e-9)
        perp = np.array([-diag[1], diag[0]], dtype=np.float32) / dnorm
        center = 0.5 * (self.start_pos_template + self.goal_pos_template)
        offset = 1.8
        waypoints = [center + offset * perp, center - offset * perp]
        low = -self.half_map_size + self.res
        high = self.half_map_size - self.res
        waypoints = [np.clip(wp, low, high) for wp in waypoints]

        routes = []
        for wp in waypoints:
            p_a = astar_grid(
                inflated_map,
                self.start_pos_template,
                wp,
                self.res,
                inflate_obstacles=False,
                max_iter=self.replan_astar_max_iter,
            )
            if p_a is None or len(p_a) <= 1:
                continue
            p_b = astar_grid(
                inflated_map,
                wp,
                self.goal_pos_template,
                self.res,
                inflate_obstacles=False,
                max_iter=self.replan_astar_max_iter,
            )
            if p_b is None or len(p_b) <= 1:
                continue
            merged = np.vstack((np.asarray(p_a), np.asarray(p_b)[1:]))
            routes.append(merged)

        if len(routes) < 2:
            return False

        idx_a = np.asarray([world_to_grid(p, self.res, self.grid_size) for p in routes[0]], dtype=np.int32)
        idx_b = np.asarray([world_to_grid(p, self.res, self.grid_size) for p in routes[1]], dtype=np.int32)
        set_a = set(map(tuple, idx_a.tolist()))
        set_b = set(map(tuple, idx_b.tolist()))
        overlap = float(len(set_a.intersection(set_b))) / float(max(1, min(len(set_a), len(set_b))))
        return overlap < 0.84

    def _path_exists_for_pool(self, inflated_map):
        path = astar_grid(
            inflated_map,
            self.start_pos_template,
            self.goal_pos_template,
            self.res,
            inflate_obstacles=False,
            max_iter=self.replan_astar_max_iter,
        )
        if path is not None and len(path) > 1:
            return True
        # 0.05m resolution has ~4x more grid cells than 0.1m. Retry with a
        # scaled iteration budget to avoid false "no path" rejections.
        retry_iter = max(
            int(self.replan_astar_max_iter) * 4,
            int(0.25 * float(self.grid_size * self.grid_size)),
        )
        retry_iter = min(retry_iter, 25000)
        if retry_iter <= int(self.replan_astar_max_iter):
            return False
        path_retry = astar_grid(
            inflated_map,
            self.start_pos_template,
            self.goal_pos_template,
            self.res,
            inflate_obstacles=False,
            max_iter=retry_iter,
        )
        return path_retry is not None and len(path_retry) > 1

    def _new_human_traj_generator(self, base_map):
        cap_cfg = self.config.get("human_paper_path_len_ratio_cap", None)
        via_force_cfg = self.config.get("human_paper_force_via_level", None)
        sigma_cfg = self.config.get("human_paper_sigma_scale", None)
        fair_iters_cfg = self.config.get("human_paper_fair_iters", None)
        fair_alpha_cfg = self.config.get("human_paper_fair_alpha", None)
        if self.paper_strict_mapgen:
            # Strict mode: use generator defaults unless user explicitly disables strict mode.
            cap_cfg = None
            via_force_cfg = None
            sigma_cfg = None
            fair_iters_cfg = None
            fair_alpha_cfg = None
        return VoronoiTrajectoryGenerator(
            base_map,
            self.res,
            via_attraction_level=self.human_via_attraction_level,
            paper_exact_mode=self.human_paper_exact_mode,
            teb_backend=self.human_teb_backend,
            route_switch_fallback_enabled=self.human_route_switch_fallback_enabled,
            paper_path_len_ratio_cap=cap_cfg,
            paper_force_via_level=via_force_cfg,
            paper_sigma_scale=sigma_cfg,
            paper_fair_iters=fair_iters_cfg,
            paper_fair_alpha=fair_alpha_cfg,
        )

    def _build_map_pool(self, pool_size):
        print(f"⏳ Building map pool ({pool_size} maps)...")
        min_count = int(self.obstacle_count_min)
        max_count = int(self.obstacle_count_max)
        if max_count < min_count:
            max_count = min_count
        vals_count = np.arange(min_count, max_count + 1, dtype=np.int32)
        center_count = 0.5 * (float(min_count) + float(max_count))
        w_count = np.exp(-0.5 * ((vals_count.astype(np.float32) - center_count) / 0.8) ** 2)
        w_count = w_count / np.sum(w_count)
        for _ in range(int(pool_size)):
            accepted = False
            # Keep a bounded retry budget per map to maintain high throughput.
            retry_budget = 192 if (self.paper_strict_mapgen and self.paper_semantic_strict) else (
                24 if self.paper_strict_mapgen else 6
            )
            for _try in range(retry_budget):
                occ_count = int(np.random.choice(vals_count, p=w_count))
                base_map = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
                try:
                    self._generate_obstacles(base_map, target_count=occ_count)
                except RuntimeError:
                    continue
                self._apply_boundary_obstacles(base_map)
                self._sanitize_start_goal_zones(base_map)
                inflated_map = ndimage.binary_dilation(base_map, iterations=2).astype(np.uint8)
                self._apply_boundary_obstacles(inflated_map)
                self._sanitize_start_goal_zones(base_map, inflated_map)
                if self.map_pool_require_diverse_routes and (not self._has_diverse_routes(inflated_map)):
                    continue
                if not self._path_exists_for_pool(inflated_map):
                    continue
                generator = self._new_human_traj_generator(base_map)
                human_traj = generator.generate_human_like_trajectory(
                    self.start_pos_template.copy(), self.goal_pos_template.copy()
                )
                if human_traj is None or len(human_traj) <= 1:
                    continue
                self.map_pool.append(
                    {
                        "map": base_map,
                        "inflated_map": inflated_map,
                        "human_traj": human_traj,
                    }
                )
                accepted = True
                break
            if not accepted:
                if self.paper_strict_mapgen and self.paper_semantic_strict:
                    raise RuntimeError("Strict paper map-pool build failed: cannot sample valid map/trajectory.")
                # Fallback to an easy-but-valid map instead of endless rejects.
                base_map = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
                self._generate_obstacles(base_map, target_count=min_count)
                self._apply_boundary_obstacles(base_map)
                self._sanitize_start_goal_zones(base_map)
                inflated_map = ndimage.binary_dilation(base_map, iterations=2).astype(np.uint8)
                self._apply_boundary_obstacles(inflated_map)
                self._sanitize_start_goal_zones(base_map, inflated_map)
                generator = self._new_human_traj_generator(base_map)
                human_traj = generator.generate_human_like_trajectory(
                    self.start_pos_template.copy(), self.goal_pos_template.copy()
                )
                if human_traj is None or len(human_traj) <= 1:
                    human_traj = np.asarray(
                        [self.start_pos_template.copy(), self.goal_pos_template.copy()],
                        dtype=np.float32,
                    )
                self.map_pool.append(
                    {
                        "map": base_map,
                        "inflated_map": inflated_map,
                        "human_traj": human_traj,
                    }
                )
        print("✅ Map pool ready.")

    def _generate_one_episode_strict(self):
        """Generate one paper-semantic episode map + trajectories.

        This path intentionally avoids semantic fallbacks (e.g. straight-line
        substitution) and keeps retrying map sampling until Alg.2 trajectory
        generation and start-goal planning both succeed.
        """
        min_count = int(self.obstacle_count_min)
        max_count = int(self.obstacle_count_max)
        if max_count < min_count:
            max_count = min_count
        vals_count = np.arange(min_count, max_count + 1, dtype=np.int32)
        center_count = 0.5 * (float(min_count) + float(max_count))
        w_count = np.exp(-0.5 * ((vals_count.astype(np.float32) - center_count) / 0.8) ** 2)
        w_count = w_count / np.sum(w_count)

        max_tries = int(max(120, self.config.get("paper_episode_max_tries", 420)))
        for _ in range(max_tries):
            occ_count = int(np.random.choice(vals_count, p=w_count))
            base_map = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
            try:
                self._generate_obstacles(base_map, target_count=occ_count)
            except RuntimeError:
                continue
            inflated_map = ndimage.binary_dilation(base_map, iterations=2).astype(np.uint8)
            if not self._path_exists_for_pool(inflated_map):
                continue

            generator = self._new_human_traj_generator(base_map)
            human_traj = generator.generate_human_like_trajectory(
                self.start_pos_template.copy(), self.goal_pos_template.copy()
            )
            if human_traj is None or len(human_traj) <= 1:
                continue

            robot_path = replan_path(
                inflated_map,
                self.start_pos_template.copy(),
                self.goal_pos_template.copy(),
                None,
                self.res,
                sample_count=self.replan_sample_count,
                max_astar_candidates=self.replan_max_astar_candidates,
                astar_max_iter=self.replan_astar_max_iter,
            )
            if robot_path is None or len(robot_path) <= 1:
                continue
            return base_map, inflated_map, human_traj, robot_path, generator

        raise RuntimeError(
            "Strict paper episode generation failed: unable to sample a valid map/trajectory pair."
        )

    def reset(self):
        self.robot_pos = self.start_pos_template.copy()
        self.goal_pos = self.goal_pos_template.copy()
        self.robot_path = None
        self.human_traj_debug = {}

        if self.paper_strict_mapgen and self.paper_semantic_strict and (not self.map_pool):
            (
                self.map,
                self.inflated_map,
                self.human_traj,
                self.robot_path,
                self.generator,
            ) = self._generate_one_episode_strict()
            self.human_traj_debug = getattr(self.generator, "last_debug", {})
        elif self.map_pool:
            sample = self._sample_map_from_pool()
            if sample is None:
                sample = self.map_pool[np.random.randint(len(self.map_pool))]
            self.map = sample["map"].copy()
            self.inflated_map = sample["inflated_map"].copy()
            self._sanitize_start_goal_zones(self.map, self.inflated_map)
            self.human_traj = sample["human_traj"].copy()
        else:
            self.robot_path = None
            self.human_traj = np.asarray([self.robot_pos.copy(), self.goal_pos.copy()], dtype=np.float32)
            min_count = int(self.obstacle_count_min)
            max_count = int(self.obstacle_count_max)
            if max_count < min_count:
                max_count = min_count
            vals_count = np.arange(min_count, max_count + 1, dtype=np.int32)
            center_count = 0.5 * (float(min_count) + float(max_count))
            w_count = np.exp(-0.5 * ((vals_count.astype(np.float32) - center_count) / 0.8) ** 2)
            w_count = w_count / np.sum(w_count)
            found = False
            for _ in range(36):
                occ_count = int(np.random.choice(vals_count, p=w_count))
                self.map = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
                self._generate_obstacles(self.map, target_count=occ_count)
                self._apply_boundary_obstacles(self.map)
                self._sanitize_start_goal_zones(self.map)
                self.inflated_map = ndimage.binary_dilation(self.map, iterations=2).astype(np.uint8)
                self._apply_boundary_obstacles(self.inflated_map)
                self._sanitize_start_goal_zones(self.map, self.inflated_map)
                if self.map_pool_require_diverse_routes and (not self._has_diverse_routes(self.inflated_map)):
                    continue
                self.generator = self._new_human_traj_generator(self.map)
                self.human_traj = self.generator.generate_human_like_trajectory(
                    self.robot_pos, self.goal_pos
                )
                self.human_traj_debug = getattr(self.generator, "last_debug", {})
                self.robot_path = replan_path(
                    self.inflated_map,
                    self.robot_pos,
                    self.goal_pos,
                    None,
                    self.res,
                    sample_count=self.replan_sample_count,
                    max_astar_candidates=self.replan_max_astar_candidates,
                    astar_max_iter=self.replan_astar_max_iter,
                )
                if self.robot_path is not None and len(self.robot_path) > 1:
                    found = True
                    break

            # Robust fallback: guarantee feasible start->goal path for eval/train
            # episodes, otherwise MED can be inflated by unrecoverable replanning.
            if (not found) or self.robot_path is None or len(self.robot_path) <= 1 or len(self.human_traj) <= 1:
                repaired = False
                for _ in range(32):
                    self.map = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
                    occ_count = int(np.random.choice(vals_count, p=w_count))
                    self._generate_obstacles(self.map, target_count=occ_count)
                    self._apply_boundary_obstacles(self.map)
                    self._sanitize_start_goal_zones(self.map)
                    self.inflated_map = ndimage.binary_dilation(self.map, iterations=2).astype(np.uint8)
                    self._apply_boundary_obstacles(self.inflated_map)
                    self._sanitize_start_goal_zones(self.map, self.inflated_map)
                    if not self._path_exists_for_pool(self.inflated_map):
                        continue
                    self.generator = self._new_human_traj_generator(self.map)
                    self.human_traj = self.generator.generate_human_like_trajectory(
                        self.robot_pos, self.goal_pos
                    )
                    self.human_traj_debug = getattr(self.generator, "last_debug", {})
                    self.robot_path = replan_path(
                        self.inflated_map,
                        self.robot_pos,
                        self.goal_pos,
                        None,
                        self.res,
                        sample_count=self.replan_sample_count,
                        max_astar_candidates=self.replan_max_astar_candidates,
                        astar_max_iter=self.replan_astar_max_iter,
                    )
                    if (
                        self.robot_path is not None
                        and len(self.robot_path) > 1
                        and self.human_traj is not None
                        and len(self.human_traj) > 1
                    ):
                        repaired = True
                        break

                if not repaired:
                    # Last-resort easy map to keep episode valid.
                    self.map = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
                    self._generate_obstacles(self.map, target_count=min_count)
                    self._apply_boundary_obstacles(self.map)
                    self._sanitize_start_goal_zones(self.map)
                    self.inflated_map = ndimage.binary_dilation(self.map, iterations=2).astype(np.uint8)
                    self._apply_boundary_obstacles(self.inflated_map)
                    self._sanitize_start_goal_zones(self.map, self.inflated_map)
                    self.generator = self._new_human_traj_generator(self.map)
                    self.human_traj = self.generator.generate_human_like_trajectory(
                        self.robot_pos, self.goal_pos
                    )
                    self.human_traj_debug = getattr(self.generator, "last_debug", {})
                    if self.human_traj is None or len(self.human_traj) <= 1:
                        self.human_traj = np.asarray(
                            [self.robot_pos.copy(), self.goal_pos.copy()], dtype=np.float32
                        )
                    self.robot_path = replan_path(
                        self.inflated_map,
                        self.robot_pos,
                        self.goal_pos,
                        None,
                        self.res,
                        sample_count=self.replan_sample_count,
                        max_astar_candidates=self.replan_max_astar_candidates,
                        astar_max_iter=self.replan_astar_max_iter,
                    )

        self._refresh_inflated_distance_map()

        if self.robot_path is None:
            self.robot_path = replan_path(
                self.inflated_map,
                self.robot_pos,
                self.goal_pos,
                None,
                self.res,
                sample_count=self.replan_sample_count,
                max_astar_candidates=self.replan_max_astar_candidates,
                astar_max_iter=self.replan_astar_max_iter,
            )
        if self.robot_path is not None and len(self.robot_path) > 1:
            self.robot_path = self._smooth_robot_path(
                self.robot_path,
                self.robot_pos,
                self.goal_pos,
            )
        if self.robot_path is None or len(self.robot_path) == 0:
            self.robot_path = np.array([self.robot_pos.copy()], dtype=np.float32)

        self.human_history = [self.robot_pos.copy()]
        # Historical path buffer gamma_h (Algorithm 1): starts empty and is
        # updated only when intervention is detected.
        self.intervention_buffer = []
        self.robot_history = [self.robot_pos.copy()]
        self.human_follow_idx = 1 if len(self.human_traj) > 1 else 0
        self.blocked_by_invalid_domain = False
        self.prev_action = 0
        self.step_idx = 0
        self._human_intervening = False
        self._human_intervene_on_count = 0
        self._human_intervene_off_count = 0
        self._last_intervention_metrics = {
            "future_err": 0.0,
            "lateral_err": 0.0,
            "dir_err_deg": 0.0,
            "raw_trigger": 0,
            "raw_release": 0,
        }
        self._intervention_last_pos = None
        self._intervention_travel_accum = 0.0
        self._last_success_replan_step = -10 ** 9

        return self._get_state()

    def _nearest_path_index(self, path, point):
        p = np.asarray(path, dtype=np.float32)
        if len(p) <= 0:
            return 0
        d2 = np.sum((p - np.asarray(point, dtype=np.float32)[None, :]) ** 2, axis=1)
        return int(np.argmin(d2))

    def _point_to_polyline_distance(self, point, polyline):
        pts = np.asarray(polyline, dtype=np.float32)
        q = np.asarray(point, dtype=np.float32).reshape(1, 2)
        if len(pts) <= 0:
            return 0.0
        if len(pts) == 1:
            return float(np.linalg.norm(pts[0] - q[0]))
        a = pts[:-1]
        b = pts[1:]
        ab = b - a
        aq = q - a
        denom = np.sum(ab * ab, axis=1)
        denom = np.maximum(denom, 1e-9)
        t = np.clip(np.sum(aq * ab, axis=1) / denom, 0.0, 1.0)
        proj = a + (ab * t[:, None])
        return float(np.min(np.linalg.norm(proj - q, axis=1)))

    def _tangent_at(self, path, idx, local_window):
        p = np.asarray(path, dtype=np.float32)
        n = len(p)
        if n <= 1:
            return np.zeros((2,), dtype=np.float32)
        i = int(np.clip(idx, 0, n - 1))
        w = int(max(1, local_window))
        i0 = max(0, i - w)
        i1 = min(n - 1, i + w)
        if i1 <= i0:
            if i + 1 < n:
                vec = p[i + 1] - p[i]
            elif i - 1 >= 0:
                vec = p[i] - p[i - 1]
            else:
                vec = np.zeros((2,), dtype=np.float32)
        else:
            vec = p[i1] - p[i0]
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-9:
            return np.zeros((2,), dtype=np.float32)
        return (vec / norm).astype(np.float32)

    def _estimate_human_intervention_proxy(self):
        if not bool(self.human_intervention_proxy_enabled):
            return True, {
                "future_err": 0.0,
                "lateral_err": 0.0,
                "dir_err_deg": 0.0,
                "raw_trigger": 1,
                "raw_release": 0,
            }

        if self.robot_path is None or len(self.robot_path) <= 1:
            # Degenerate desired path should not disable replanning forever.
            # Treat as active correction demand so gamma_h can accumulate.
            self._human_intervening = True
            self._human_intervene_on_count = 0
            self._human_intervene_off_count = 0
            return True, {
                "future_err": 0.0,
                "lateral_err": 0.0,
                "dir_err_deg": 0.0,
                "raw_trigger": 1,
                "raw_release": 0,
            }
        if self.human_traj is None or len(self.human_traj) <= 1:
            self._human_intervening = False
            self._human_intervene_on_count = 0
            self._human_intervene_off_count = 0
            return False, {
                "future_err": 0.0,
                "lateral_err": 0.0,
                "dir_err_deg": 0.0,
                "raw_trigger": 0,
                "raw_release": 1,
            }

        pos = np.asarray(self.robot_pos, dtype=np.float32)
        robot_path = np.asarray(self.robot_path, dtype=np.float32)
        human_traj = np.asarray(self.human_traj, dtype=np.float32)
        k_r = self._nearest_path_index(robot_path, pos)
        k_h = self._nearest_path_index(human_traj, pos)

        w_local = int(self.human_intervention_local_window)
        r0 = max(0, k_r - w_local)
        r1 = min(len(robot_path) - 1, k_r + w_local)
        local_ref = robot_path[r0 : r1 + 1]
        lateral_err = self._point_to_polyline_distance(pos, local_ref)

        w_future = int(self.human_intervention_future_window)
        idx_r = np.clip(np.arange(k_r + 1, k_r + 1 + w_future), 0, len(robot_path) - 1)
        idx_h = np.clip(np.arange(k_h + 1, k_h + 1 + w_future), 0, len(human_traj) - 1)
        pr = robot_path[idx_r]
        ph = human_traj[idx_h]
        future_err = float(np.mean(np.linalg.norm(pr - ph, axis=1)))

        tr = self._tangent_at(robot_path, k_r, w_local)
        th = self._tangent_at(human_traj, k_h, w_local)
        ntr = float(np.linalg.norm(tr))
        nth = float(np.linalg.norm(th))
        if ntr > 1e-9 and nth > 1e-9:
            c = float(np.clip(np.dot(tr, th), -1.0, 1.0))
            dir_err_deg = float(np.degrees(np.arccos(c)))
        else:
            dir_err_deg = 0.0

        raw_trigger = bool(
            (future_err >= float(self.human_intervention_future_err_on))
            and (
                (lateral_err >= float(self.human_intervention_lateral_on))
                or (dir_err_deg >= float(self.human_intervention_angle_on_deg))
            )
        )
        raw_release = bool(
            (future_err <= float(self.human_intervention_future_err_off))
            and (lateral_err <= float(self.human_intervention_lateral_off))
            and (dir_err_deg <= float(self.human_intervention_angle_off_deg))
        )

        if raw_trigger:
            self._human_intervene_on_count += 1
            self._human_intervene_off_count = 0
        elif raw_release:
            self._human_intervene_off_count += 1
            self._human_intervene_on_count = 0
        else:
            self._human_intervene_on_count = 0
            self._human_intervene_off_count = 0

        if (not self._human_intervening) and (
            self._human_intervene_on_count >= int(self.human_intervention_on_steps)
        ):
            self._human_intervening = True
            self._human_intervene_on_count = 0
        if self._human_intervening and (
            self._human_intervene_off_count >= int(self.human_intervention_off_steps)
        ):
            self._human_intervening = False
            self._human_intervene_off_count = 0

        return bool(self._human_intervening), {
            "future_err": float(future_err),
            "lateral_err": float(lateral_err),
            "dir_err_deg": float(dir_err_deg),
            "raw_trigger": int(raw_trigger),
            "raw_release": int(raw_release),
        }

    def _get_human_involvement_signal(self):
        """Return (human_involved, metrics) according to configured mode."""
        if bool(self.human_involvement_gate_enabled):
            return self._estimate_human_intervention_proxy()
        # Training-style path: always involved, no proxy estimation.
        return True, {
            "future_err": 0.0,
            "lateral_err": 0.0,
            "dir_err_deg": 0.0,
            "raw_trigger": 1,
            "raw_release": 0,
        }

    def _update_intervention_buffer(self, human_involved):
        """Update gamma_h only when human intervention is active, else clear."""
        if not bool(human_involved):
            self.intervention_buffer = []
            self._intervention_last_pos = None
            self._intervention_travel_accum = 0.0
            return
        curr = self.robot_pos.copy()
        if len(self.intervention_buffer) == 0:
            self.intervention_buffer = [curr]
            self._intervention_last_pos = curr.copy()
            self._intervention_travel_accum = 0.0
            return

        # Sample by traveled arc-length (paper: every robot travels more than Delta d),
        # rather than chord distance to last buffered point.
        if self._intervention_last_pos is None:
            self._intervention_last_pos = curr.copy()
        ds = float(np.linalg.norm(curr - self._intervention_last_pos))
        self._intervention_last_pos = curr.copy()
        if ds > 0.0:
            self._intervention_travel_accum += ds

        if self._intervention_travel_accum >= float(self.res):
            self.intervention_buffer.append(curr)
            self._intervention_travel_accum = float(np.mod(self._intervention_travel_accum, float(self.res)))
            # Keep gamma_h length aligned with H_h as in Algorithm 1 settings.
            if len(self.intervention_buffer) > self.H_h:
                self.intervention_buffer = self.intervention_buffer[-self.H_h :]

    def _remove_dup_points(self, pts):
        pts = np.asarray(pts, dtype=np.float32)
        if len(pts) <= 1:
            return pts
        d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        keep = np.insert(d > 1e-4, 0, True)
        return pts[keep]

    def _segment_inflated_free(self, a, b):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        dist = float(np.linalg.norm(b - a))
        n = max(2, int(np.ceil(dist / max(0.5 * self.res, 1e-4))) + 1)
        ts = self._segment_ts_cache.get(n)
        if ts is None:
            ts = np.linspace(0.0, 1.0, n, dtype=np.float32)
            self._segment_ts_cache[n] = ts
        dx = float(b[0] - a[0])
        dy = float(b[1] - a[1])
        xs = a[0] + dx * ts
        ys = a[1] + dy * ts
        ix = np.rint((xs + self.half_map_size) / float(self.res)).astype(np.int32)
        iy = np.rint((ys + self.half_map_size) / float(self.res)).astype(np.int32)
        np.clip(ix, 0, self.grid_size - 1, out=ix)
        np.clip(iy, 0, self.grid_size - 1, out=iy)
        occ = self.inflated_map[ix, iy]
        return bool(np.all(occ == 0))

    def _path_inflated_free(self, path):
        p = np.asarray(path, dtype=np.float32)
        if len(p) <= 1:
            return True
        idx = self._world_to_grid_idx_batch(p)
        if np.any(self.inflated_map[idx[:, 0], idx[:, 1]] != 0):
            return False
        for i in range(len(p) - 1):
            if not self._segment_inflated_free(p[i], p[i + 1]):
                return False
        return True

    def _refresh_inflated_distance_map(self):
        free = (self.inflated_map == 0).astype(np.uint8)
        self.inflated_dist_map = ndimage.distance_transform_edt(free).astype(np.float32) * float(self.res)
        # Cache normalized clearance gradient field for vectorized smoothing.
        gx, gy = np.gradient(self.inflated_dist_map, float(self.res), edge_order=1)
        gn = np.sqrt(gx * gx + gy * gy).astype(np.float32)
        inv = 1.0 / np.maximum(gn, 1e-6)
        grad = np.stack((gx * inv, gy * inv), axis=-1).astype(np.float32)
        grad[gn < 1e-6] = 0.0
        self.inflated_grad_unit_map = grad

    def _clearance_inflated_at_world(self, pos):
        x, y = self._world_to_grid_idx(pos)
        return float(self.inflated_dist_map[x, y])

    def _clearance_inflated_grad_world(self, pos):
        x, y = self._world_to_grid_idx(pos)
        return np.asarray(self.inflated_grad_unit_map[x, y], dtype=np.float32)

    def _nearest_inflated_free_world(self, pos):
        cx, cy = self._world_to_grid_idx(pos)
        if self.inflated_map[cx, cy] == 0:
            return np.asarray(pos, dtype=np.float32)
        for rad in range(1, 12):
            x0, x1 = max(0, cx - rad), min(self.grid_size - 1, cx + rad)
            y0, y1 = max(0, cy - rad), min(self.grid_size - 1, cy + rad)
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    if self.inflated_map[x, y] == 0:
                        wx = (float(x) * self.res) - self.half_map_size
                        wy = (float(y) * self.res) - self.half_map_size
                        return np.asarray([wx, wy], dtype=np.float32)
        return np.asarray(pos, dtype=np.float32)

    def _resample_polyline(self, points, step):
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
            out.append(((1.0 - t) * pts[j] + t * pts[j + 1]).astype(np.float32))
        return self._remove_dup_points(np.asarray(out, dtype=np.float32))

    def _obstacle_uniformity_metrics(self, centers_world):
        pts = np.asarray(centers_world, dtype=np.float32)
        n = int(len(pts))
        if n <= 1:
            return {
                "nn_cv": 1.0,
                "grid_cv": 1.0,
                "clark_evans_r": 0.0,
            }

        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        dmat = dmat + np.eye(n, dtype=np.float32) * 1e9
        nn = np.min(dmat, axis=1)
        nn_mean = float(np.mean(nn))
        nn_std = float(np.std(nn))
        nn_cv = nn_std / max(nn_mean, 1e-6)

        # 3x3 occupancy counts CV.
        grid_cnt = np.zeros((3, 3), dtype=np.float32)
        cell_w = float(self.map_size) / 3.0
        for p in pts:
            ix = int(np.clip(np.floor((float(p[0]) + self.half_map_size) / cell_w), 0, 2))
            iy = int(np.clip(np.floor((float(p[1]) + self.half_map_size) / cell_w), 0, 2))
            grid_cnt[ix, iy] += 1.0
        gc = grid_cnt.reshape(-1)
        grid_cv = float(np.std(gc) / max(np.mean(gc), 1e-6))

        # Clark-Evans nearest-neighbor index.
        area = float(self.map_size * self.map_size)
        expected_nn = 0.5 * np.sqrt(area / float(max(n, 1)))
        clark = float(nn_mean / max(expected_nn, 1e-6))

        return {
            "nn_cv": float(nn_cv),
            "grid_cv": float(grid_cv),
            "clark_evans_r": float(clark),
        }

    def _smooth_robot_path(self, path, start_pos, goal_pos):
        arr = np.asarray(path, dtype=np.float32)
        if (not self.robot_path_smoothing) or len(arr) < 3:
            return arr
        arr = self._remove_dup_points(arr)
        if len(arr) < 3:
            return arr
        smooth_step = max(float(self.res) * float(self.robot_path_smooth_step_factor), 1e-3)
        sm = self._resample_polyline(arr, step=smooth_step)
        if len(sm) < 3:
            return arr
        if len(sm) > self.robot_path_smooth_max_points:
            stride = int(np.ceil(len(sm) / float(self.robot_path_smooth_max_points)))
            sm = sm[::max(1, stride)]
            if np.linalg.norm(sm[-1] - arr[-1]) > 1e-6:
                sm = np.vstack((sm, arr[-1][None, :])).astype(np.float32)
            sm = self._remove_dup_points(sm)
            if len(sm) < 3:
                return arr
        sm[0] = np.asarray(start_pos, dtype=np.float32)
        sm[-1] = np.asarray(goal_pos, dtype=np.float32)

        target_clear = float(0.10 + self.res)
        max_move = float(max(0.20 * self.res, 0.006))
        max_iter = max(1, int(self.robot_path_smooth_max_iter))
        check_interval = max(1, int(self.robot_path_smooth_collision_check_interval))
        early_eps = float(max(1e-6, self.robot_path_smooth_early_stop))
        patience = max(1, int(self.robot_path_smooth_patience))
        stable_rounds = 0

        for it in range(max_iter):
            nxt = sm.copy()
            mid = sm[1:-1]
            if len(mid) == 0:
                break
            smooth_term = (sm[:-2] + sm[2:] - 2.0 * mid).astype(np.float32)
            bend_term = (sm[:-2] - 2.0 * mid + sm[2:]).astype(np.float32)

            mid_idx = self._world_to_grid_idx_batch(mid)
            clear = self.inflated_dist_map[mid_idx[:, 0], mid_idx[:, 1]].astype(np.float32)
            grad = self.inflated_grad_unit_map[mid_idx[:, 0], mid_idx[:, 1]].astype(np.float32)
            push_scale = np.maximum(target_clear - clear, 0.0).astype(np.float32)
            obs_push = grad * push_scale[:, None]

            nxt_mid = (mid + 0.24 * smooth_term - 0.08 * bend_term + 0.16 * obs_push).astype(np.float32)
            nxt[1:-1] = nxt_mid
            nxt[0] = np.asarray(start_pos, dtype=np.float32)
            nxt[-1] = np.asarray(goal_pos, dtype=np.float32)

            delta = nxt - sm
            dn = np.linalg.norm(delta, axis=1)
            over = dn > max_move
            if np.any(over):
                scale = (max_move / (dn[over] + 1e-9)).astype(np.float32)
                delta[over] = delta[over] * scale[:, None]
            sm = (sm + delta).astype(np.float32)
            sm[0] = np.asarray(start_pos, dtype=np.float32)
            sm[-1] = np.asarray(goal_pos, dtype=np.float32)

            if ((it + 1) % check_interval) == 0:
                idx_mid = self._world_to_grid_idx_batch(sm[1:-1])
                occ = self.inflated_map[idx_mid[:, 0], idx_mid[:, 1]] != 0
                if np.any(occ):
                    bad = np.where(occ)[0]
                    for j in bad.tolist():
                        i = int(j + 1)
                        sm[i] = self._nearest_inflated_free_world(sm[i])

            max_dn = float(np.max(dn[1:-1])) if len(dn) > 2 else float(np.max(dn))
            if max_dn < early_eps:
                stable_rounds += 1
                if stable_rounds >= patience:
                    break
            else:
                stable_rounds = 0

        sm = self._resample_polyline(sm, step=smooth_step)
        sm[0] = np.asarray(start_pos, dtype=np.float32)
        sm[-1] = np.asarray(goal_pos, dtype=np.float32)
        if len(sm) < 2:
            return arr
        if not self._path_inflated_free(sm):
            return arr
        return np.asarray(sm, dtype=np.float32)

    def _smooth_two_stage_robot_path(self, path1, path2, start_pos, subgoal_pos, goal_pos):
        p1_raw = np.asarray(path1, dtype=np.float32)
        p2_raw = np.asarray(path2, dtype=np.float32)
        sg = np.asarray(subgoal_pos, dtype=np.float32)

        if len(p1_raw) == 0 or len(p2_raw) == 0:
            merged_raw = np.vstack((p1_raw, p2_raw[1:])) if len(p2_raw) > 0 else p1_raw
            return np.asarray(merged_raw, dtype=np.float32)

        p1 = self._smooth_robot_path(p1_raw, start_pos, sg)
        p2 = self._smooth_robot_path(p2_raw, sg, goal_pos)

        if len(p1) == 0 or len(p2) == 0:
            merged_raw = np.vstack((p1_raw, p2_raw[1:]))
            return np.asarray(merged_raw, dtype=np.float32)

        if np.linalg.norm(p1[-1] - p2[0]) <= 1e-4:
            merged = np.vstack((p1, p2[1:]))
        else:
            merged = np.vstack((p1, p2))
        merged = self._remove_dup_points(merged)

        if len(merged) < 2:
            merged_raw = np.vstack((p1_raw, p2_raw[1:]))
            return np.asarray(merged_raw, dtype=np.float32)
        if not self._path_inflated_free(merged):
            merged_raw = np.vstack((p1_raw, p2_raw[1:]))
            return np.asarray(merged_raw, dtype=np.float32)
        return np.asarray(merged, dtype=np.float32)

    def _sample_paper_circle_obstacles(self, obstacle_target):
        # Paper-oriented map generation: random non-overlapping circular obstacles.
        # No cell quotas / uniformity objective shaping.
        radii = np.random.uniform(
            float(self.config.get("paper_circle_radius_min_m", 0.22)),
            float(self.config.get("paper_circle_radius_max_m", 0.52)),
            size=(int(obstacle_target),),
        ).astype(np.float32)
        radii = np.sort(radii)[::-1]
        min_gap = float(self.config.get("paper_circle_min_gap_m", 0.0))
        edge_margin = float(self.config.get("paper_edge_margin_m", 0.10))
        max_tries = int(max(200, self.config.get("paper_circle_max_tries", 2400)))

        circles = []
        centers = []
        for r_m in radii.tolist():
            placed = False
            for _ in range(max_tries):
                low = -self.half_map_size + edge_margin + float(r_m)
                high = self.half_map_size - edge_margin - float(r_m)
                if high <= low:
                    break
                wx = float(np.random.uniform(low, high))
                wy = float(np.random.uniform(low, high))
                p = np.asarray([wx, wy], dtype=np.float32)
                if len(centers) > 0:
                    c_arr = np.asarray(centers, dtype=np.float32)
                    d_center = np.linalg.norm(c_arr - p[None, :], axis=1)
                    other_r = np.asarray([c[2] for c in circles], dtype=np.float32)
                    clearance = d_center - (other_r + float(r_m))
                    if float(np.min(clearance)) < float(min_gap):
                        continue
                gx, gy = self._world_to_grid_idx(np.asarray([wx, wy], dtype=np.float32))
                r_cells = max(2, int(np.rint(float(r_m) / float(self.res))))
                circles.append((wx, wy, float(r_m), int(gx), int(gy), int(r_cells)))
                centers.append((wx, wy))
                placed = True
                break
            if not placed:
                return None
        return circles

    def _generate_obstacles_paper_strict(self, target_map, target_count=None):
        yy, xx = np.ogrid[:self.grid_size, :self.grid_size]
        if target_count is None:
            low = int(max(1, self.obstacle_count_min))
            high = int(max(low, self.obstacle_count_max))
            obstacle_target = int(np.random.randint(low, high + 1))
        else:
            low = int(max(1, self.obstacle_count_min))
            high = int(max(low, self.obstacle_count_max))
            obstacle_target = int(np.clip(int(target_count), low, high))

        circles = None
        max_rounds = int(max(8, self.config.get("paper_circle_global_resample_rounds", 40)))
        for _ in range(max_rounds):
            circles = self._sample_paper_circle_obstacles(obstacle_target)
            if circles is not None and len(circles) == obstacle_target:
                break
        if circles is None or len(circles) == 0:
            raise RuntimeError("Strict paper obstacle sampling failed to place non-overlapping circles.")

        for _, _, _, cx, cy, r in circles:
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= (r ** 2)
            target_map[mask] = 1
        self.last_generated_circles = [(int(cx), int(cy), int(r)) for _, _, _, cx, cy, r in circles]

    def _generate_obstacles(self, target_map, target_count=None):
        if self.paper_strict_mapgen:
            retries = int(max(1, self.config.get("paper_obstacle_retry", 6)))
            for _ in range(retries):
                target_map.fill(0)
                try:
                    self._generate_obstacles_paper_strict(target_map, target_count=target_count)
                    return
                except RuntimeError:
                    continue
            raise RuntimeError("Paper obstacle generation failed after retries.")
        yy, xx = np.ogrid[:self.grid_size, :self.grid_size]
        if target_count is None:
            low = max(14, int(self.obstacle_count_min))
            high = min(16, int(self.obstacle_count_max))
            if high < low:
                high = low
            obstacle_target = int(np.random.randint(low, high + 1))
        else:
            obstacle_target = int(np.clip(int(target_count), 14, 16))
        obstacle_target = int(np.clip(obstacle_target, 14, 16))

        # Minimum obstacle diameter raised to 0.55m (radius 0.275m) as requested.
        small_min, small_max = 0.275, 0.35
        med_min, med_max = 0.40, 0.55
        large_min, large_max = 0.65, 0.85

        # Two-stage generation:
        # 1) place around 2/3 larger obstacles with the original cell-aware strategy;
        # 2) inject small obstacles into large gaps.
        big_target = max(1, int(np.rint(float(obstacle_target) * (2.0 / 3.0))))
        small_target = int(max(0, obstacle_target - big_target))
        # Keep about 3 minimum-diameter (0.55m) obstacles per map.
        small55_target = int(min(3, small_target))
        small_other_target = int(max(0, small_target - small55_target))

        def _world_to_grid_float(wx, wy):
            idx = np.rint(
                (np.asarray([wx, wy], dtype=np.float32) + self.half_map_size) / float(self.res)
            ).astype(np.int32)
            idx = np.clip(idx, 0, self.grid_size - 1)
            return int(idx[0]), int(idx[1])

        def _is_near_start_goal(wx, wy, r_m):
            p = np.asarray([wx, wy], dtype=np.float32)
            d_s = float(np.linalg.norm(p - self.start_pos_template))
            d_g = float(np.linalg.norm(p - self.goal_pos_template))
            keepout = 0.82 + float(r_m)
            return (d_s < keepout) or (d_g < keepout)

        def _gen_radii():
            if big_target <= 2:
                n_large = int(big_target)
            else:
                n_large = int(np.clip(int(np.rint(0.34 * float(big_target))), 3, max(3, big_target - 1)))
                n_large = int(min(n_large, big_target))
            n_med = int(max(0, big_target - n_large))

            big_radii = (
                [float(np.random.uniform(large_min, large_max)) for _ in range(n_large)]
                + [float(np.random.uniform(med_min, med_max)) for _ in range(n_med)]
            )
            # Force about three tiny circles near 0.55m diameter.
            small_core = [float(np.random.uniform(0.275, 0.285)) for _ in range(small55_target)]
            small_other = [float(np.random.uniform(small_min, small_max)) for _ in range(small_other_target)]

            radii = list(big_radii) + list(small_core) + list(small_other)
            target_ratio = float(np.random.uniform(0.145, 0.149))
            desired_area = target_ratio * (self.map_size * self.map_size)
            cur_area = float(np.sum(np.pi * (np.asarray(radii, dtype=np.float32) ** 2)))
            if cur_area > 1e-6:
                scale = float(np.sqrt(desired_area / cur_area))
                scaled_big = []
                for i, rv in enumerate(big_radii):
                    if i < n_large:
                        scaled_big.append(float(np.clip(rv * scale, large_min, large_max)))
                    else:
                        scaled_big.append(float(np.clip(rv * scale, med_min, med_max)))
                # Keep the 0.55m-ish small obstacles close to lower bound.
                scaled_small_core = [float(np.clip(rv, 0.275, 0.29)) for rv in small_core]
                scaled_small_other = [float(np.clip(rv * scale, small_min, small_max)) for rv in small_other]
                big_radii = scaled_big
                small_core = scaled_small_core
                small_other = scaled_small_other
            return (
                sorted([float(r) for r in big_radii], reverse=True),
                sorted([float(r) for r in (small_core + small_other)], reverse=True),
            )

        def _cell_quota():
            q = np.ones((9,), dtype=np.int32)
            extra = int(max(0, big_target - 9))
            if extra > 0:
                cells = np.random.permutation(9).astype(np.int32)
                for cid in cells[:extra]:
                    q[int(cid)] += 1
            return q

        def _build_candidate():
            big_radii, small_radii = _gen_radii()
            quota = _cell_quota()
            cell_span = float(self.map_size) / 3.0
            edge_margin = float(np.random.uniform(0.10, 0.16))
            edge_clear_min = float(np.random.uniform(0.12, 0.22))
            min_gap_base = float(np.random.uniform(0.38, 0.52))
            cell_inset = float(np.random.uniform(0.03, 0.08))

            cell_slots = []
            for cid, cnum in enumerate(quota.tolist()):
                cell_slots.extend([int(cid)] * int(cnum))
            if len(cell_slots) < len(big_radii):
                cell_slots.extend([int(x) for x in np.random.choice(np.arange(9), size=len(big_radii) - len(cell_slots), replace=True)])
            cell_slots = np.asarray(cell_slots[: len(big_radii)], dtype=np.int32)
            np.random.shuffle(cell_slots)

            circles = []  # [(wx, wy, r_m, cx, cy, r_cells)]
            centers = []
            for i, r_m in enumerate(big_radii):
                pref_cell = int(cell_slots[i])
                all_cells = [int(c) for c in np.random.permutation(9).tolist() if int(c) != pref_cell]
                cand_cells = [pref_cell] + all_cells[:3]
                placed = False

                for relax in (1.00, 0.85, 0.70, 0.55):
                    min_gap = float(min_gap_base * relax)
                    for cid in cand_cells:
                        cx0 = (cid // 3) * cell_span - self.half_map_size
                        cx1 = cx0 + cell_span
                        cy0 = (cid % 3) * cell_span - self.half_map_size
                        cy1 = cy0 + cell_span
                        x_lo = max(cx0 + cell_inset + r_m, -self.half_map_size + edge_margin + r_m)
                        x_hi = min(cx1 - cell_inset - r_m, self.half_map_size - edge_margin - r_m)
                        y_lo = max(cy0 + cell_inset + r_m, -self.half_map_size + edge_margin + r_m)
                        y_hi = min(cy1 - cell_inset - r_m, self.half_map_size - edge_margin - r_m)
                        if x_hi <= x_lo or y_hi <= y_lo:
                            continue

                        for _ in range(28):
                            wx = float(np.random.uniform(x_lo, x_hi))
                            wy = float(np.random.uniform(y_lo, y_hi))
                            if _is_near_start_goal(wx, wy, r_m):
                                continue

                            edge_clear = min(
                                self.half_map_size - abs(wx) - r_m,
                                self.half_map_size - abs(wy) - r_m,
                            )
                            if edge_clear < edge_clear_min:
                                continue

                            if len(centers) > 0:
                                center_arr = np.asarray(centers, dtype=np.float32)
                                dif = center_arr - np.asarray([wx, wy], dtype=np.float32)[None, :]
                                d_center = np.linalg.norm(dif, axis=1)
                                other_r = np.asarray([c[2] for c in circles], dtype=np.float32)
                                clear = d_center - (other_r + float(r_m))
                                if float(np.min(clear)) < min_gap:
                                    continue
                            gx, gy = _world_to_grid_float(wx, wy)
                            r_cells = max(3, int(np.rint(float(r_m) / self.res)))
                            circles.append((wx, wy, float(r_m), int(gx), int(gy), int(r_cells)))
                            centers.append((wx, wy))
                            placed = True
                            break
                        if placed:
                            break
                    if placed:
                        break

                if not placed:
                    # Loosen constraints globally to avoid expensive retries.
                    for relax in (0.40, 0.25, 0.12):
                        min_gap = float(min_gap_base * relax)
                        for _ in range(80):
                            wx = float(
                                np.random.uniform(
                                    -self.half_map_size + edge_margin + r_m,
                                    self.half_map_size - edge_margin - r_m,
                                )
                            )
                            wy = float(
                                np.random.uniform(
                                    -self.half_map_size + edge_margin + r_m,
                                    self.half_map_size - edge_margin - r_m,
                                )
                            )
                            if _is_near_start_goal(wx, wy, r_m):
                                continue
                            if len(centers) > 0:
                                center_arr = np.asarray(centers, dtype=np.float32)
                                dif = center_arr - np.asarray([wx, wy], dtype=np.float32)[None, :]
                                d_center = np.linalg.norm(dif, axis=1)
                                other_r = np.asarray([c[2] for c in circles], dtype=np.float32)
                                clear = d_center - (other_r + float(r_m))
                                if float(np.min(clear)) < min_gap:
                                    continue
                            gx, gy = _world_to_grid_float(wx, wy)
                            r_cells = max(3, int(np.rint(float(r_m) / self.res)))
                            circles.append((wx, wy, float(r_m), int(gx), int(gy), int(r_cells)))
                            centers.append((wx, wy))
                            placed = True
                            break
                        if placed:
                            break
                    if not placed:
                        return None

            # Stage-2: push small circles into current largest free gaps.
            for r_m in small_radii:
                placed = False
                best = None
                best_gap = -1e9
                for _ in range(260):
                    wx = float(
                        np.random.uniform(
                            -self.half_map_size + edge_margin + r_m,
                            self.half_map_size - edge_margin - r_m,
                        )
                    )
                    wy = float(
                        np.random.uniform(
                            -self.half_map_size + edge_margin + r_m,
                            self.half_map_size - edge_margin - r_m,
                        )
                    )
                    if _is_near_start_goal(wx, wy, r_m):
                        continue
                    edge_clear = min(
                        self.half_map_size - abs(wx) - r_m,
                        self.half_map_size - abs(wy) - r_m,
                    )
                    if edge_clear < (0.55 * edge_clear_min):
                        continue
                    if len(centers) > 0:
                        center_arr = np.asarray(centers, dtype=np.float32)
                        dif = center_arr - np.asarray([wx, wy], dtype=np.float32)[None, :]
                        d_center = np.linalg.norm(dif, axis=1)
                        other_r = np.asarray([c[2] for c in circles], dtype=np.float32)
                        clear = d_center - (other_r + float(r_m))
                        min_clear = float(np.min(clear))
                        if min_clear < 0.06:
                            continue
                        gap_score = float(min(edge_clear, min_clear))
                    else:
                        gap_score = float(edge_clear)
                    if gap_score > best_gap:
                        best_gap = gap_score
                        best = (wx, wy)

                if best is None:
                    # Relaxed fallback to preserve feasibility.
                    for _ in range(200):
                        wx = float(
                            np.random.uniform(
                                -self.half_map_size + edge_margin + r_m,
                                self.half_map_size - edge_margin - r_m,
                            )
                        )
                        wy = float(
                            np.random.uniform(
                                -self.half_map_size + edge_margin + r_m,
                                self.half_map_size - edge_margin - r_m,
                            )
                        )
                        if _is_near_start_goal(wx, wy, r_m):
                            continue
                        if len(centers) > 0:
                            center_arr = np.asarray(centers, dtype=np.float32)
                            dif = center_arr - np.asarray([wx, wy], dtype=np.float32)[None, :]
                            d_center = np.linalg.norm(dif, axis=1)
                            other_r = np.asarray([c[2] for c in circles], dtype=np.float32)
                            clear = d_center - (other_r + float(r_m))
                            if float(np.min(clear)) < 0.02:
                                continue
                        best = (wx, wy)
                        break

                if best is None:
                    return None
                wx, wy = float(best[0]), float(best[1])
                gx, gy = _world_to_grid_float(wx, wy)
                r_cells = max(3, int(np.rint(float(r_m) / self.res)))
                circles.append((wx, wy, float(r_m), int(gx), int(gy), int(r_cells)))
                centers.append((wx, wy))

            return circles

        best_circles = None
        best_score = -1e9
        nn_cv_thr = float(self.config.get("obstacle_nn_cv_target", 0.18))
        grid_cv_thr = float(self.config.get("obstacle_grid_cv_target", 0.50))
        clark_thr = float(self.config.get("obstacle_clark_target", 1.30))
        for _ in range(5):
            circles = _build_candidate()
            if circles is None or len(circles) < obstacle_target:
                continue
            centers = [(c[0], c[1]) for c in circles]
            m = self._obstacle_uniformity_metrics(centers)
            score = (
                -2.8 * float(m["nn_cv"])
                -1.6 * float(m["grid_cv"])
                +1.9 * float(m["clark_evans_r"])
            )
            if score > best_score:
                best_score = score
                best_circles = circles
            if (
                float(m["nn_cv"]) <= nn_cv_thr
                and float(m["grid_cv"]) <= grid_cv_thr
                and float(m["clark_evans_r"]) >= clark_thr
            ):
                best_circles = circles
                break

        circles = best_circles if best_circles is not None else []
        if len(circles) == 0:
            # emergency fallback, should rarely trigger
            for _ in range(obstacle_target):
                r_m = float(np.random.uniform(small_min, med_max))
                wx = float(np.random.uniform(-self.half_map_size + 0.8, self.half_map_size - 0.8))
                wy = float(np.random.uniform(-self.half_map_size + 0.8, self.half_map_size - 0.8))
                gx, gy = _world_to_grid_float(wx, wy)
                r_cells = max(3, int(np.rint(float(r_m) / self.res)))
                circles.append((wx, wy, r_m, gx, gy, r_cells))

        for _, _, _, cx, cy, r in circles:
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= (r ** 2)
            target_map[mask] = 1
        self.last_generated_circles = [(int(cx), int(cy), int(r)) for _, _, _, cx, cy, r in circles]

    def step(self, action_d, h, r, return_state=True, compute_full_info=True):
        self.step_idx += 1
        # Defense-in-depth: enforce valid continuous action range at execution.
        h = float(np.clip(h, 0.5, 5.0))
        r = float(np.clip(r, 0.1, 3.5))
        phi = np.arctan(r / (h + 1e-6))
        domain_valid = True
        entered_invalid_block = False
        human_involved_pre, intv_metrics_pre = self._get_human_involvement_signal()
        self._update_intervention_buffer(human_involved_pre)
        self._last_intervention_metrics = dict(intv_metrics_pre)
        can_replan = len(self.intervention_buffer) >= self.H_h
        action_exec = int(action_d) if can_replan else 0
        halt_motion = bool(self.blocked_by_invalid_domain)
        r_replan_value_penalty = 0.0
        replan_path_delta_head = 0.0
        replan_adjacent = 0
        pre_replan_path = None
        if (
            int(action_exec) == 1
            and bool(self.low_value_replan_penalty_enabled)
            and (self.robot_path is not None)
            and (len(self.robot_path) > 0)
        ):
            pre_replan_path = np.asarray(self.robot_path, dtype=np.float32).copy()
        
        # 1. Path Replanning (Algorithm 1)
        if action_exec == 1:
            intention = get_intention_domain(self.intervention_buffer, h, r)
            if intention is not None:
                new_plan = replan_path(
                    self.inflated_map,
                    self.robot_pos,
                    self.goal_pos,
                    intention,
                    self.res,
                    sample_count=self.replan_sample_count,
                    max_astar_candidates=self.replan_max_astar_candidates,
                    astar_max_iter=self.replan_astar_max_iter,
                    enforce_first_segment_inside=self.enforce_first_segment_inside,
                    return_segments=True,
                )
                if new_plan is not None:
                    if isinstance(new_plan, dict):
                        new_path = new_plan.get("path", None)
                        path1 = new_plan.get("path1", None)
                        path2 = new_plan.get("path2", None)
                        subgoal = new_plan.get("subgoal", None)
                    else:
                        new_path = new_plan
                        path1, path2, subgoal = None, None, None

                    if new_path is not None and len(new_path) > 0:
                        if (
                            path1 is not None
                            and path2 is not None
                            and subgoal is not None
                            and len(path1) > 1
                            and len(path2) > 1
                        ):
                            new_path = self._smooth_two_stage_robot_path(
                                path1,
                                path2,
                                self.robot_pos,
                                subgoal,
                                self.goal_pos,
                            )
                        else:
                            new_path = self._smooth_robot_path(
                                new_path,
                                self.robot_pos,
                                self.goal_pos,
                            )
                        self.robot_path = new_path
                        if bool(self.low_value_replan_penalty_enabled) and (pre_replan_path is not None):
                            old_arr = np.asarray(pre_replan_path, dtype=np.float32)
                            new_arr = np.asarray(new_path, dtype=np.float32)
                            n_head = int(max(1, self.low_value_replan_head_points))
                            n_cmp = int(min(n_head, len(old_arr), len(new_arr)))
                            if n_cmp > 0:
                                replan_path_delta_head = float(
                                    np.linalg.norm(
                                        old_arr[:n_cmp, :2] - new_arr[:n_cmp, :2], axis=1
                                    ).mean()
                                )
                                step_gap = int(self.step_idx - int(self._last_success_replan_step))
                                replan_adjacent = int(
                                    step_gap <= int(self.low_value_replan_adjacent_gap_steps)
                                )
                                if (
                                    int(replan_adjacent) == 1
                                    and replan_path_delta_head <= float(self.low_value_replan_d0)
                                ):
                                    scale = 1.0 - (
                                        replan_path_delta_head / max(1e-6, float(self.low_value_replan_d0))
                                    )
                                    scale = float(np.clip(scale, 0.0, 1.0))
                                    r_replan_value_penalty = -(
                                        float(self.low_value_replan_alpha_base)
                                        + float(self.low_value_replan_alpha_extra) * scale
                                    )
                        self._last_success_replan_step = int(self.step_idx)
                    self.blocked_by_invalid_domain = False
                    halt_motion = False
                else:
                    entered_invalid_block = not bool(self.blocked_by_invalid_domain)
                    domain_valid = False
                    halt_motion = True
                    self.blocked_by_invalid_domain = True
            else:
                entered_invalid_block = not bool(self.blocked_by_invalid_domain)
                domain_valid = False
                halt_motion = True
                self.blocked_by_invalid_domain = True

        # 2. Execute Motion
        if not halt_motion:
            if self.follow_human_traj_motion and len(self.human_traj) > 0:
                # During training with generated trajectories, the robot follows
                # the generated human-like trajectory as in the paper.
                idx = int(np.clip(self.human_follow_idx, 0, len(self.human_traj) - 1))
                target_pt = np.asarray(self.human_traj[idx], dtype=np.float32)
                dist_to_pt = np.linalg.norm(target_pt - self.robot_pos)
                while dist_to_pt < self.control_step_m and idx < (len(self.human_traj) - 1):
                    idx += 1
                    target_pt = np.asarray(self.human_traj[idx], dtype=np.float32)
                    dist_to_pt = np.linalg.norm(target_pt - self.robot_pos)
                self.human_follow_idx = idx
                if dist_to_pt > 1e-3:
                    move_dist = min(self.control_step_m, dist_to_pt)
                    self.robot_pos = self.robot_pos + (target_pt - self.robot_pos) * (move_dist / dist_to_pt)
            elif len(self.robot_path) > 0:
                target_pt = self.robot_path[0]
                dist_to_pt = np.linalg.norm(target_pt - self.robot_pos)

                # 如果离当前路径点太近，就删掉它，看下一个点
                while dist_to_pt < self.control_step_m and len(self.robot_path) > 1:
                    self.robot_path = self.robot_path[1:]
                    target_pt = self.robot_path[0]
                    dist_to_pt = np.linalg.norm(target_pt - self.robot_pos)

                # 向目标点匀速移动 0.2 米
                dir_vec = target_pt - self.robot_pos
                if dist_to_pt > 1e-3:
                    # 确保不会走过头（步长与剩余距离取最小值）
                    move_dist = min(self.control_step_m, dist_to_pt)
                    self.robot_pos = self.robot_pos + (dir_vec / dist_to_pt) * move_dist

        # Keep robot inside map bounds to avoid invalid egocentric crop.
        low = -self.half_map_size + self.res
        high = self.half_map_size - self.res
        self.robot_pos = np.clip(self.robot_pos, low, high)

        self.robot_history.append(self.robot_pos.copy())
        
        # 模拟人类进度
        if self.follow_human_traj_motion:
            h_idx = min(self.human_follow_idx, len(self.human_traj) - 1)
        else:
            h_idx = min(self.step_idx, len(self.human_traj)-1)
        human_ref = self.human_traj[h_idx]
        self.human_history.append(human_ref)
        human_involved_post, intv_metrics_post = self._get_human_involvement_signal()
        self._update_intervention_buffer(human_involved_post)
        self._last_intervention_metrics = dict(intv_metrics_post)
        
        # 3. Compute Reward
        if compute_full_info:
            reward, info = self._compute_reward(
                domain_valid,
                phi,
                action_exec,
                suppress_task_reward=halt_motion,
                suppress_reg_reward=halt_motion,
                entered_invalid_block=entered_invalid_block,
            )
        else:
            reward, info = self._compute_reward_light(
                domain_valid,
                phi,
                action_exec,
                suppress_reg_reward=halt_motion,
                entered_invalid_block=entered_invalid_block,
            )
        if float(r_replan_value_penalty) != 0.0:
            reward = float(
                np.nan_to_num(
                    reward + float(r_replan_value_penalty),
                    nan=0.0,
                    posinf=50.0,
                    neginf=-50.0,
                )
            )
        info["r_replan_value_penalty"] = float(r_replan_value_penalty)
        info["replan_path_delta_head"] = float(replan_path_delta_head)
        info["replan_adjacent"] = int(replan_adjacent)
        info["triggered"] = int(action_exec == 1)
        info["invalid_trigger"] = int((action_exec == 1) and (not domain_valid))
        info["can_replan"] = int(can_replan)
        info["blocked"] = int(halt_motion)
        info["human_involved"] = int(human_involved_post)
        info["intervention_future_err"] = float(intv_metrics_post.get("future_err", 0.0))
        info["intervention_lateral_err"] = float(intv_metrics_post.get("lateral_err", 0.0))
        info["intervention_dir_err_deg"] = float(intv_metrics_post.get("dir_err_deg", 0.0))
        info["intervention_raw_trigger"] = int(intv_metrics_post.get("raw_trigger", 0))
        info["intervention_raw_release"] = int(intv_metrics_post.get("raw_release", 0))
        info["buffer_len"] = int(len(self.intervention_buffer))
        self.prev_action = action_exec
        
        done = np.linalg.norm(self.robot_pos - self.goal_pos) < 0.5 or self.step_idx >= self.max_episode_steps

        if return_state:
            state_map, state_vec = self._get_state()
        else:
            state_map, state_vec = None, None

        return state_map, state_vec, reward, done, info

    def rollout_decision(
        self,
        action_d,
        h,
        r,
        decision_interval,
        light_inner_reward=False,
        return_state=True,
        max_inner_steps=None,
    ):
        """
        Execute one high-level decision over multiple env steps and aggregate
        decision-scale reward/info with the same semantics used in training.
        """
        total_inner = int(decision_interval)
        if max_inner_steps is not None:
            total_inner = min(total_inner, int(max_inner_steps))
        total_inner = max(0, total_inner)
        # Paper-style local eMED at decision boundary (before executing action).
        decision_emed_paper = float(self._compute_emed_paper_local())

        decision_reward = 0.0
        done = False
        decision_info = {}
        next_map = None
        next_vec = None
        steps_taken = 0

        if total_inner == 0:
            if bool(return_state):
                next_map, next_vec = self._get_state()
            decision_info = {"eMED_paper": float(decision_emed_paper)}
            return (
                next_map,
                next_vec,
                float(decision_reward),
                bool(done),
                decision_info,
                self.robot_pos.copy(),
                int(steps_taken),
            )

        first_info = {}
        terminal_r_term = 0.0
        decision_term_goal = 0.0
        decision_term_invalid = 0.0

        for inner_t in range(total_inner):
            step_action_d = int(action_d) if inner_t == 0 else 0
            need_state = bool(return_state and (inner_t == (total_inner - 1)))
            need_full_info = bool((inner_t == 0) or (not bool(light_inner_reward)))
            next_map, next_vec, _, done, info = self.step(
                step_action_d,
                float(h),
                float(r),
                return_state=need_state,
                compute_full_info=need_full_info,
            )
            if inner_t == 0:
                first_info = dict(info)
            cur_r_term = float(info.get("r_term", 0.0))
            if abs(cur_r_term) > 1e-9:
                terminal_r_term = cur_r_term
            decision_term_goal = max(
                decision_term_goal,
                float(info.get("term_goal", 1.0 if cur_r_term > 0.5 else 0.0)),
            )
            decision_term_invalid = max(
                decision_term_invalid,
                float(info.get("term_invalid", 1.0 if cur_r_term < -0.5 else 0.0)),
            )
            steps_taken += 1
            if done:
                next_map, next_vec = self.reset()
                break

        if steps_taken > 0:
            decision_info = dict(first_info) if first_info else {}
            decision_info["eMED_paper"] = float(decision_emed_paper)
            r_term_first = float(decision_info.get("r_term", 0.0))
            if abs(float(terminal_r_term)) > 1e-9:
                decision_info["r_term"] = float(terminal_r_term)
            else:
                decision_info["r_term"] = r_term_first
            decision_info["term_goal_rate"] = float(decision_term_goal)
            decision_info["term_invalid_rate"] = float(decision_term_invalid)

            w1 = float(self.rew_cfg.get("w1", 1.0))
            w2 = float(self.rew_cfg.get("w2", 1.0))
            r_task_dec = float(decision_info.get("r_task", 0.0))
            r_reg_dec = float(decision_info.get("r_reg", 0.0))
            r_term_dec = float(decision_info.get("r_term", 0.0))
            r_replan_pen_dec = float(decision_info.get("r_replan_value_penalty", 0.0))
            decision_reward = (w1 * r_task_dec) + (w2 * r_term_dec) + r_reg_dec + r_replan_pen_dec
            decision_reward = float(np.nan_to_num(decision_reward, nan=0.0, posinf=50.0, neginf=-50.0))
        elif bool(return_state):
            next_map, next_vec = self._get_state()

        return (
            next_map,
            next_vec,
            float(decision_reward),
            bool(done),
            decision_info,
            self.robot_pos.copy(),
            int(steps_taken),
        )

    def _compute_reward_light(
        self,
        domain_valid,
        phi,
        action_d,
        suppress_reg_reward=False,
        entered_invalid_block=False,
    ):
        # Lightweight path used for non-decision inner steps:
        # keep terminal/event semantics while skipping expensive MED/task term.
        dist_goal = np.linalg.norm(self.robot_pos - self.goal_pos)
        if dist_goal < 0.5:
            r_term = 1.0
        elif int(action_d) == 1 and (not bool(domain_valid)):
            # Penalize every invalid replanning trigger (event each attempt).
            r_term = -1.0
        else:
            r_term = 0.0

        r_task = 0.0
        med = 0.0
        if bool(suppress_reg_reward):
            r_reg = 0.0
        elif int(action_d) == 1:
            phi_norm = np.clip(phi / (np.pi / 2.0), 0, 0.9)
            denom = np.clip(1 - phi_norm, 1e-3, 1.0)
            r_reg = self.rew_cfg["beta"] * (np.log(denom) / denom)
            r_reg = max(r_reg, -self.rew_cfg["w2"])
        else:
            r_reg = 0.0

        R = self.rew_cfg["w1"] * r_task + self.rew_cfg["w2"] * r_term + r_reg
        R = float(np.nan_to_num(R, nan=0.0, posinf=50.0, neginf=-50.0))
        return R, {
            "r_task": 0.0,
            "r_reg": float(r_reg),
            "r_term": float(r_term),
            "term_goal": int(r_term > 0.5),
            "term_invalid": int(r_term < -0.5),
            "MED": 0.0,
            "angle": float(np.degrees(phi * 2)),
        }

    def _compute_reward(
        self,
        domain_valid,
        phi,
        action_d,
        suppress_task_reward=False,
        suppress_reg_reward=False,
        entered_invalid_block=False,
    ):
        # 1. Terminal
        dist_goal = np.linalg.norm(self.robot_pos - self.goal_pos)
        if dist_goal < 0.5:
            r_term = 1.0
        elif int(action_d) == 1 and (not bool(domain_valid)):
            # Paper Eq.(9): invalid intention domain yields terminal penalty.
            r_term = -1.0
        else:
            r_term = 0.0
            
        # 2. Task Reward Eq(8): 比较当前点之后 H_r 个期望轨迹点
        if len(self.robot_path) == 0 or len(self.human_traj) == 0:
            r_task = 0.0
            med = 0.0
        else:
            lambda_val = self.rew_cfg["lambda_val"]
            j_idx = np.arange(1, self.H_r + 1)
            weights = lambda_val ** (j_idx - 1)
            weights /= np.sum(weights)

            robot_path = np.asarray(self.robot_path)
            human_traj = np.asarray(self.human_traj)
            k_r = int(np.argmin(np.linalg.norm(robot_path - self.robot_pos, axis=1)))
            k_h = int(np.argmin(np.linalg.norm(human_traj - self.robot_pos, axis=1)))
            idx_r = np.clip(np.arange(k_r + 1, k_r + 1 + self.H_r), 0, len(robot_path) - 1)
            idx_h = np.clip(np.arange(k_h + 1, k_h + 1 + self.H_r), 0, len(human_traj) - 1)
            pr = robot_path[idx_r]
            ph = human_traj[idx_h]

            dists = np.linalg.norm(pr - ph, axis=1)
            if np.isnan(dists).any():
                dists = np.zeros_like(dists)
            dists = np.clip(dists, 0, 10.0)

            # Task term uses exponential of Euclidean distance.
            e_j = np.exp(-self.rew_cfg["eta"] * dists)
            r_task_raw = float(np.sum(weights * e_j))
            r_task = 0.0 if bool(suppress_task_reward) else r_task_raw
            med = float(np.mean(dists))
        # 3. Regularization Eq(10)
        if bool(suppress_reg_reward):
            r_reg = 0.0
        elif int(action_d) == 1:
            phi_norm = np.clip(phi / (np.pi / 2.0), 0, 0.9)
            denom = np.clip(1 - phi_norm, 1e-3, 1.0)
            r_reg = self.rew_cfg["beta"] * (np.log(denom) / denom)
            r_reg = max(r_reg, -self.rew_cfg["w2"])
        else:
            r_reg = 0.0
        # Eq(7)
        R = self.rew_cfg["w1"] * r_task + self.rew_cfg["w2"] * r_term + r_reg
        
        # 评估指标
 
        med = np.clip(med, 0, 10.0)
        R = float(np.nan_to_num(R, nan=0.0, posinf=50.0, neginf=-50.0))
        med = float(np.nan_to_num(med, nan=0.0, posinf=10.0, neginf=0.0))
        return R, {
            "r_task": float(r_task),
            "r_reg": float(r_reg),
            "r_term": float(r_term),
            "term_goal": int(r_term > 0.5),
            "term_invalid": int(r_term < -0.5),
            "MED": med,
            "angle": float(np.degrees(phi * 2)),
        }

    def _compute_emed_paper_local(self):
        """
        Eq.(8)-style local eMED metric at current robot position:
        nearest-point alignment on (tau_r, tau_h), then compare next H_r points.
        """
        robot_path = np.asarray(self.robot_path, dtype=np.float32)
        human_traj = np.asarray(self.human_traj, dtype=np.float32)
        pos = np.asarray(self.robot_pos, dtype=np.float32)
        if len(robot_path) == 0 or len(human_traj) == 0:
            return 0.0
        w_future = max(1, int(self.H_r))
        k_r = self._nearest_path_index(robot_path, pos)
        k_h = self._nearest_path_index(human_traj, pos)
        idx_r = np.clip(np.arange(k_r + 1, k_r + 1 + w_future), 0, len(robot_path) - 1)
        idx_h = np.clip(np.arange(k_h + 1, k_h + 1 + w_future), 0, len(human_traj) - 1)
        pr = robot_path[idx_r]
        ph = human_traj[idx_h]
        dists = np.linalg.norm(pr - ph, axis=1)
        dists = np.clip(np.nan_to_num(dists, nan=0.0, posinf=10.0, neginf=0.0), 0.0, 10.0)
        return float(np.mean(dists))

    def _get_state(self):
        # ==========================================
        # 1. 计算机器人当前朝向 (Yaw)
        # ==========================================
        if len(self.robot_history) > 1:
            dir_vec = self.robot_pos - self.robot_history[-2]
            yaw = np.arctan2(dir_vec[1], dir_vec[0])
        else:
            yaw = 0.0 # 默认朝向
            
        cos_y, sin_y = np.cos(yaw), np.sin(yaw)

        # ==========================================
        # 2. 截取并旋转 Egocentric Map (CNN 输入)
        # ==========================================
        cx = int(np.rint((self.robot_pos[0] + self.half_map_size) / self.res))
        cy = int(np.rint((self.robot_pos[1] + self.half_map_size) / self.res))
        cx = int(np.clip(cx, 0, self.grid_size - 1))
        cy = int(np.clip(cy, 0, self.grid_size - 1))
        half = self.local_grid // 2
        
        # 先平移截取
        local_map = np.ones((self.local_grid, self.local_grid), dtype=np.float32)
        xmin, xmax = max(cx - half, 0), min(cx + half, self.grid_size)
        ymin, ymax = max(cy - half, 0), min(cy + half, self.grid_size)
        src = self.map[xmin:xmax, ymin:ymax]
        if src.size > 0:
            lx_min = max(0, half - (cx - xmin))
            ly_min = max(0, half - (cy - ymin))
            lx_max = min(self.local_grid, lx_min + src.shape[0])
            ly_max = min(self.local_grid, ly_min + src.shape[1])
            sx_max = max(0, lx_max - lx_min)
            sy_max = max(0, ly_max - ly_min)
            if sx_max > 0 and sy_max > 0:
                local_map[lx_min:lx_max, ly_min:ly_max] = src[:sx_max, :sy_max]
        
        center = (half, half)
        M = cv2.getRotationMatrix2D(center, -np.degrees(yaw), 1.0)
        rotated_map = cv2.warpAffine(
            local_map,
            M,
            (self.local_grid, self.local_grid),
            flags=cv2.INTER_NEAREST,
            borderValue=1.0,
        )
        # Keep map transport compact (uint8) for subproc IPC throughput.
        rotated_map = (rotated_map > 0.5).astype(np.uint8)
        final_map = np.expand_dims(rotated_map, axis=0)
        # ==========================================
        # 3. 转换 Vector State (MLP 输入)
        # ==========================================
        def to_local(points):
            """将全局坐标点集转换为相对于机器人当前位置和朝向的局部坐标"""
            points = np.array(points)
            if len(points.shape) == 1: points = points.reshape(1, -1)
            rel_pts = points - self.robot_pos
            local_pts = np.zeros_like(rel_pts)
            local_pts[:, 0] = rel_pts[:, 0] * cos_y + rel_pts[:, 1] * sin_y
            local_pts[:, 1] = -rel_pts[:, 0] * sin_y + rel_pts[:, 1] * cos_y
            return local_pts.flatten()

        g_loc = to_local(self.goal_pos)
        
        if len(self.intervention_buffer) > 0:
            hist = np.array(self.intervention_buffer[-self.H_h:])
        else:
            hist = np.array([self.robot_pos.copy()])
        if len(hist) < self.H_h:
            pad = np.tile(hist[0], (self.H_h - len(hist), 1))
            hist = np.vstack((pad, hist))
        hist_loc = to_local(hist)
        
        robot_path_arr = np.asarray(self.robot_path, dtype=np.float32)
        if len(robot_path_arr) <= 0:
            path = np.asarray([self.robot_pos.copy()], dtype=np.float32)
        else:
            # Paper state definition: locate nearest point on τ_r first, then
            # sample H_r subsequent points.
            k_r = int(np.argmin(np.linalg.norm(robot_path_arr - self.robot_pos[None, :], axis=1)))
            idx_r = np.clip(np.arange(k_r + 1, k_r + 1 + self.H_r), 0, len(robot_path_arr) - 1)
            path = robot_path_arr[idx_r]
        if len(path) < self.H_r:
            pad = np.tile(path[-1], (self.H_r - len(path), 1))
            path = np.vstack((path, pad))
        path_loc = to_local(path)
        
        vec_state = np.concatenate([g_loc, hist_loc, path_loc, [self.prev_action]])
        
        final_map = np.nan_to_num(final_map, nan=0.0, posinf=1.0, neginf=0.0).astype(np.uint8)
        vec_state = np.nan_to_num(vec_state, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
        return final_map, vec_state
