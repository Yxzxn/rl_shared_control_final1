# import numpy as np
# from env.trajectory_gen import generate_human_trajectory

# class Env:
#     def __init__(self, config):
#         self.config = config

#     def reset(self):
#         self.t = 0
#         self.pos = np.array([0.0, 0.0])
#         self.goal = np.array([4.0, 4.0])
#         self.human_traj = generate_human_trajectory(self.pos, self.goal)
#         return self._get_state()

#     def step(self, action, h, r):

#         self.t += 1

#         robot_traj = self.human_traj + np.random.randn(*self.human_traj.shape)*0.1

#         reward, info = self._reward(robot_traj, self.human_traj, h, r)

#         done = self.t > 200

#         return self._get_state(), reward, done, info, robot_traj

#     def _reward(self, traj_r, traj_h, h, r):

#         Hr = min(len(traj_r), len(traj_h), self.config["env"]["Hr"])

#         weights = np.array([self.config["reward"]["lambda"]**i for i in range(Hr)])
#         weights /= weights.sum()

#         errors = [np.exp(-np.linalg.norm(traj_r[i]-traj_h[i])) for i in range(Hr)]

#         r_task = np.sum(weights * errors)

#         r_terminal = 1.0 if np.random.rand()<0.01 else 0.0

#         phi = np.arctan(r/(h+1e-6))
#         phi_norm = phi/(np.pi/2)

#         r_reg = self.config["reward"]["beta"] * np.log(1-phi_norm+1e-6)/(1-phi_norm+1e-6)
#         r_reg = max(r_reg, -self.config["reward"]["w2"])

#         R = self.config["reward"]["w1"]*r_task + self.config["reward"]["w2"]*r_terminal + r_reg

#         return R, {"r_task": r_task, "r_reg": r_reg}

