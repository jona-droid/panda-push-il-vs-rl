"""PandaPush: push a box to a goal on a table with a 7-DoF Franka Panda in MuJoCo.

Goal-conditioned Gymnasium API in the style of Gymnasium-Robotics' FetchPush (dict observation with
`observation`, `achieved_goal`, `desired_goal` and a vectorised `compute_reward`), so that Hindsight Experience
Replay works out of the box. Action: normalised 2-D velocity of the pusher tip in the table plane, turned into
joint targets by differential IK (`env/kinematics.py`).
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from env.config import EnvConfig
from env.kinematics import PusherIK
from env.scenario import Scenario, sample_scenario

SCENE_XML = Path(__file__).resolve().parent.parent / "assets" / "push_scene.xml"
OBS_DIM = 12


def box_yaw(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class PandaPushEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(self, cfg: EnvConfig | None = None, render_mode: str | None = None, camera: str = "overview"):
        self.cfg = cfg or EnvConfig()
        self.render_mode = render_mode
        self.camera = camera
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.data = mujoco.MjData(self.model)
        self.ik = PusherIK(self.model)
        self.tip_id = self.model.site("pusher_tip").id
        self.goal_site = self.model.site("goal").id
        self.box_body = self.model.body("box").id
        self.box_geom = self.model.geom("box").id
        self.box_qadr = self.model.jnt_qposadr[self.model.joint("box_joint").id]
        self.box_vadr = self.model.jnt_dofadr[self.model.joint("box_joint").id]
        self._renderer: mujoco.Renderer | None = None

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "observation": spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32),
                "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
                "desired_goal": spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
            }
        )
        self.scenario: Scenario | None = None
        self.q_des = np.zeros(7)
        self.target = np.zeros(2)
        self.steps = 0
        self._noise_rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ helpers
    @property
    def tip_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tip_id].copy()

    @property
    def box_pos(self) -> np.ndarray:
        return self.data.qpos[self.box_qadr : self.box_qadr + 3].copy()

    @property
    def goal(self) -> np.ndarray:
        return self.scenario.goal.copy()

    def _tip_vel(self) -> np.ndarray:
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.tip_id, vel, 0)
        return vel[3:5]

    def _get_obs(self) -> dict:
        tip = self.tip_pos[:2]
        box = self.box_pos[:2]
        if self.cfg.obs_noise > 0:
            tip = tip + self._noise_rng.normal(0, self.cfg.obs_noise, 2)
            box = box + self._noise_rng.normal(0, self.cfg.obs_noise, 2)
        yaw = box_yaw(self.data.qpos[self.box_qadr + 3 : self.box_qadr + 7])
        box_vel = self.data.qvel[self.box_vadr : self.box_vadr + 2]
        obs = np.concatenate(
            [tip, self._tip_vel(), box, [np.sin(4 * yaw), np.cos(4 * yaw)], box_vel, box - tip]  # cube: 90° symmetry
        ).astype(np.float32)
        return {
            "observation": obs,
            "achieved_goal": box.astype(np.float32),
            "desired_goal": self.goal.astype(np.float32),
        }

    def compute_reward(self, achieved_goal, desired_goal, info) -> np.ndarray | float:
        """Sparse goal-conditioned reward (used by HER): 0 if the box is within the threshold, else -1."""
        d = np.linalg.norm(np.asarray(achieved_goal) - np.asarray(desired_goal), axis=-1)
        return -(d > self.cfg.success_threshold).astype(np.float32)

    def _box_out(self) -> bool:
        p = self.box_pos
        c = self.cfg
        tipped = p[2] > c.box_half_size + 0.015 or p[2] < 0
        return bool(tipped or not (c.table_x[0] < p[0] < c.table_x[1] and c.table_y[0] < p[1] < c.table_y[1]))

    # --------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._noise_rng = np.random.default_rng(None if seed is None else seed + 7)
        sc = (options or {}).get("scenario") or sample_scenario(self.np_random, self.cfg)
        self.scenario = sc
        mujoco.mj_resetData(self.model, self.data)

        # Changing a mass requires rescaling the inertia and recomputing derived constants (constraint
        # scaling uses body_invweight0); skipping mj_setConst makes contacts with the box unstable.
        scale = sc.box_mass / self.model.body_mass[self.box_body]
        self.model.body_mass[self.box_body] = sc.box_mass
        self.model.body_inertia[self.box_body] *= scale
        self.model.geom_friction[self.box_geom, 0] = sc.box_friction
        self.model.site_pos[self.goal_site, :2] = sc.goal
        mujoco.mj_setConst(self.model, self.data)  # resets data, so it runs before the state is set

        q = self.ik.solve_full(np.array([*sc.ee_start, self.cfg.push_height]))
        self.data.qpos[:7] = q
        self.data.ctrl[:7] = q
        self.q_des = q.copy()
        self.target = np.array(sc.ee_start, dtype=np.float64)
        h = self.cfg.box_half_size
        self.data.qpos[self.box_qadr : self.box_qadr + 3] = [*sc.box_xy, h]
        self.data.qpos[self.box_qadr + 3 : self.box_qadr + 7] = [np.cos(sc.box_yaw / 2), 0, 0, np.sin(sc.box_yaw / 2)]
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self._prev = self._distances()
        return self._get_obs(), self._info()

    def _distances(self) -> tuple[float, float]:
        box = self.box_pos[:2]
        d_goal = float(np.linalg.norm(box - self.goal))
        d_reach = float(np.linalg.norm(box - self.tip_pos[:2]))
        return d_goal, d_reach

    def _info(self) -> dict:
        d_goal, _ = self._distances()
        return {"is_success": d_goal < self.cfg.success_threshold, "distance": d_goal}

    def step(self, action):
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        # The commanded target integrates the velocity command but is kept on a short leash around the measured
        # tip, so a blocked pusher (e.g. pressing on a heavy box) does not wind up an arbitrarily large error.
        tip = self.tip_pos[:2]
        target = self.target + a * c.max_ee_speed * c.control_dt
        target = tip + np.clip(target - tip, -c.max_lead, c.max_lead)
        self.target = np.clip(target, [c.ee_x[0], c.ee_y[0]], [c.ee_x[1], c.ee_y[1]])
        self.q_des = self.ik.solve(self.q_des, np.array([*self.target, c.push_height]))
        self.data.ctrl[:7] = self.q_des
        mujoco.mj_step(self.model, self.data, nstep=c.frame_skip)
        self.steps += 1

        obs = self._get_obs()
        info = self._info()
        failed = self._box_out()
        success = info["is_success"]
        terminated = bool(success or failed)
        truncated = self.steps >= c.max_steps and not terminated
        info["failure"] = failed

        if c.reward_type == "sparse":
            reward = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"], info))
        else:
            d_goal, d_reach = self._distances()
            r = c.reward
            reward = r.progress * (self._prev[0] - d_goal) + r.reach * (self._prev[1] - d_reach) + r.time
            reward += r.success * success + r.failure * failed
            self._prev = (d_goal, d_reach)
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera=self.camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
