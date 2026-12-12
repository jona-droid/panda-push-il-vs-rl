"""Flat observation shared by every learned policy (BC, DAgger, PPO and SAC actors use the same 16-D input)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.config import EnvConfig
from env.push_env import PandaPushEnv

# Fixed, hand-chosen scaling (no running statistics, so every algorithm sees identical inputs).
WORKSPACE_CENTER = np.array([0.52, 0.0], dtype=np.float32)
POS_SCALE = 0.25  # m
VEL_SCALE = 0.30  # m/s
FLAT_DIM = 16


def flatten_goal_obs(obs: dict) -> np.ndarray:
    """dict obs -> [tip, tip_vel, box, yaw(2), box_vel, box-tip, goal, goal-box], normalised to O(1)."""
    o = np.asarray(obs["observation"], dtype=np.float32)
    g = np.asarray(obs["desired_goal"], dtype=np.float32)
    ag = np.asarray(obs["achieved_goal"], dtype=np.float32)
    c = WORKSPACE_CENTER
    parts = [
        (o[..., 0:2] - c) / POS_SCALE,
        o[..., 2:4] / VEL_SCALE,
        (o[..., 4:6] - c) / POS_SCALE,
        o[..., 6:8],
        o[..., 8:10] / VEL_SCALE,
        o[..., 10:12] / POS_SCALE,
        (g - c) / POS_SCALE,
        (g - ag) / POS_SCALE,
    ]
    return np.concatenate(parts, axis=-1).astype(np.float32)


class FlatGoalObs(gym.ObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(FLAT_DIM,), dtype=np.float32)

    def observation(self, obs):
        return flatten_goal_obs(obs)


def make_env(cfg: EnvConfig | None = None, flat: bool = True, render_mode: str | None = None) -> gym.Env:
    env = PandaPushEnv(cfg, render_mode=render_mode)
    return FlatGoalObs(env) if flat else env
