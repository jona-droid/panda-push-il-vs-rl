"""Random initial configurations, fully determined by an integer seed."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from env.config import EnvConfig


@dataclass(frozen=True)
class Scenario:
    ee_start: np.ndarray  # (2,)
    box_xy: np.ndarray  # (2,)
    box_yaw: float
    goal: np.ndarray  # (2,)
    box_mass: float
    box_friction: float


def sample_scenario(rng: np.random.Generator, cfg: EnvConfig) -> Scenario:
    u = rng.uniform
    ee = np.array([u(*cfg.ee_start_x), u(*cfg.ee_start_y)])
    box = np.array([u(*cfg.box_x), u(*cfg.box_y)])
    # Goal at a random bearing and distance from the box, inside the goal area (rejection sampling).
    for _ in range(1000):
        ang = u(-np.pi, np.pi)
        dist = u(*cfg.goal_distance)
        goal = box + dist * np.array([np.cos(ang), np.sin(ang)])
        if cfg.goal_x[0] <= goal[0] <= cfg.goal_x[1] and cfg.goal_y[0] <= goal[1] <= cfg.goal_y[1]:
            break
    else:  # pragma: no cover - the goal area is large enough in practice
        raise RuntimeError("could not sample a goal")
    return Scenario(
        ee_start=ee,
        box_xy=box,
        box_yaw=float(u(-np.pi, np.pi)),
        goal=goal,
        box_mass=float(u(*cfg.box_mass)),
        box_friction=float(u(*cfg.box_friction)),
    )
