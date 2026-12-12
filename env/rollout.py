"""Run one episode with any policy and record what the metrics need."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from env.push_env import PandaPushEnv


class Policy(Protocol):
    def reset(self) -> None: ...
    def __call__(self, obs: dict) -> np.ndarray: ...


@dataclass
class Episode:
    seed: int
    success: bool
    failure: bool  # box pushed off the table / tipped over
    steps: int
    final_distance: float
    initial_distance: float
    box_path: float  # length of the box trajectory (m)
    tip_path: float  # length of the pusher trajectory (m)
    total_reward: float
    action_jerk: float  # mean |a_t - a_{t-1}|, smoothness
    frames: list = field(default_factory=list, repr=False)
    tip_xy: np.ndarray | None = field(default=None, repr=False)
    box_xy: np.ndarray | None = field(default=None, repr=False)

    @property
    def outcome(self) -> str:
        return "success" if self.success else "failure" if self.failure else "timeout"


def run_episode(env: PandaPushEnv, policy: Policy, seed: int, render: bool = False, render_every: int = 1) -> Episode:
    obs, info = env.reset(seed=seed)
    policy.reset()
    d0 = info["distance"]
    tips, boxes, actions, frames = [env.tip_pos[:2]], [env.box_pos[:2]], [], []
    total = 0.0
    if render:
        frames.append(env.render())
    while True:
        a = np.asarray(policy(obs), dtype=np.float32)
        actions.append(a)
        obs, r, term, trunc, info = env.step(a)
        total += r
        tips.append(env.tip_pos[:2])
        boxes.append(env.box_pos[:2])
        if render and (len(actions) % render_every == 0 or term or trunc):
            frames.append(env.render())
        if term or trunc:
            break
    tips, boxes, acts = np.array(tips), np.array(boxes), np.array(actions)
    return Episode(
        seed=seed,
        success=bool(info["is_success"]),
        failure=bool(info["failure"]),
        steps=len(actions),
        final_distance=float(info["distance"]),
        initial_distance=float(d0),
        box_path=float(np.linalg.norm(np.diff(boxes, axis=0), axis=1).sum()),
        tip_path=float(np.linalg.norm(np.diff(tips, axis=0), axis=1).sum()),
        total_reward=total,
        action_jerk=float(np.abs(np.diff(acts, axis=0)).sum(axis=1).mean()) if len(acts) > 1 else 0.0,
        frames=frames,
        tip_xy=tips,
        box_xy=boxes,
    )
