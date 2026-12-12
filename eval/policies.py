"""Uniform policy interface: callable on the env's dict observation, returns an action in [-1, 1]^2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from env.config import EnvConfig
from env.wrappers import flatten_goal_obs
from expert import PushExpert
from models import PolicyMLP, load_checkpoint

CHECKPOINTS = Path(__file__).resolve().parent.parent / "checkpoints"
torch.set_num_threads(1)


class NetPolicy:
    def __init__(self, net: PolicyMLP):
        self.net = net.eval()

    def reset(self) -> None:
        pass

    def __call__(self, obs: dict) -> np.ndarray:
        x = torch.as_tensor(flatten_goal_obs(obs)).unsqueeze(0)
        return self.net.act(x)[0].numpy()


class RandomPolicy:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def __call__(self, obs: dict) -> np.ndarray:
        return self.rng.uniform(-1, 1, 2).astype(np.float32)


def load_policy(name: str, cfg: EnvConfig | None = None):
    """'expert', 'random', a checkpoint name in checkpoints/ (e.g. 'bc', 'ppo') or a path to a .pt file."""
    if name == "expert":
        return PushExpert(cfg)
    if name == "random":
        return RandomPolicy()
    path = Path(name)
    if not path.is_file():
        path = CHECKPOINTS / f"{name}.pt"
    net, _ = load_checkpoint(path)
    return NetPolicy(net)
