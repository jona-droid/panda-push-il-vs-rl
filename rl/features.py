"""SB3 features extractor that turns the dict observation into the same 16-D input as every other policy."""

from __future__ import annotations

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from env.wrappers import FLAT_DIM, POS_SCALE, VEL_SCALE, WORKSPACE_CENTER


class FlatGoalExtractor(BaseFeaturesExtractor):
    """Torch twin of env.wrappers.flatten_goal_obs (no learnable weights; equivalence checked in tests)."""

    def __init__(self, observation_space: spaces.Dict):
        super().__init__(observation_space, features_dim=FLAT_DIM)
        self.register_buffer("center", torch.as_tensor(WORKSPACE_CENTER))

    def forward(self, obs: dict) -> torch.Tensor:
        o, g, ag, c = obs["observation"], obs["desired_goal"], obs["achieved_goal"], self.center
        return torch.cat(
            [
                (o[:, 0:2] - c) / POS_SCALE,
                o[:, 2:4] / VEL_SCALE,
                (o[:, 4:6] - c) / POS_SCALE,
                o[:, 6:8],
                o[:, 8:10] / VEL_SCALE,
                o[:, 10:12] / POS_SCALE,
                (g - c) / POS_SCALE,
                (g - ag) / POS_SCALE,
            ],
            dim=1,
        )
