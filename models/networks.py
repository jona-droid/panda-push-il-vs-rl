"""The policy network shared by every learner.

BC, DAgger, the PPO actor and the SAC actor all use this exact layout (16 -> 256 -> 256 -> 2, ReLU), so a gap
between them is due to the learning algorithm and its data, not to capacity. Only the output squashing differs:
regression heads are linear + clip (the expert often saturates at |a| = 1, which tanh can only reach with infinite
pre-activations), SAC's actor is tanh-squashed by construction.
"""

from __future__ import annotations

import torch
from torch import nn

from env.wrappers import FLAT_DIM


class PolicyMLP(nn.Module):
    def __init__(
        self, in_dim: int = FLAT_DIM, hidden: tuple[int, ...] = (256, 256), out_dim: int = 2, squash: str = "clip"
    ):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, out_dim)
        self.hidden = tuple(hidden)
        self.squash = squash

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Raw output (used for the regression loss)."""
        return self.head(self.body(x))

    @torch.no_grad()
    def act(self, x: torch.Tensor) -> torch.Tensor:
        y = self.forward(x)
        return torch.tanh(y) if self.squash == "tanh" else y.clamp(-1.0, 1.0)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
