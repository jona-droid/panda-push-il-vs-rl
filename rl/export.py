"""Export SB3 actors to the common PolicyMLP checkpoint (evaluation and deployment then need no SB3)."""

from __future__ import annotations

import torch

from models import PolicyMLP


def _copy_mlp(seq: torch.nn.Sequential, head: torch.nn.Linear, squash: str) -> PolicyMLP:
    linears = [m for m in seq if isinstance(m, torch.nn.Linear)]
    net = PolicyMLP(hidden=tuple(m.out_features for m in linears), squash=squash)
    ours = [m for m in net.body if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for dst, src in zip(ours, linears, strict=True):
            dst.weight.copy_(src.weight)
            dst.bias.copy_(src.bias)
        net.head.weight.copy_(head.weight)
        net.head.bias.copy_(head.bias)
    return net.eval()


def ppo_to_mlp(model) -> PolicyMLP:
    """Deterministic PPO action = clip(action_net(policy_net(obs)))."""
    pol = model.policy
    return _copy_mlp(pol.mlp_extractor.policy_net, pol.action_net, squash="clip")


def sac_to_mlp(model) -> PolicyMLP:
    """Deterministic SAC action = tanh(mu(latent_pi(features(obs)))); features = flatten_goal_obs (no weights)."""
    actor = model.policy.actor
    return _copy_mlp(actor.latent_pi, actor.mu, squash="tanh")
