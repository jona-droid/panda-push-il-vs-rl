"""One checkpoint format for every policy, so evaluation never needs Stable-Baselines3."""

from __future__ import annotations

from pathlib import Path

import torch

from models.networks import PolicyMLP


def save_checkpoint(net: PolicyMLP, path: str | Path, **meta) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hidden": list(net.hidden), "squash": net.squash, "state_dict": net.state_dict(), "meta": meta}, path)


def load_checkpoint(path: str | Path) -> tuple[PolicyMLP, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = PolicyMLP(hidden=tuple(ckpt["hidden"]), squash=ckpt["squash"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt.get("meta", {})
