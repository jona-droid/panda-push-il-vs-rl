"""Behaviour cloning: MSE regression of expert actions with the shared PolicyMLP.

python -m bc.train                 # 1000 demonstrations -> checkpoints/bc.pt
python -m bc.train --demos 100 --out checkpoints/ablations/bc_100.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models import PolicyMLP, save_checkpoint

ROOT = Path(__file__).resolve().parent.parent


def train_regression(
    obs: np.ndarray,
    act: np.ndarray,
    episode: np.ndarray,
    epochs: int = 60,
    batch: int = 256,
    lr: float = 1e-3,
    val_frac: float = 0.1,
    seed: int = 0,
    net: PolicyMLP | None = None,
) -> tuple[PolicyMLP, dict]:
    """Train/validation split is done *by episode*: consecutive steps are near-duplicates."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    eps = np.unique(episode)
    val_eps = rng.choice(eps, max(1, int(val_frac * len(eps))), replace=False)
    is_val = np.isin(episode, val_eps)
    xt, yt = torch.as_tensor(obs[~is_val]), torch.as_tensor(act[~is_val])
    xv, yv = torch.as_tensor(obs[is_val]), torch.as_tensor(act[is_val])

    net = net or PolicyMLP()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps_per_epoch = max(1, len(xt) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch)
    loss_fn = nn.MSELoss()
    hist = {"train_loss": [], "val_loss": []}
    best, best_state = float("inf"), None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        tot = 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * batch : (i + 1) * batch]
            loss = loss_fn(net(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        net.eval()
        with torch.no_grad():
            vl = loss_fn(net(xv), yv).item()
        hist["train_loss"].append(tot / steps_per_epoch)
        hist["val_loss"].append(vl)
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    hist["best_val_loss"] = best
    hist["n_train"], hist["n_val"] = int(len(xt)), int(len(xv))
    return net, hist


def main():
    from bc.data import load_or_collect

    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "checkpoints" / "bc.pt"))
    args = p.parse_args()

    data = load_or_collect(args.demos)
    print(f"{args.demos} demos -> {len(data['obs'])} pairs ({int(data['n_failed'])} failed demos discarded)")
    net, hist = train_regression(data["obs"], data["act"], data["episode"], epochs=args.epochs, seed=args.seed)
    save_checkpoint(net, args.out, algo="bc", demos=args.demos, pairs=int(len(data["obs"])), seed=args.seed)
    out = Path(args.out)
    (out.parent / f"{out.stem}_history.json").write_text(json.dumps(hist))
    print(f"best val MSE {hist['best_val_loss']:.4f} -> {out}")


if __name__ == "__main__":
    main()
