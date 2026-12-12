"""Training figures: RL learning curves (validation success vs environment steps), DAgger iterations, BC loss.

python -m eval.plots
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CK = ROOT / "checkpoints"
RES = ROOT / "results"

CURVES = [
    ("ppo_training.csv", "PPO (dense reward)", "#2a6fbb", "-"),
    ("ablations/ppo_noreach_training.csv", "PPO, no reach shaping", "#2a6fbb", ":"),
    ("sac_her_training.csv", "SAC + HER (sparse reward)", "#c0392b", "-"),
    ("ablations/sac_noher_training.csv", "SAC, no HER (sparse reward)", "#c0392b", ":"),
]


def read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def rl_curves() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for fname, label, color, ls in CURVES:
        p = CK / fname
        if not p.exists():
            continue
        rows = read_csv(p)
        ax.plot(
            [r["timesteps"] / 1e6 for r in rows], [100 * r["val_success"] for r in rows], ls, color=color, label=label
        )
    ax.set_xlabel("Environment steps (millions)")
    ax.set_ylabel("Validation success (%)")
    ax.set_ylim(-2, 102)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("RL learning curves (100 validation seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "rl_learning_curves.png", dpi=150)


def dagger_plot() -> None:
    p = CK / "dagger_history.json"
    if not p.exists():
        return
    h = json.loads(p.read_text())
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot([r["iteration"] for r in h], [100 * r["val_success"] for r in h], "o-", color="#27ae60")
    ax.set_xlabel("DAgger iteration (0 = plain BC)")
    ax.set_ylabel("Validation success (%)")
    ax2 = ax.twinx()
    ax2.plot([r["iteration"] for r in h], [r["pairs"] / 1000 for r in h], "s--", color="grey", alpha=0.6)
    ax2.set_ylabel("Training pairs (k)", color="grey")
    ax.spines[["top"]].set_visible(False)
    ax.set_title("DAgger: aggregating on-policy states", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "dagger.png", dpi=150)


def bc_loss() -> None:
    p = CK / "bc_history.json"
    if not p.exists():
        return
    h = json.loads(p.read_text())
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(h["train_loss"], label="train")
    ax.plot(h["val_loss"], label="validation (held-out episodes)")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "bc_loss.png", dpi=150)


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    rl_curves()
    dagger_plot()
    bc_loss()
    print("figures written to results/")
