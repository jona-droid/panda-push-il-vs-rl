"""Ablations, all evaluated on the same held-out test seeds as the main benchmark.

    python -m eval.ablations --bc-data      # BC with 25 ... 1000 demonstrations (trains them, ~5 min)
    python -m eval.ablations                # evaluate every checkpoint in checkpoints/ablations/ + write tables

RL ablations are trained separately:
    python -m rl.train_ppo --no-reach --out checkpoints/ablations/ppo_noreach.pt
    python -m rl.train_sac_her --no-her --out checkpoints/ablations/sac_noher.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from env.config import EnvConfig, ood_config  # noqa: E402
from env.seeds import TEST_SEEDS, seed_range  # noqa: E402
from eval.metrics import evaluate, format_summary  # noqa: E402
from eval.policies import CHECKPOINTS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ABL = CHECKPOINTS / "ablations"
BC_SIZES = [25, 50, 100, 250, 500, 1000]


def train_bc_sizes(seed: int = 0) -> None:
    from bc.data import load_or_collect
    from bc.train import train_regression
    from models import save_checkpoint

    data = load_or_collect(1000)
    for n in BC_SIZES:
        mask = data["episode"] < n  # first n demonstrations
        net, hist = train_regression(
            data["obs"][mask],
            data["act"][mask],
            data["episode"][mask],
            seed=seed,
            epochs=max(60, int(60 * 1000 / n) // 4),
        )
        save_checkpoint(net, ABL / f"bc_{n:04d}.pt", algo="bc", demos=n, pairs=int(mask.sum()))
        print(f"BC {n} demos ({mask.sum()} pairs): val MSE {hist['best_val_loss']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-data", action="store_true")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.bc_data:
        train_bc_sizes()

    if args.episodes <= 0:
        return
    seeds = seed_range(TEST_SEEDS, args.episodes)
    out_path = ROOT / "results" / "ablations.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for ckpt in sorted(ABL.glob("*.pt")):
        name = ckpt.stem
        results[name] = {}
        for split, cfg in [("test_id", EnvConfig()), ("test_ood", ood_config())]:
            s, _ = evaluate(str(ckpt), seeds, cfg, workers=args.workers)
            results[name][split] = s
            print(format_summary(f"{name}/{split}", s), flush=True)
    out_path.write_text(json.dumps(results, indent=1))
    plot_bc_sizes(results)


def plot_bc_sizes(results: dict) -> None:
    sizes = [n for n in BC_SIZES if f"bc_{n:04d}" in results]
    if not sizes:
        return
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for split, color, lab in [("test_id", "#2a6fbb", "in-distribution"), ("test_ood", "#e07b39", "OOD")]:
        r = [results[f"bc_{n:04d}"][split] for n in sizes]
        y = np.array([100 * s["success_rate"] for s in r])
        lo = np.array([100 * s["success_ci95"][0] for s in r])
        hi = np.array([100 * s["success_ci95"][1] for s in r])
        ax.plot(sizes, y, "o-", color=color, label=lab)
        ax.fill_between(sizes, lo, hi, color=color, alpha=0.2)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.set_xlabel("Expert demonstrations")
    ax.set_ylabel("Test success (%)")
    ax.set_ylim(0, 102)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("BC: data efficiency (95 % CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "bc_data_size.png", dpi=150)


if __name__ == "__main__":
    main()
