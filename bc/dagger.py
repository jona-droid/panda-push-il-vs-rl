"""DAgger (Ross et al., 2011): roll out the learner, ask the expert what it would have done in every visited
state, aggregate, retrain. Possible here because the scripted expert can be queried in any state.

    python -m bc.dagger    # starts from the same 1000 demonstrations as BC -> checkpoints/dagger.pt
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from bc.data import load_or_collect, rollout_labelled
from bc.train import train_regression
from env.config import EnvConfig
from env.push_env import PandaPushEnv
from env.seeds import DAGGER_SEEDS, VALIDATION_SEEDS, seed_range
from eval.metrics import evaluate
from eval.policies import NetPolicy
from expert import PushExpert
from models import PolicyMLP, load_checkpoint, save_checkpoint

ROOT = Path(__file__).resolve().parent.parent


def _rollouts(args):
    ckpt_path, seeds = args
    torch.set_num_threads(1)
    net, _ = load_checkpoint(ckpt_path)
    env, expert, learner = PandaPushEnv(EnvConfig()), PushExpert(), NetPolicy(net)
    out = []
    for s in seeds:
        x, y, ok = rollout_labelled(env, learner, expert, s)
        out.append((x, y, ok))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=int, default=1000)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--rollouts", type=int, default=200, help="learner episodes per iteration")
    p.add_argument("--val", type=int, default=200)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default=str(ROOT / "checkpoints" / "dagger.pt"))
    args = p.parse_args()
    out = Path(args.out)
    tmp = out.parent / f"{out.stem}_iter.pt"

    data = load_or_collect(args.demos)
    obs, act, episode = data["obs"], data["act"], data["episode"]
    next_ep = int(episode.max()) + 1
    val_seeds = seed_range(VALIDATION_SEEDS, args.val)
    history = []
    best = ((-1.0, 0.0), None, -1)
    net = PolicyMLP()
    for it in range(args.iters + 1):
        net, hist = train_regression(obs, act, episode, epochs=args.epochs, seed=it)
        save_checkpoint(net, tmp, algo="dagger", iteration=it)
        summary, _ = evaluate(str(tmp), val_seeds, workers=args.workers)
        rec = {
            "iteration": it,
            "pairs": int(len(obs)),
            "val_success": summary["success_rate"],
            "val_failure": summary["failure_rate"],
            "val_final_distance_cm": summary["final_distance_cm_mean"],
            "val_mse": hist["best_val_loss"],
        }
        history.append(rec)
        print(json.dumps(rec), flush=True)
        key = (summary["success_rate"], -summary["final_distance_cm_mean"])  # ties broken by final distance
        if best[1] is None or key > best[0]:
            best = (key, {k: v.clone() for k, v in net.state_dict().items()}, it)
        if it == args.iters:
            break
        # Learner rollouts on fresh DAgger seeds, relabelled by the expert, aggregated into the dataset.
        seeds = seed_range(DAGGER_SEEDS + it * args.rollouts, args.rollouts)
        with ProcessPoolExecutor(args.workers) as ex:
            parts = [
                r
                for part in ex.map(_rollouts, [(str(tmp), seeds[i :: args.workers]) for i in range(args.workers)])
                for r in part
            ]
        for x, y, _ in parts:
            obs = np.concatenate([obs, x])
            act = np.concatenate([act, y])
            episode = np.concatenate([episode, np.full(len(x), next_ep)])
            next_ep += 1

    final = PolicyMLP()
    final.load_state_dict(best[1])
    save_checkpoint(final, out, algo="dagger", demos=args.demos, iteration=best[2], pairs=int(len(obs)))
    (out.parent / f"{out.stem}_history.json").write_text(json.dumps(history, indent=1))
    tmp.unlink(missing_ok=True)
    print(f"best iteration {best[2]} (val success {best[0][0]:.1%}) -> {out}")


if __name__ == "__main__":
    main()
