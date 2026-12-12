"""SAC + Hindsight Experience Replay on the *sparse* reward (0 at the goal, -1 otherwise). Never sees the expert.

python -m rl.train_sac_her                    # -> checkpoints/sac_her.pt
python -m rl.train_sac_her --no-her --out checkpoints/ablations/sac_noher.pt
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from env.config import EnvConfig
from env.push_env import PandaPushEnv
from env.seeds import RL_TRAIN_SEEDS, VALIDATION_SEEDS, seed_range
from rl.callbacks import ValidationCallback
from rl.export import sac_to_mlp
from rl.features import FlatGoalExtractor

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-her", action="store_true", help="ablation: plain replay buffer")
    p.add_argument("--val", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--out", default=str(ROOT / "checkpoints" / "sac_her.pt"))
    args = p.parse_args()
    torch.set_num_threads(2)

    cfg = replace(EnvConfig(), reward_type="sparse")
    venv = VecMonitor(DummyVecEnv([lambda: PandaPushEnv(cfg) for _ in range(args.envs)]), info_keywords=("is_success",))
    venv.seed(RL_TRAIN_SEEDS + 50_000 + 1000 * args.seed)

    buffer = (
        {}
        if args.no_her
        else dict(
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        )
    )
    model = SAC(
        "MultiInputPolicy",
        venv,
        learning_rate=1e-3,
        buffer_size=1_000_000,
        batch_size=512,
        gamma=0.95,
        tau=0.05,
        learning_starts=2_000,
        train_freq=1,
        gradient_steps=2,  # one gradient step per 4 transitions
        policy_kwargs=dict(
            features_extractor_class=FlatGoalExtractor,
            net_arch=[256, 256],
            activation_fn=torch.nn.ReLU,
            share_features_extractor=False,
        ),
        seed=args.seed,
        verbose=0,
        device="cpu",
        **buffer,
    )
    snaps = [0, 50_000, 100_000, 200_000, 400_000, 800_000]
    cb = ValidationCallback(
        sac_to_mlp,
        seed_range(VALIDATION_SEEDS, args.val),
        Path(args.out),
        args.eval_every,
        [s for s in snaps if s < args.steps],
        algo="sac_her" if not args.no_her else "sac",
    )
    model.learn(args.steps, callback=cb)
    model.save(Path(args.out).with_suffix(".sb3.zip"))
    print(f"best val success {cb.best[0]:.1%} -> {args.out}")


if __name__ == "__main__":
    main()
