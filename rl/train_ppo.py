"""PPO (Stable-Baselines3) on the dense reward. Never sees the expert.

python -m rl.train_ppo                         # 2M steps -> checkpoints/ppo.pt
python -m rl.train_ppo --no-reach --out checkpoints/ablations/ppo_noreach.pt
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from env.config import EnvConfig
from env.seeds import RL_TRAIN_SEEDS, VALIDATION_SEEDS, seed_range
from env.wrappers import make_env
from rl.callbacks import ValidationCallback
from rl.export import ppo_to_mlp

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-reach", action="store_true", help="ablation: drop the pusher->box shaping term")
    p.add_argument("--val", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--out", default=str(ROOT / "checkpoints" / "ppo.pt"))
    args = p.parse_args()
    torch.set_num_threads(1)

    cfg = EnvConfig()
    if args.no_reach:
        cfg = replace(cfg, reward=replace(cfg.reward, reach=0.0))
    venv = VecMonitor(SubprocVecEnv([lambda: make_env(cfg) for _ in range(args.envs)]), info_keywords=("is_success",))
    venv.seed(RL_TRAIN_SEEDS + 1000 * args.seed)

    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=512,
        batch_size=512,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.ReLU, log_std_init=-0.5),
        seed=args.seed,
        verbose=0,
        device="cpu",
    )
    snaps = [0, 25_000, 50_000, 100_000, 200_000, 400_000, 800_000, 1_600_000]
    cb = ValidationCallback(
        ppo_to_mlp,
        seed_range(VALIDATION_SEEDS, args.val),
        Path(args.out),
        args.eval_every,
        [s for s in snaps if s < args.steps],
        algo="ppo",
    )
    model.learn(args.steps, callback=cb)
    model.save(Path(args.out).with_suffix(".sb3.zip"))
    print(f"best val success {cb.best[0]:.1%} -> {args.out}")
    venv.close()


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
