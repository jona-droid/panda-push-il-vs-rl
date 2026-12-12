"""Expert demonstrations: (flat observation, expert action) pairs, grouped by episode."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from env.config import EnvConfig
from env.push_env import PandaPushEnv
from env.seeds import DEMO_SEEDS, seed_range
from env.wrappers import flatten_goal_obs
from expert import PushExpert

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def rollout_labelled(env: PandaPushEnv, actor, expert: PushExpert, seed: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Run `actor`, label every visited state with the expert's action (actor == expert for demonstrations)."""
    obs, _ = env.reset(seed=seed)
    xs, ys = [], []
    while True:
        a_exp = expert(obs)
        xs.append(flatten_goal_obs(obs))
        ys.append(a_exp)
        a = a_exp if actor is expert else actor(obs)
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            return np.array(xs), np.array(ys), bool(info["is_success"])


def _collect(seeds):
    env, expert = PandaPushEnv(EnvConfig()), PushExpert()
    return [(s, *rollout_labelled(env, expert, expert, s)) for s in seeds]


def collect_demos(n: int, workers: int = 4) -> dict:
    seeds = seed_range(DEMO_SEEDS, n)
    with ProcessPoolExecutor(workers) as ex:
        results = [r for part in ex.map(_collect, [seeds[i::workers] for i in range(workers)]) for r in part]
    results.sort(key=lambda r: r[0])
    ok = [r for r in results if r[3]]  # failed demonstrations are discarded
    return {
        "obs": np.concatenate([r[1] for r in ok]).astype(np.float32),
        "act": np.concatenate([r[2] for r in ok]).astype(np.float32),
        "episode": np.concatenate([np.full(len(r[1]), i) for i, r in enumerate(ok)]),
        "n_failed": len(results) - len(ok),
    }


def load_or_collect(n: int) -> dict:
    path = DATA_DIR / f"demos_{n}.npz"
    if path.exists():
        return dict(np.load(path))
    data = collect_demos(n)
    DATA_DIR.mkdir(exist_ok=True)
    np.savez_compressed(path, **data)
    return data
