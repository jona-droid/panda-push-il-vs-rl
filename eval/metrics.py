"""Evaluation metrics and confidence intervals shared by every policy."""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

from env.config import EnvConfig
from env.push_env import PandaPushEnv
from env.rollout import Episode, run_episode


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % CI of a proportion; better behaved than the normal approximation near 0 and 1."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0, stat=np.mean) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(values, len(values))) for _ in range(n_boot)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def summarize(episodes: list[Episode], cfg: EnvConfig) -> dict:
    n = len(episodes)
    succ = [e for e in episodes if e.success]
    lo, hi = wilson_interval(len(succ), n)
    final_d = np.array([e.final_distance for e in episodes])
    t_succ = np.array([e.steps * cfg.control_dt for e in succ])
    # Push efficiency: straight-line box displacement needed / box path actually travelled (1 = straight push).
    eff = np.array([max(e.initial_distance - cfg.success_threshold, 0) / max(e.box_path, 1e-6) for e in succ])
    return {
        "episodes": n,
        "success_rate": len(succ) / n,
        "success_ci95": (lo, hi),
        "failure_rate": float(np.mean([e.failure for e in episodes])),  # box off the table / tipped
        "timeout_rate": float(np.mean([e.outcome == "timeout" for e in episodes])),
        "final_distance_cm": float(100 * np.median(final_d)),
        "final_distance_cm_mean": float(100 * np.mean(np.minimum(final_d, 1.0))),
        "final_distance_cm_mean_ci95": tuple(100 * x for x in bootstrap_ci(np.minimum(final_d, 1.0))),
        "time_to_success_s": float(t_succ.mean()) if len(succ) else float("nan"),
        "time_to_success_ci95": bootstrap_ci(t_succ) if len(succ) else (float("nan"), float("nan")),
        "push_efficiency": float(eff.mean()) if len(succ) else float("nan"),
        "tip_path_m": float(np.mean([e.tip_path for e in episodes])),
        "action_jerk": float(np.mean([e.action_jerk for e in episodes])),
    }


def _worker(args):
    policy_name, seeds, cfg = args
    from eval.policies import load_policy

    env = PandaPushEnv(cfg)
    policy = load_policy(policy_name, cfg)
    out = []
    for s in seeds:
        ep = run_episode(env, policy, seed=s)
        ep.tip_xy = ep.box_xy = None
        out.append(ep)
    return out


def evaluate(policy_name: str, seeds: list[int], cfg: EnvConfig | None = None, workers: int = 4) -> tuple[dict, list]:
    """Evaluate a named policy (see eval.policies.load_policy) on the given seeds, in parallel."""
    cfg = cfg or EnvConfig()
    t0 = time.perf_counter()
    if workers <= 1:
        episodes = _worker((policy_name, seeds, cfg))
    else:
        chunks = [seeds[i::workers] for i in range(workers)]
        with ProcessPoolExecutor(workers) as ex:
            episodes = [e for part in ex.map(_worker, [(policy_name, c, cfg) for c in chunks]) for e in part]
        episodes.sort(key=lambda e: e.seed)
    summary = summarize(episodes, cfg)
    summary["eval_seconds"] = time.perf_counter() - t0
    return summary, episodes


def episodes_to_records(episodes: list[Episode]) -> list[dict]:
    keep = ("seed", "success", "failure", "steps", "final_distance", "initial_distance", "box_path", "tip_path")
    return [{k: v for k, v in asdict(e).items() if k in keep} for e in episodes]


def format_summary(name: str, s: dict) -> str:
    lo, hi = s["success_ci95"]
    return (
        f"{name:<16} success {s['success_rate']:6.1%} [{lo:.0%}-{hi:.0%}]  fail {s['failure_rate']:5.1%}  "
        f"timeout {s['timeout_rate']:5.1%}  final d {s['final_distance_cm']:.1f} cm  "
        f"t {s['time_to_success_s']:.2f} s  eff {s['push_efficiency']:.2f}"
    )
