"""Benchmark every policy on the same held-out test configurations.

    python -m eval.benchmark                  # 500 in-distribution + 500 OOD test seeds
    python -m eval.benchmark --episodes 50    # quick check (CI)

Splits:
  * test (ID):   same distribution as training, seeds never used for training or model selection
  * test (OOD):  heavier (0.4-0.6 kg vs 0.1-0.3) and grippier (mu 0.6-0.8 vs 0.3-0.5) box, longer pushes (22-30 cm
                 vs 10-22 cm): a configuration shift no policy was trained on
  * noise:       ID seeds with Gaussian noise on measured positions (sigma = 5, 10, 20 mm)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from env.config import EnvConfig, ood_config  # noqa: E402
from env.seeds import TEST_SEEDS, seed_range  # noqa: E402
from eval.metrics import episodes_to_records, evaluate, format_summary  # noqa: E402
from eval.policies import CHECKPOINTS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ["expert", "bc", "dagger", "ppo", "sac_her", "random"]
LABELS = {
    "expert": "Scripted expert",
    "bc": "BC",
    "dagger": "DAgger",
    "ppo": "PPO",
    "sac_her": "SAC + HER",
    "random": "Random",
}


def available(policies):
    return [p for p in policies if p in ("expert", "random") or (CHECKPOINTS / f"{p}.pt").exists()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--noise-episodes", type=int, default=200)
    ap.add_argument("--policies", nargs="*", default=POLICIES)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seeds = seed_range(TEST_SEEDS, args.episodes)
    base, ood = EnvConfig(), ood_config()
    splits = {
        "test_id": (base, seeds),
        "test_ood": (ood, seeds),
        # Which part of the shift hurts? Physics only (mass + friction) vs. push distance only.
        "test_ood_physics": (replace(base, box_mass=ood.box_mass, box_friction=ood.box_friction), seeds),
        "test_ood_distance": (replace(base, goal_distance=ood.goal_distance), seeds),
    }
    if args.noise_episodes:
        nseeds = seed_range(TEST_SEEDS, args.noise_episodes)
        splits["noise_5mm"] = (replace(EnvConfig(), obs_noise=0.005), nseeds)
        splits["noise_10mm"] = (replace(EnvConfig(), obs_noise=0.010), nseeds)
        splits["noise_20mm"] = (replace(EnvConfig(), obs_noise=0.020), nseeds)

    results, per_episode = {}, {}
    for pol in available(args.policies):
        results[pol] = {}
        for split, (cfg, sd) in splits.items():
            if pol == "random" and split not in ("test_id", "test_ood"):
                continue
            s, eps = evaluate(pol, sd, cfg, workers=args.workers)
            results[pol][split] = s
            per_episode[f"{pol}/{split}"] = episodes_to_records(eps)
            print(format_summary(f"{pol}/{split}", s), flush=True)

    (out / "benchmark.json").write_text(json.dumps(results, indent=1))
    (out / "benchmark_episodes.json").write_text(json.dumps(per_episode))
    write_markdown(results, out / "benchmark.md", args.episodes)
    plot(results, out / "benchmark.png")


def _pct(s):
    lo, hi = s["success_ci95"]
    return f"{100 * s['success_rate']:.1f} % | {100 * lo:.0f}–{100 * hi:.0f} %"


def write_markdown(results: dict, path: Path, n: int) -> None:
    lines = [
        "| Policy | Success (ID) | 95 % CI | Success (OOD) | 95 % CI | Box off table (ID / OOD) | "
        "Final dist. median, cm (ID / OOD) | Time to success, s (ID) | Push efficiency (ID) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pol, r in results.items():
        a, b = r["test_id"], r["test_ood"]
        lines.append(
            f"| {LABELS.get(pol, pol)} | {_pct(a)} | {_pct(b)} | {100 * a['failure_rate']:.1f} / "
            f"{100 * b['failure_rate']:.1f} % | {a['final_distance_cm']:.1f} / {b['final_distance_cm']:.1f} | "
            f"{a['time_to_success_s']:.2f} | {a['push_efficiency']:.2f} |"
        )
    lines += ["", f"{n} test seeds per split, identical for every policy.", ""]
    if any("test_ood_physics" in r for r in results.values()):
        lines += [
            "**Decomposing the OOD shift** (success rate):",
            "",
            "| Policy | ID | Heavier + grippier box only | Longer pushes only | Both (OOD) |",
            "|---|---:|---:|---:|---:|",
        ]
        for pol, r in results.items():
            if "test_ood_physics" in r:
                lines.append(
                    f"| {LABELS.get(pol, pol)} | {100 * r['test_id']['success_rate']:.1f} % | "
                    f"{100 * r['test_ood_physics']['success_rate']:.1f} % | "
                    f"{100 * r['test_ood_distance']['success_rate']:.1f} % | "
                    f"{100 * r['test_ood']['success_rate']:.1f} % |"
                )
        lines.append("")
    if any("noise_5mm" in r for r in results.values()):
        lines += [
            "**Observation noise** (ID seeds, success rate):",
            "",
            "| Policy | σ = 0 | σ = 5 mm | σ = 10 mm | σ = 20 mm |",
            "|---|---:|---:|---:|---:|",
        ]
        for pol, r in results.items():
            if "noise_5mm" in r:
                lines.append(
                    f"| {LABELS.get(pol, pol)} | {100 * r['test_id']['success_rate']:.1f} % | "
                    f"{100 * r['noise_5mm']['success_rate']:.1f} % | "
                    f"{100 * r['noise_10mm']['success_rate']:.1f} % | "
                    f"{100 * r['noise_20mm']['success_rate']:.1f} % |"
                )
    path.write_text("\n".join(lines) + "\n")


def plot(results: dict, path: Path) -> None:
    pols = [p for p in results if p != "random"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.38
    for k, (split, color, label) in enumerate(
        [("test_id", "#2a6fbb", "Test, in-distribution"), ("test_ood", "#e07b39", "Test, out-of-distribution")]
    ):
        xs = [i + (k - 0.5) * w for i in range(len(pols))]
        vals = [100 * results[p][split]["success_rate"] for p in pols]
        err = [
            [max(0.0, 100 * (results[p][split]["success_rate"] - results[p][split]["success_ci95"][0])) for p in pols],
            [max(0.0, 100 * (results[p][split]["success_ci95"][1] - results[p][split]["success_rate"])) for p in pols],
        ]
        ax.bar(xs, vals, w, yerr=err, capsize=3, color=color, label=label)
        for x, v in zip(xs, vals, strict=True):
            ax.text(x, v + 2, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(pols)), [LABELS.get(p, p) for p in pols])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 110)
    ax.legend(loc="lower left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Success on held-out test configurations (95 % Wilson CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
