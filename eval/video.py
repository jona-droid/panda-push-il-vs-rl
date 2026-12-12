"""Videos: all policies side by side on the same test configuration, and PPO at successive training stages.

    python -m eval.video                      # results/comparison.gif + results/videos/comparison.mp4
    python -m eval.video --evolution          # results/ppo_evolution.gif from checkpoints/ppo_snapshots/
    python -m eval.video --ood                # same, on an out-of-distribution configuration

Needs an OpenGL backend for offscreen rendering (MUJOCO_GL=egl on a headless Linux box).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from env.config import EnvConfig, ood_config  # noqa: E402
from env.push_env import PandaPushEnv  # noqa: E402
from env.rollout import run_episode  # noqa: E402
from env.seeds import TEST_SEEDS  # noqa: E402
from eval.policies import CHECKPOINTS, load_policy  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LABELS = {"expert": "Scripted expert", "bc": "BC", "dagger": "DAgger", "ppo": "PPO", "sac_her": "SAC + HER"}


class FramedEnv(PandaPushEnv):
    """Render from a free camera aimed at the workspace."""

    def __init__(self, cfg, width=480, height=360):
        super().__init__(cfg, render_mode="rgb_array")
        self.w, self.h = width, height
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.38, 0.0, 0.18]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.4, 135.0, -30.0

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.h, self.w)
        self._renderer.update_scene(self.data, camera=self.cam)
        return self._renderer.render()


def label(frame: np.ndarray, text: str, sub: str = "") -> np.ndarray:
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
        small = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = small = ImageFont.load_default()
    d.rectangle([0, 0, img.width, 46 if sub else 28], fill=(255, 255, 255))
    d.text((8, 4), text, fill=(20, 20, 20), font=font)
    if sub:
        d.text((8, 26), sub, fill=(70, 70, 70), font=small)
    return np.asarray(img)


def episode_frames(policy_name: str, seed: int, cfg: EnvConfig, title: str):
    env = FramedEnv(cfg)
    ep = run_episode(env, load_policy(policy_name, cfg), seed, render=True)
    env.close()
    frames = []
    for i, f in enumerate(ep.frames):
        status = (
            ""
            if i < len(ep.frames) - 1
            else {"success": "  -  success", "timeout": "  -  timeout", "failure": "  -  box lost"}[ep.outcome]
        )
        frames.append(label(f, title, f"t = {i * cfg.control_dt:.2f} s{status}"))
    return frames, ep


def tile(rows: list[list[np.ndarray]]) -> np.ndarray:
    return np.concatenate([np.concatenate(r, axis=1) for r in rows], axis=0)


def side_by_side(policies, seed, cfg, out_gif: Path, out_mp4: Path | None):
    clips = [episode_frames(p, seed, cfg, LABELS.get(p, p))[0] for p in policies]
    n = max(len(c) for c in clips) + 12  # hold the last frame
    clips = [c + [c[-1]] * (n - len(c)) for c in clips]
    cols = 3 if len(clips) > 4 else 2
    blank = np.full_like(clips[0][0], 255)
    frames = []
    for t in range(n):
        cells = [c[t] for c in clips]
        cells += [blank] * (-len(cells) % cols)
        frames.append(tile([cells[i : i + cols] for i in range(0, len(cells), cols)]))
    write(frames, out_gif, out_mp4)


def write(frames, out_gif: Path, out_mp4: Path | None, fps: int = 25):
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    small = [np.asarray(Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2))) for f in frames[::2]]
    imageio.mimsave(out_gif, small, duration=2 / fps * 1000, loop=0)
    if out_mp4 is not None:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out_mp4, frames, fps=fps, macro_block_size=8)
    print(f"-> {out_gif}" + (f", {out_mp4}" if out_mp4 else ""))


def evolution(seed, cfg, out_gif: Path, out_mp4: Path | None, algo: str = "ppo"):
    snaps = sorted((CHECKPOINTS / f"{algo}_snapshots").glob("step_*.pt"))
    if not snaps:
        raise SystemExit(f"no snapshots in checkpoints/{algo}_snapshots (train first)")
    clips = []
    for s in snaps:
        steps = int(s.stem.split("_")[1])
        frames, _ = episode_frames(str(s), seed, cfg, f"{LABELS.get(algo, algo)} after {steps / 1000:.0f}k steps")
        clips.append(frames + [frames[-1]] * 10)
    frames = [f for c in clips for f in c]
    write(frames, out_gif, out_mp4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=TEST_SEEDS + 15)
    ap.add_argument("--ood", action="store_true")
    ap.add_argument("--evolution", action="store_true")
    ap.add_argument("--policies", nargs="*", default=["expert", "bc", "dagger", "ppo", "sac_her"])
    args = ap.parse_args()
    cfg = ood_config() if args.ood else EnvConfig()
    suffix = "_ood" if args.ood else ""
    if args.evolution:
        evolution(
            args.seed,
            cfg,
            ROOT / f"results/ppo_evolution{suffix}.gif",
            ROOT / f"results/videos/ppo_evolution{suffix}.mp4",
        )
        return
    pols = [p for p in args.policies if p == "expert" or (CHECKPOINTS / f"{p}.pt").exists()]
    side_by_side(
        pols, args.seed, cfg, ROOT / f"results/comparison{suffix}.gif", ROOT / f"results/videos/comparison{suffix}.mp4"
    )


if __name__ == "__main__":
    main()
