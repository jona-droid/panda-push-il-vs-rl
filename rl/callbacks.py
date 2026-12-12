"""Periodic validation on held-out seeds, best-model export and learning-progress snapshots."""

from __future__ import annotations

import csv
import time
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from eval.metrics import evaluate
from models import save_checkpoint


class ValidationCallback(BaseCallback):
    def __init__(
        self, export_fn, val_seeds, out: Path, eval_every: int, snapshots: list[int], algo: str, workers: int = 2
    ):
        super().__init__()
        self.export_fn, self.val_seeds, self.out = export_fn, val_seeds, Path(out)
        self.eval_every, self.snapshots, self.algo, self.workers = eval_every, sorted(snapshots), algo, workers
        self.next_eval, self.best = 0, (-1.0, float("inf"))
        self.t0 = time.time()
        self.snap_dir = self.out.parent / f"{self.out.stem}_snapshots"
        self.csv_path = self.out.parent / f"{self.out.stem}_training.csv"
        self.rows = []

    def _on_training_start(self) -> None:
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self._validate()

    def _on_step(self) -> bool:
        t = self.num_timesteps
        while self.snapshots and t >= self.snapshots[0]:
            save_checkpoint(
                self.export_fn(self.model),
                self.snap_dir / f"step_{self.snapshots.pop(0):08d}.pt",
                algo=self.algo,
                timesteps=t,
            )
        if t >= self.next_eval:
            self._validate()
        return True

    def _on_training_end(self) -> None:
        self._validate()
        save_checkpoint(
            self.export_fn(self.model),
            self.snap_dir / f"step_{self.num_timesteps:08d}.pt",
            algo=self.algo,
            timesteps=self.num_timesteps,
        )

    def _validate(self) -> None:
        t = self.num_timesteps
        self.next_eval = t + self.eval_every
        tmp = self.out.parent / f"{self.out.stem}_current.pt"
        save_checkpoint(self.export_fn(self.model), tmp, algo=self.algo, timesteps=t)
        s, _ = evaluate(str(tmp), self.val_seeds, workers=self.workers)
        key = (s["success_rate"], -s["final_distance_cm_mean"])
        if key > (self.best[0], -self.best[1]):
            self.best = (s["success_rate"], s["final_distance_cm_mean"])
            save_checkpoint(
                self.export_fn(self.model), self.out, algo=self.algo, timesteps=t, val_success=s["success_rate"]
            )
        row = {
            "timesteps": t,
            "wall_s": round(time.time() - self.t0, 1),
            "val_success": s["success_rate"],
            "val_final_distance_cm": round(s["final_distance_cm_mean"], 2),
            "val_failure": s["failure_rate"],
        }
        self.rows.append(row)
        with open(self.csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(self.rows)
        print(row, flush=True)
        tmp.unlink(missing_ok=True)
