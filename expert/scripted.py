"""Scripted pushing expert.

Stateless: the action is a function of the current observation only, so DAgger can query it in any state the
learner visits. It reads exactly the information the learned policies get (pusher tip, box pose, goal), no
privileged simulator state.

Strategy (classic "push along the line of centres"):
1. Push direction u = (goal - box) / |goal - box|. The pre-push point sits behind the box: p_pre = box - d u.
2. Approach: orbit the box on a safe circle until the tip is within a cone behind it, then drive to p_pre.
3. Push: once the tip is behind the box and roughly on the line, move along u while steering laterally so that
   tip, box and goal stay collinear (the box drifts sideways and rotates when pushed off-centre).
4. Slow down near the goal so the box does not overshoot after contact is lost.
"""

from __future__ import annotations

import numpy as np

from env.config import EnvConfig


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros_like(v)


class PushExpert:
    def __init__(
        self,
        cfg: EnvConfig | None = None,
        standoff: float = 0.055,  # pre-push distance behind the box centre
        orbit_radius: float = 0.075,  # go around the box on this circle (box corner + pusher radius = 0.05)
        orbit_speed: float = 1.0,
        approach_cone: float = 0.45,  # rad: close in on the pre-push point once within this angle of it
        gain: float = 12.0,  # P-gain from position error (m) to normalised velocity
        lateral_gain: float = 2.5,
        align_tol: float = 0.02,
    ):
        self.cfg = cfg or EnvConfig()
        self.standoff = standoff
        self.orbit_radius = orbit_radius
        self.orbit_speed = orbit_speed
        self.approach_cone = approach_cone
        self.gain = gain
        self.lateral_gain = lateral_gain
        self.align_tol = align_tol

    def reset(self) -> None:  # stateless; kept for the common policy interface
        pass

    def __call__(self, obs: dict) -> np.ndarray:
        o = np.asarray(obs["observation"], dtype=np.float64)
        tip, box = o[0:2], o[4:6]
        goal = np.asarray(obs["desired_goal"], dtype=np.float64)
        to_goal = goal - box
        dist_goal = np.linalg.norm(to_goal)
        u = _unit(to_goal)
        n = np.array([-u[1], u[0]])
        rel = tip - box
        along, across = rel @ u, rel @ n

        pre = box - self.standoff * u
        behind = along < -0.035 and abs(across) < self.align_tol + 0.01

        if behind:
            # Push: advance along u, correct the lateral offset so tip-box-goal stay aligned.
            speed = np.clip(dist_goal / 0.06, 0.25, 1.0)
            cmd = speed * u - self.lateral_gain * across * n / 0.05 * 0.5
            cmd += 4.0 * (-self.standoff - along) * u * (along > -self.standoff)  # stay in contact, not inside
            return np.clip(cmd, -1, 1).astype(np.float32)

        # Approach: orbit around the box at a safe radius until the tip is behind it, then close in.
        radius = np.linalg.norm(rel)
        phi = np.arctan2(rel[1], rel[0])
        phi_star = np.arctan2(-u[1], -u[0])
        dphi = (phi_star - phi + np.pi) % (2 * np.pi) - np.pi
        if abs(dphi) < self.approach_cone:
            cmd = self.gain * (pre - tip)
        else:
            r_err = self.orbit_radius - radius
            radial = rel / max(radius, 1e-6)
            tangential = np.sign(dphi) * np.array([-radial[1], radial[0]])
            cmd = self.orbit_speed * tangential + self.gain * r_err * radial
        return np.clip(cmd, -1, 1).astype(np.float32)
