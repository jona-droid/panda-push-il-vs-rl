"""Differential inverse kinematics for the Panda (damped least squares with a posture task in the null space).

The policy outputs a 2-D Cartesian velocity of the pusher tip. Inverse kinematics runs on a *kinematic copy*
of the model (its own MjData), so solving never disturbs the physics state; the resulting joint configuration is
sent to the Panda's joint position actuators, which track it through the simulated dynamics and contacts.
"""

from __future__ import annotations

import mujoco
import numpy as np

HOME_Q = np.array([0.0, 0.3, 0.0, -2.2, 0.0, 2.5, 0.785])  # pusher pointing down above the table
DOWN = np.array([0.0, 0.0, -1.0])


class PusherIK:
    def __init__(self, model: mujoco.MjModel, site: str = "pusher_tip", damping: float = 0.05):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = model.site(site).id
        self.attach_id = model.site("attachment_site").id
        self.damping = damping
        self.qlo = model.jnt_range[:7, 0].copy()
        self.qhi = model.jnt_range[:7, 1].copy()
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    def forward(self, q: np.ndarray) -> np.ndarray:
        self.data.qpos[:7] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site_id].copy()

    def solve(self, q: np.ndarray, target: np.ndarray, iters: int = 2, posture_gain: float = 0.05) -> np.ndarray:
        """A few DLS steps from `q` towards tip position `target` with the rod kept vertical."""
        q = q.copy()
        for _ in range(iters):
            self.data.qpos[:7] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            pos = self.data.site_xpos[self.site_id]
            rod_axis = self.data.site_xmat[self.attach_id].reshape(3, 3)[:, 2]  # flange z axis
            err = np.concatenate([target - pos, np.cross(rod_axis, DOWN)])
            mujoco.mj_jacSite(self.model, self.data, self._jp, self._jr, self.site_id)
            jac = np.vstack([self._jp[:, :7], self._jr[:, :7]])
            jjt = jac @ jac.T + self.damping**2 * np.eye(6)
            dq = jac.T @ np.linalg.solve(jjt, err)
            # Null-space posture task keeps the elbow away from joint limits.
            pinv = jac.T @ np.linalg.solve(jjt, np.eye(6))
            dq += (np.eye(7) - pinv @ jac) @ (posture_gain * (HOME_Q - q))
            q = np.clip(q + dq, self.qlo, self.qhi)
        return q

    def solve_full(self, target: np.ndarray, q0: np.ndarray = HOME_Q, iters: int = 200) -> np.ndarray:
        """Converged IK solution, used to place the arm at reset."""
        return self.solve(q0, target, iters=iters)
