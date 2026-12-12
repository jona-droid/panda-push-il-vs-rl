"""All task parameters in one place. Units: metres, seconds, kilograms."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class RewardConfig:
    """Dense reward used by PPO. SAC+HER uses the sparse reward (0 on success, -1 otherwise)."""

    progress: float = 10.0  # per metre the box gets closer to the goal (potential-based shaping)
    reach: float = 2.0  # per metre the pusher gets closer to the box (potential-based shaping)
    success: float = 5.0  # terminal bonus
    failure: float = -5.0  # box leaves the table area or tips over
    time: float = -0.01  # per step


@dataclass(frozen=True)
class EnvConfig:
    # Control: 25 Hz end-effector velocity commands, physics at 500 Hz.
    frame_skip: int = 20
    max_steps: int = 150  # 6 s episodes
    max_ee_speed: float = 0.3  # m/s, |action| = 1 per axis
    max_lead: float = 0.03  # max distance between commanded target and measured tip (anti wind-up)
    push_height: float = 0.012  # height of the pusher tip above the table

    # End-effector workspace (the commanded target is clipped to this box).
    ee_x: tuple[float, float] = (0.25, 0.78)
    ee_y: tuple[float, float] = (-0.32, 0.32)

    # Initial conditions.
    ee_start_x: tuple[float, float] = (0.30, 0.38)
    ee_start_y: tuple[float, float] = (-0.15, 0.15)
    box_x: tuple[float, float] = (0.45, 0.62)
    box_y: tuple[float, float] = (-0.18, 0.18)
    goal_x: tuple[float, float] = (0.38, 0.70)
    goal_y: tuple[float, float] = (-0.24, 0.24)
    goal_distance: tuple[float, float] = (0.10, 0.22)

    # Physical properties, randomised per episode.
    box_half_size: float = 0.025
    box_mass: tuple[float, float] = (0.10, 0.30)
    box_friction: tuple[float, float] = (0.30, 0.50)

    success_threshold: float = 0.03  # box centre within 3 cm of the goal
    table_x: tuple[float, float] = (0.15, 0.90)  # box outside this area -> failure
    table_y: tuple[float, float] = (-0.45, 0.45)

    obs_noise: float = 0.0  # std of Gaussian noise added to measured positions (m), robustness ablation
    reward_type: str = "dense"  # "dense" or "sparse"
    reward: RewardConfig = field(default_factory=RewardConfig)

    @property
    def control_dt(self) -> float:
        return 0.002 * self.frame_skip


def ood_config(base: EnvConfig | None = None) -> EnvConfig:
    """Held-out *configuration* split: heavier, grippier box and longer pushes than anything seen in training."""
    base = base or EnvConfig()
    return replace(base, box_mass=(0.40, 0.60), box_friction=(0.60, 0.80), goal_distance=(0.22, 0.30))
