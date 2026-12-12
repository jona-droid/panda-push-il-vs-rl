"""Disjoint seed ranges: no test configuration is ever seen during training or model selection."""

DEMO_SEEDS = 0  # expert demonstrations for behaviour cloning
DAGGER_SEEDS = 100_000  # DAgger rollouts
RL_TRAIN_SEEDS = 300_000  # environment seeds for PPO / SAC workers
VALIDATION_SEEDS = 200_000  # checkpoint selection (BC, DAgger, PPO, SAC)
TEST_SEEDS = 1_000_000  # final benchmark only (in-distribution and OOD)


def seed_range(base: int, n: int) -> list[int]:
    return list(range(base, base + n))
