import numpy as np
from gymnasium.utils.env_checker import check_env

from env import EnvConfig, PandaPushEnv, make_env, ood_config
from env.scenario import sample_scenario
from env.seeds import DAGGER_SEEDS, DEMO_SEEDS, RL_TRAIN_SEEDS, TEST_SEEDS, VALIDATION_SEEDS


def test_gymnasium_api():
    check_env(PandaPushEnv(), skip_render_check=True)
    check_env(make_env(), skip_render_check=True)


def test_reset_is_deterministic_and_places_objects():
    env = PandaPushEnv()
    o1, _ = env.reset(seed=123)
    sc = env.scenario
    np.testing.assert_allclose(env.box_pos[:2], sc.box_xy, atol=1e-9)
    np.testing.assert_allclose(env.tip_pos[:2], sc.ee_start, atol=2e-3)  # IK converged
    o2, _ = env.reset(seed=123)
    for k in o1:
        np.testing.assert_array_equal(o1[k], o2[k])


def test_ik_tracks_velocity_commands():
    env = PandaPushEnv()
    env.reset(seed=0)
    start = env.tip_pos
    for _ in range(15):
        env.step([0.0, 1.0])
    for _ in range(10):
        env.step([0.0, 0.0])
    moved = env.tip_pos - start
    expected = 15 * env.cfg.max_ee_speed * env.cfg.control_dt
    assert 0.8 * expected < moved[1] < 1.05 * expected  # small loss when the anti wind-up leash saturates
    assert abs(moved[0]) < 0.01
    assert abs(env.tip_pos[2] - env.cfg.push_height) < 0.005  # stays at pushing height


def test_sparse_reward_is_vectorised():
    env = PandaPushEnv()
    ag = np.array([[0.5, 0.0], [0.5, 0.0]])
    dg = np.array([[0.5, 0.01], [0.5, 0.2]])
    np.testing.assert_array_equal(env.compute_reward(ag, dg, {}), [0.0, -1.0])


def test_scenarios_respect_config_and_ood_shifts_distribution():
    rng = np.random.default_rng(0)
    cfg, ood = EnvConfig(), ood_config()
    for _ in range(200):
        s = sample_scenario(rng, cfg)
        d = np.linalg.norm(s.goal - s.box_xy)
        assert cfg.goal_distance[0] - 1e-9 <= d <= cfg.goal_distance[1] + 1e-9
        assert cfg.box_mass[0] <= s.box_mass <= cfg.box_mass[1]
    so = sample_scenario(rng, ood)
    assert so.box_mass >= ood.box_mass[0] > cfg.box_mass[1]


def test_seed_ranges_are_disjoint():
    bases = sorted([DEMO_SEEDS, DAGGER_SEEDS, VALIDATION_SEEDS, RL_TRAIN_SEEDS, TEST_SEEDS])
    assert all(b - a >= 100_000 for a, b in zip(bases, bases[1:], strict=False))


def test_heavy_box_contacts_are_stable():
    """Regression test: changing the box mass without mj_setConst made contacts explode."""
    from env.rollout import run_episode
    from expert import PushExpert

    env = PandaPushEnv(ood_config())
    for seed in range(3):
        ep = run_episode(env, PushExpert(), seed)
        assert ep.final_distance < 0.5
