from env import PandaPushEnv, ood_config
from env.rollout import run_episode
from env.seeds import TEST_SEEDS
from expert import PushExpert


def test_expert_solves_most_episodes():
    env = PandaPushEnv()
    eps = [run_episode(env, PushExpert(), TEST_SEEDS + i) for i in range(20)]
    assert sum(e.success for e in eps) >= 18


def test_expert_is_stateless():
    """DAgger needs an expert that can be queried in arbitrary states."""
    env = PandaPushEnv(ood_config())
    obs, _ = env.reset(seed=1)
    a1 = PushExpert()(obs)
    a2 = PushExpert()(obs)
    assert (a1 == a2).all()
