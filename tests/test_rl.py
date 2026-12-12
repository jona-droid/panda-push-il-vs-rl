"""The exported checkpoints must reproduce SB3's deterministic actions exactly."""

from dataclasses import replace

import numpy as np
import torch
from stable_baselines3 import PPO, SAC, HerReplayBuffer

from env import EnvConfig, PandaPushEnv, make_env
from env.wrappers import flatten_goal_obs
from rl.export import ppo_to_mlp, sac_to_mlp
from rl.features import FlatGoalExtractor


def test_ppo_export_matches_sb3():
    env = make_env()
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.ReLU),
        device="cpu",
        seed=0,
    )
    net = ppo_to_mlp(model)
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        a_sb3, _ = model.predict(obs, deterministic=True)
        a_ours = net.act(torch.as_tensor(obs)[None])[0].numpy()
        np.testing.assert_allclose(a_sb3, a_ours, atol=1e-5)


def test_sac_export_and_extractor_match():
    env = PandaPushEnv(replace(EnvConfig(), reward_type="sparse"))
    model = SAC(
        "MultiInputPolicy",
        env,
        replay_buffer_class=HerReplayBuffer,
        learning_starts=10,
        policy_kwargs=dict(
            features_extractor_class=FlatGoalExtractor, net_arch=[256, 256], activation_fn=torch.nn.ReLU
        ),
        device="cpu",
        seed=0,
    )
    net = sac_to_mlp(model)
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        torch_obs = {k: torch.as_tensor(v)[None] for k, v in obs.items()}
        feats = FlatGoalExtractor(env.observation_space)(torch_obs)[0].numpy()
        np.testing.assert_allclose(feats, flatten_goal_obs(obs), atol=1e-6)
        a_sb3, _ = model.predict(obs, deterministic=True)
        a_ours = net.act(torch.as_tensor(flatten_goal_obs(obs))[None])[0].numpy()
        np.testing.assert_allclose(a_sb3, a_ours, atol=1e-5)
