import numpy as np
import torch

from env import PandaPushEnv
from env.wrappers import FLAT_DIM, flatten_goal_obs
from models import PolicyMLP, load_checkpoint, save_checkpoint


def test_policy_shapes_and_bounds():
    net = PolicyMLP()
    x = torch.randn(32, FLAT_DIM) * 10
    assert net(x).shape == (32, 2)
    a = net.act(x)
    assert a.abs().max() <= 1.0


def test_checkpoint_roundtrip(tmp_path):
    net = PolicyMLP(squash="tanh")
    save_checkpoint(net, tmp_path / "p.pt", algo="test")
    net2, meta = load_checkpoint(tmp_path / "p.pt")
    x = torch.randn(4, FLAT_DIM)
    torch.testing.assert_close(net.act(x), net2.act(x))
    assert meta["algo"] == "test" and net2.squash == "tanh"


def test_flat_obs_is_normalised():
    env = PandaPushEnv()
    obs, _ = env.reset(seed=3)
    x = flatten_goal_obs(obs)
    assert x.shape == (FLAT_DIM,)
    assert np.abs(x).max() < 5
