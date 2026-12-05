import numpy as np
import torch
from generals.engine import Env, P1, P2
from generals.hrl import HighLevelNet, intent_to_tile, sample_intent, INTENTS, N_INTENTS


def test_high_level_net_forward():
    net = HighLevelNet(size=5)
    x = torch.zeros(2, 7, 5, 5)
    assert net(x).shape == (2, N_INTENTS)


def test_intent_to_tile_maps_to_valid_tiles():
    env = Env(size=5, seed=0)
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.general[1, 1] = True
    # attack 目标应是敌方将军位置 (n-2, n-2)
    t = intent_to_tile(env, P1, "attack")
    assert t == (3, 3)
    # gather 目标应是己方最大一股兵 (1,1)
    t = intent_to_tile(env, P1, "gather")
    assert t == (1, 1)


def test_sample_intent_returns_valid_index():
    net = HighLevelNet(size=5)
    env = Env(size=5, seed=0)
    idx, probs = sample_intent(net, env, P1, np.random.default_rng(0))
    assert 0 <= idx < N_INTENTS
    assert len(probs) == N_INTENTS
