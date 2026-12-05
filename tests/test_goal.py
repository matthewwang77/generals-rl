import numpy as np
import torch
from generals.engine import Env, P1, P2
from generals.goal import GoalNet, to_goal_channels, goal_act, scripted_plan


def test_goal_channels_shape_and_mark():
    env = Env(size=5, seed=0)
    ch = to_goal_channels(env, P1, (2, 2))
    assert ch.shape == (8, 5, 5)
    assert ch[7, 2, 2] == 1.0  # 目标格被标记
    assert ch[7, 0, 0] == 0.0


def test_goal_net_forward():
    net = GoalNet(size=5)
    x = torch.zeros(2, 8, 5, 5)
    out = net(x)
    assert out.shape == (2, 5 * 5 * 4)


def test_goal_act_is_legal():
    env = Env(size=5, seed=0)
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.general[1, 1] = True
    net = GoalNet(size=5)
    a = goal_act(net, env, P1, (1, 2))
    assert a is None or a in env.legal_actions(P1)
