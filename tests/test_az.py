import numpy as np
import torch
from generals.az import AZNet, MCTS
from generals.engine import Env, P1, P2, EMPTY
from generals import az


def test_aznet_forward_shapes():
    net = AZNet(size=10)
    x = torch.zeros(2, 7, 10, 10)
    policy, win, adv = net(x)
    assert policy.shape == (2, 400)
    assert win.shape == (2,)     # tanh → [-1, 1]
    assert adv.shape == (2,)     # 线性优势头（可任意值）
    assert float(win.detach().abs().max()) <= 1.0


def test_mcts_returns_valid_policy():
    net = AZNet(size=10)
    mcts = MCTS(net, n_sims=10, size=10)
    env = Env(size=10, seed=0)
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.general[1, 1] = True
    env.move_seq = 0
    probs = mcts.search(env)
    assert probs is not None
    assert abs(probs.sum() - 1.0) < 1e-5
    legal = set(env.legal_actions(P1))
    for a in range(400):
        if a not in legal:
            assert probs[a] == 0.0


def test_mcts_prefers_winning_move():
    """MCTS 应该给「一步吃将军」的走法最高访问概率（验证价值符号约定）。"""
    net = AZNet(size=10)
    mcts = MCTS(net, n_sims=30, size=10)
    env = Env(size=10, seed=0)
    env.owner[:] = EMPTY
    env.army[:] = 0
    env.city[:] = False
    env.general[:] = False
    env.owner[1, 1] = P1
    env.army[1, 1] = 20
    env.general[1, 1] = True
    env.owner[1, 2] = P2
    env.army[1, 2] = 1
    env.general[1, 2] = True
    env.turn = 0
    env.move_seq = 0
    env.done = False
    env.winner = None
    probs = mcts.search(env)
    win_action = (1 * 10 + 1) * 4 + 3  # (1,1) 往右 = 方向 3 (right)
    assert probs[win_action] == probs.max()


def test_score_rewards_approaching_enemy_general():
    """Φ 应奖励「靠近敌方将军」（其位置是固定已知常量，不是迷雾隐藏信息）。"""
    env = Env(size=10, seed=0)
    env.owner[:] = EMPTY
    env.army[:] = 0
    env.city[:] = False
    env.general[:] = False
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.general[1, 1] = True
    env.owner[8, 8] = P2
    env.army[8, 8] = 1
    env.general[8, 8] = True
    s_far = az._score(env, P1)
    env.owner[5, 5] = P1
    env.army[5, 5] = 1  # 更靠近 (8,8)
    s_close = az._score(env, P1)
    assert s_close > s_far


def test_score_ignores_hidden_enemy_army():
    """Φ 不依赖敌方隐藏兵力（迷雾真藏的是兵力，不是将军位置）。"""
    env = Env(size=10, seed=0)
    env.owner[:] = EMPTY
    env.army[:] = 0
    env.city[:] = False
    env.general[:] = False
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.general[1, 1] = True
    env.owner[8, 8] = P2
    env.army[8, 8] = 1
    env.general[8, 8] = True
    s1 = az._score(env, P1)
    env.army[8, 8] = 999  # 敌方隐藏兵力变化
    assert az._score(env, P1) == s1


def test_advantage_ignores_hidden_enemy_army():
    """_advantage（价值头训练标签）不得泄漏敌方隐藏兵力（observation-target 一致）。"""
    env = Env(size=10, seed=0)
    env.owner[:] = EMPTY
    env.army[:] = 0
    env.city[:] = False
    env.general[:] = False
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.general[1, 1] = True
    env.owner[8, 8] = P2
    env.army[8, 8] = 1
    env.general[8, 8] = True
    a1 = az._advantage(env, P1)
    env.army[8, 8] = 500  # P1 观测不变，只给 P2 加隐藏兵力
    a2 = az._advantage(env, P1)
    assert a1 == a2


def test_self_play_and_train():
    net = AZNet(size=10)
    env_factory = lambda: Env(size=10, seed=0, max_turns=25)
    examples = az.self_play(net, env_factory, n_games=1, n_sims=3, size=10)
    assert len(examples) > 0
    for ch, p, z, adv in examples:
        assert ch.shape == (7, 10, 10)
        assert p.shape == (400,)
        assert -1.0 <= z <= 1.0
    net2, losses = az.train_az(net, examples, epochs=2, batch_size=32)
    assert losses[-1] < losses[0]  # training reduces loss


def test_train_loop_load(tmp_path):
    # 从已有模型加载（跳过预热），不训练也能跑通
    net = AZNet(size=10)
    path = str(tmp_path / "m.pt")
    torch.save(net.state_dict(), path)
    env_factory = lambda: Env(size=10, seed=0, max_turns=20)
    net2 = az.train_loop(env_factory, n_iters=0, load=path, warm_games=0,
                         size=10, out=str(tmp_path / "o.pt"))
    assert net2 is not None
