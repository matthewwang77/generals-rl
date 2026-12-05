import numpy as np
import torch
from generals.az import AZNet, MCTS
from generals.engine import Env, P1, P2, EMPTY
from generals import az


def test_aznet_forward_shapes():
    net = AZNet(size=10)
    x = torch.zeros(2, 7, 10, 10)
    policy, value = net(x)
    assert policy.shape == (2, 400)
    assert value.shape == (2,)  # 线性价值头（密集回报），不再限制在 [-1,1]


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


def test_score_hides_enemy_general_distance():
    """迷雾下 _score 不得使用「离敌方将军距离」——奖励信号必须与网络可见信息一致。"""
    env = Env(size=10, seed=0)
    env.owner[:] = EMPTY
    env.army[:] = 0
    env.city[:] = False
    env.general[:] = False
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.general[1, 1] = True
    env.owner[8, 8] = P2
    env.army[8, 8] = 10
    env.general[8, 8] = True
    # 敌方将军 (8,8) 看不见 → 分数不含距离项：biggest(10) + 20*0 = 10
    assert az._score(env, P1) == 10
    # 把 P1 一格放到将军旁，看见后距离项才生效 → 分数应下降
    env.owner[7, 8] = P1
    env.army[7, 8] = 1
    assert az._score(env, P1) < 10


def test_self_play_and_train():
    net = AZNet(size=10)
    env_factory = lambda: Env(size=10, seed=0, max_turns=25)
    examples = az.self_play(net, env_factory, n_games=1, n_sims=3, size=10)
    assert len(examples) > 0
    for ch, p, z in examples:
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
