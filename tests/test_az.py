import numpy as np
import torch
from generals.az import AZNet, MCTS
from generals.engine import Env, P1
from generals import az


def test_aznet_forward_shapes():
    net = AZNet(size=10)
    x = torch.zeros(2, 7, 10, 10)
    policy, value = net(x)
    assert policy.shape == (2, 400)
    assert value.shape == (2,)
    assert (value >= -1).all() and (value <= 1).all()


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
