import numpy as np
import torch
from generals.engine import Env, P1, P2, EMPTY, DIRS, N_DIRS
from generals.bots import BaselineBot, RandomBot
from generals import bc


def test_dataset_shapes():
    X, y = bc.generate_dataset(
        lambda: Env(size=10, seed=0),
        lambda: BaselineBot(seed=0),
        lambda: RandomBot(seed=1),
        games=2, max_steps=8000,
    )
    assert X.ndim == 4 and X.shape[1:] == (6, 10, 10)
    assert y.shape == (X.shape[0],)
    assert X.shape[0] > 0
    assert y.min() >= 0 and y.max() < 10 * 10 * 4


def test_policy_net_forward_shape():
    model = bc.PolicyNet(size=10)
    x = torch.zeros(2, 6, 10, 10)
    out = model(x)
    assert out.shape == (2, 10 * 10 * 4)


def test_train_reduces_loss(tmp_path):
    X, y = bc.generate_dataset(
        lambda: Env(size=10, seed=1),
        lambda: BaselineBot(seed=2),
        lambda: RandomBot(seed=3),
        games=4, max_steps=8000,
    )
    data_path = tmp_path / "d.npz"
    np.savez(data_path, X=X, y=y)
    model = bc.train(str(data_path), epochs=8, out=str(tmp_path / "m.pt"))
    model.eval()
    logits = model(torch.from_numpy(X))
    pred = logits.argmax(1)
    acc = (pred == torch.from_numpy(y)).float().mean().item()
    assert acc > 0.4


def test_policy_agent_captures_free_general():
    # The winning-move override must capture a free enemy general regardless of
    # network weights (use an untrained net).
    model = bc.PolicyNet(size=10)
    agent = bc.PolicyAgent(model, size=10)
    env = Env(size=10, seed=0)
    env.owner[:] = EMPTY
    env.army[:] = 0
    env.city[:] = False
    env.general[:] = False
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.general[1, 1] = True
    env.owner[1, 2] = P2
    env.army[1, 2] = 1
    env.general[1, 2] = True
    env.turn = 0
    env.done = False
    env.winner = None
    expected = (1 * 10 + 1) * N_DIRS + DIRS.index((0, 1))
    assert agent.act(env) == expected


def test_policy_agent_always_legal():
    model = bc.PolicyNet(size=10)
    agent = bc.PolicyAgent(model, size=10)
    env = Env(size=10, seed=0)
    other = RandomBot(seed=1)
    for _ in range(100):
        if env.done:
            break
        p = env.current_player()
        if p == P1:
            a = agent.act(env)
            assert a is None or a in env.legal_actions()
            env.step(a)
        else:
            env.step(other.act(env))
