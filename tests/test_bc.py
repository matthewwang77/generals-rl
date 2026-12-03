import numpy as np
import torch
from generals.engine import Env, P1, P2, EMPTY, DIRS, N_DIRS, N_MOVES
from generals.bots import BaselineBot, RandomBot
from generals import bc


def test_dataset_shapes():
    X, y = bc.generate_dataset(
        lambda: Env(size=10, seed=0),
        lambda: BaselineBot(seed=0),
        lambda: RandomBot(seed=1),
        games=2, max_steps=200,
    )
    assert X.ndim == 4 and X.shape[1:] == (6, 10, 10)
    assert y.shape == (X.shape[0],)
    assert X.shape[0] > 0
    assert y.min() >= 0 and y.max() < bc.n_actions(10)


def test_policy_net_forward_shape():
    model = bc.PolicyNet(size=10)
    x = torch.zeros(2, 6, 10, 10)
    out = model(x)
    assert out.shape == (2, bc.n_actions(10))


def test_train_reduces_loss(tmp_path):
    X, y = bc.generate_dataset(
        lambda: Env(size=10, seed=1),
        lambda: BaselineBot(seed=2),
        lambda: RandomBot(seed=3),
        games=4, max_steps=300,
    )
    data_path = tmp_path / "d.npz"
    np.savez(data_path, X=X, y=y)
    model = bc.train(str(data_path), epochs=8, out=str(tmp_path / "m.pt"))
    model.eval()
    logits = model(torch.from_numpy(X))
    pred = logits.argmax(1)
    acc = (pred == torch.from_numpy(y)).float().mean().item()
    assert acc > 0.2  # chance on 800 actions is ~0.1%; this just proves it learned


def test_policy_agent_captures_free_general():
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
    a = agent.act(env, P1)
    assert a is not None
    mt = a % N_MOVES
    idx = a // N_MOVES
    d = idx % N_DIRS
    src = idx // N_DIRS
    r, c = src // 10, src % 10
    rr, cc = r + DIRS[d][0], c + DIRS[d][1]
    assert (r, c) == (1, 1) and (rr, cc) == (1, 2)


def test_policy_agent_always_legal():
    model = bc.PolicyNet(size=10)
    agent = bc.PolicyAgent(model, size=10)
    env = Env(size=10, seed=0)
    r = RandomBot(seed=1)
    for _ in range(100):
        if env.done:
            break
        a1 = agent.act(env, P1)
        a2 = r.act(env, P2)
        assert a1 is None or a1 in env.legal_actions(P1)
        env.step(a1, a2)
