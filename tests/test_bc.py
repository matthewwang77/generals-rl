import numpy as np
import torch
from generals.engine import Env, P1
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


def test_policy_agent_beats_random(tmp_path):
    from generals.play import play_game

    X, y = bc.generate_dataset(
        lambda: Env(size=10, seed=3),
        lambda: BaselineBot(seed=4),
        lambda: RandomBot(seed=5),
        games=4, max_steps=8000,
    )
    dpath = tmp_path / "d.npz"
    np.savez(dpath, X=X, y=y)
    model = bc.train(str(dpath), epochs=8, out=str(tmp_path / "m.pt"))
    agent = bc.PolicyAgent(model, size=10)
    wins = 0
    for g in range(10):
        env = Env(size=10, seed=100 + g)
        other = RandomBot(seed=100 + g)
        winner = play_game(env, agent, other, max_steps=10000)
        if winner == P1:
            wins += 1
    assert wins >= 5  # baseline wins ~75% here; a faithful clone clears 50% easily
