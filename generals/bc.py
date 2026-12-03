import numpy as np
import torch
import torch.nn as nn
from .engine import N_DIRS


def _device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def generate_dataset(env_factory, bot_factory, games=200, path=None, max_steps=2000):
    """Self-play the bot against itself, recording (state, action) per decision.

    Capped per game because self-play does not reliably terminate (armies
    inflate unboundedly); truncated games still yield valid training samples.
    """
    xs, ys = [], []
    for g in range(games):
        env = env_factory()
        bot = bot_factory()
        steps = 0
        while not env.done and steps < max_steps:
            p = env.current_player()
            a = bot.act(env)
            if a is not None:
                xs.append(env.to_channels(p))
                ys.append(a)
            env.step(a)
            steps += 1
    X = np.stack(xs).astype(np.float32)
    y = np.array(ys, dtype=np.int64)
    if path is not None:
        np.savez(path, X=X, y=y)
    return X, y


class PolicyNet(nn.Module):
    def __init__(self, size=10):
        super().__init__()
        self.n_actions = size * size * N_DIRS
        self.net = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * size * size, 256), nn.ReLU(),
            nn.Linear(256, self.n_actions),
        )

    def forward(self, x):
        return self.net(x)


def train(data_path, epochs=10, out="model.pt", device=None):
    device = device or _device()
    d = np.load(data_path)
    X, y = d["X"], d["y"]
    size = int(X.shape[2])
    model = PolicyNet(size=size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)
    for ep in range(epochs):
        tot, n = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
            n += len(yb)
        print(f"epoch {ep} loss {tot / n:.4f}")
    model = model.to("cpu")
    torch.save(model.state_dict(), out)
    return model


class PolicyAgent:
    def __init__(self, model, size=10):
        self.model = model
        self.model.eval()
        self.size = size

    def act(self, env):
        p = env.current_player()
        x = torch.from_numpy(env.to_channels(p)).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x)[0].numpy()
        mask = np.full(self.size * self.size * N_DIRS, -1e9, dtype=np.float32)
        acts = env.legal_actions()
        if not acts:
            return None
        mask[acts] = 0.0
        return int(np.argmax(logits + mask))


def evaluate(model, games=50, opponent="random", size=10, seed=0, max_steps=2000):
    from .bots import RandomBot, BaselineBot
    from .play import play_game
    from .engine import Env, P1

    agent = PolicyAgent(model, size)
    wins = 0
    for g in range(games):
        env = Env(size=size, seed=seed + g)
        other = RandomBot(seed=seed + g) if opponent == "random" else BaselineBot(seed=seed + g)
        if play_game(env, agent, other, max_steps=max_steps) == P1:
            wins += 1
    return wins / games
