import numpy as np
import torch
import torch.nn as nn
from .engine import N_DIRS, P1, P2, DIRS, MOVES_PER_TURN
from .play import play_game


def _device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def n_actions(size):
    return size * size * N_DIRS


def generate_dataset(env_factory, agent_factory, opponent_factory, games=200, path=None, max_steps=2000):
    """Record (state, action) for the agent (P1) playing vs opponent (P2), simultaneous turns."""
    xs, ys = [], []
    for g in range(games):
        env = env_factory()
        agent = agent_factory()
        opp = opponent_factory()
        steps = 0
        while not env.done and steps < max_steps:
            for _ in range(MOVES_PER_TURN):
                a1 = agent.act(env, P1)
                a2 = opp.act(env, P2)
                if a1 is not None:
                    xs.append(env.to_channels(P1))
                    ys.append(a1)
                env.step(a1, a2)
                if env.done:
                    break
            steps += 1
    X = np.stack(xs).astype(np.float32)
    y = np.array(ys, dtype=np.int64)
    if path is not None:
        np.savez(path, X=X, y=y)
    return X, y


class PolicyNet(nn.Module):
    def __init__(self, size=10):
        super().__init__()
        self.n_actions = n_actions(size)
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


def fit(X, y, epochs=10, size=10, device=None):
    device = device or _device()
    model = PolicyNet(size=size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)
    losses = []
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
        losses.append(tot / n)
        print(f"  epoch {ep} loss {tot / n:.4f}")
    return model.to("cpu"), losses


def train(data_path, epochs=10, out="model.pt", device=None):
    d = np.load(data_path)
    X, y = d["X"], d["y"]
    model, _ = fit(X, y, epochs=epochs, size=int(X.shape[2]), device=device)
    torch.save(model.state_dict(), out)
    return model


class PolicyAgent:
    def __init__(self, model, size=10):
        self.model = model
        self.model.eval()
        self.size = size

    def act(self, env, player):
        enemy = P1 if player == P2 else P2
        acts = env.legal_actions(player)
        if not acts:
            return None
        n = self.size
        # Winning-move override: never throw away a capture of the enemy general.
        for a in acts:
            d = a % N_DIRS
            src = a // N_DIRS
            r, c = src // n, src % n
            dr, dc = DIRS[d]
            rr, cc = r + dr, c + dc
            m = env.army[r, c] - 1
            if (env.owner[rr, cc] == enemy and env.general[rr, cc]
                    and m > env.army[rr, cc]):
                return a
        x = torch.from_numpy(env.to_channels(player)).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x)[0].numpy()
        mask = np.full(n_actions(self.size), -1e9, dtype=np.float32)
        mask[acts] = 0.0
        return int(np.argmax(logits + mask))


def evaluate(model, games=50, opponent="random", size=10, seed=0, max_steps=2000):
    from .bots import RandomBot, BaselineBot
    from .engine import Env

    agent = PolicyAgent(model, size)
    wins = 0
    for g in range(games):
        env = Env(size=size, seed=seed + g)
        other = RandomBot(seed=seed + g) if opponent == "random" else BaselineBot(seed=seed + g)
        if play_game(env, agent, other, max_steps=max_steps) == P1:
            wins += 1
    return wins / games


def _rollout(agent, expert, opponent_factory, size, games, max_steps, seed_base):
    from .engine import Env

    xs, ys = [], []
    for g in range(games):
        env = Env(size=size, seed=seed_base + g)
        opp = opponent_factory()
        steps = 0
        while not env.done and steps < max_steps:
            for _ in range(MOVES_PER_TURN):
                a1 = agent.act(env, P1)
                ea = expert.act(env, P1)
                if ea is not None:
                    xs.append(env.to_channels(P1))
                    ys.append(ea)
                a2 = opp.act(env, P2)
                env.step(a1, a2)
                if env.done:
                    break
            steps += 1
    if not xs:
        return (np.zeros((0, 6, size, size), dtype=np.float32),
                np.zeros((0,), dtype=np.int64))
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)


def dagger(expert, opponent_factory, size=10, games=6, iterations=5, epochs=6,
           rollouts=8, max_steps=8000, seed=0):
    from .engine import Env

    env_iter = iter(range(seed, seed + games))
    seed_X, seed_y = generate_dataset(
        lambda: Env(size=size, seed=next(env_iter)),
        lambda: expert,
        opponent_factory,
        games=games, max_steps=max_steps)

    Xs, ys = [seed_X], [seed_y]
    policy = None
    for it in range(iterations):
        X = np.concatenate(Xs, axis=0)
        y = np.concatenate(ys, axis=0)
        print(f"dagger iter {it}: {X.shape[0]} samples")
        policy, _ = fit(X, y, epochs=epochs, size=size)
        agent = PolicyAgent(policy, size=size)
        nx, ny = _rollout(agent, expert, opponent_factory, size, rollouts,
                          max_steps, seed + 1000 + it * rollouts)
        if nx.shape[0]:
            Xs.append(nx)
            ys.append(ny)
    return policy
