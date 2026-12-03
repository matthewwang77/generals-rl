import numpy as np
import torch
import torch.nn as nn
from .engine import N_DIRS, P1, P2, DIRS


def _device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def generate_dataset(env_factory, agent_factory, opponent_factory, games=200, path=None, max_steps=2000):
    """Record (state, action) for the agent (P1) playing against the opponent (P2).

    Clones from the deployment distribution (agent vs opponent) so the policy
    sees winning captures; capped because some pairings do not terminate.
    """
    xs, ys = [], []
    for g in range(games):
        env = env_factory()
        agent = agent_factory()
        opp = opponent_factory()
        steps = 0
        while not env.done and steps < max_steps:
            p = env.current_player()
            if p == P1:
                a = agent.act(env)
                if a is not None:
                    xs.append(env.to_channels(p))
                    ys.append(a)
            else:
                a = opp.act(env)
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


def fit(X, y, epochs=10, size=10, device=None):
    """Train PolicyNet on in-memory (X, y); returns the model on CPU."""
    device = device or _device()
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
        print(f"  epoch {ep} loss {tot / n:.4f}")
    return model.to("cpu")


def train(data_path, epochs=10, out="model.pt", device=None):
    d = np.load(data_path)
    X, y = d["X"], d["y"]
    model = fit(X, y, epochs=epochs, size=int(X.shape[2]), device=device)
    torch.save(model.state_dict(), out)
    return model


class PolicyAgent:
    def __init__(self, model, size=10):
        self.model = model
        self.model.eval()
        self.size = size

    def act(self, env):
        p = env.current_player()
        enemy = P1 if p == P2 else P2
        acts = env.legal_actions()
        if not acts:
            return None
        n = self.size
        # Winning-move override: never throw away a capture of the enemy general.
        for a in acts:
            d = a % N_DIRS
            idx = a // N_DIRS
            r, c = idx // n, idx % n
            dr, dc = DIRS[d]
            rr, cc = r + dr, c + dc
            if (env.owner[rr, cc] == enemy and env.general[rr, cc]
                    and env.army[r, c] // 2 > env.army[rr, cc]):
                return a
        x = torch.from_numpy(env.to_channels(p)).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x)[0].numpy()
        mask = np.full(self.size * self.size * N_DIRS, -1e9, dtype=np.float32)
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


def _rollout(agent, expert, opponent_factory, size, games, max_steps, seed_base):
    """Roll out the current policy (P1) vs opponent, labeling visited states with expert."""
    from .engine import Env

    xs, ys = [], []
    for g in range(games):
        env = Env(size=size, seed=seed_base + g)
        opp = opponent_factory()
        steps = 0
        while not env.done and steps < max_steps:
            p = env.current_player()
            if p == P1:
                a = agent.act(env)
                ea = expert.act(env)
                if ea is not None:
                    xs.append(env.to_channels(p))
                    ys.append(ea)
                env.step(a)  # step the policy's action to stay on-policy
            else:
                env.step(opp.act(env))
            steps += 1
    if not xs:
        return (np.zeros((0, 6, size, size), dtype=np.float32),
                np.zeros((0,), dtype=np.int64))
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)


def dagger(expert, opponent_factory, size=10, games=6, iterations=5, epochs=6,
           rollouts=8, max_steps=8000, seed=0):
    """DAgger: aggregate the policy's own visited states with expert labels, retrain.

    Fixes behavior-cloning distribution drift: after seeding with expert
    demonstrations, each iteration rolls out the current policy, labels the
    states it actually reached with the expert's action, and retrains.
    """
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
        policy = fit(X, y, epochs=epochs, size=size)
        agent = PolicyAgent(policy, size=size)
        nx, ny = _rollout(agent, expert, opponent_factory, size, rollouts,
                          max_steps, seed + 1000 + it * rollouts)
        if nx.shape[0]:
            Xs.append(nx)
            ys.append(ny)
    return policy
