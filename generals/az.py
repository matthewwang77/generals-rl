import math
import numpy as np
import torch
import torch.nn as nn
from .engine import N_DIRS
from .bc import n_actions


class AZNet(nn.Module):
    """AlphaZero 网络：f(状态) -> (策略 logits, 价值 ∈ [-1, 1])。"""

    def __init__(self, size=10):
        super().__init__()
        self.n_actions = n_actions(size)
        self.trunk = nn.Sequential(
            nn.Conv2d(7, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * size * size, 256), nn.ReLU(),
        )
        self.policy_head = nn.Linear(256, self.n_actions)
        self.value_head = nn.Linear(256, 1)

    def forward(self, x):
        h = self.trunk(x)
        policy = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)  # 线性价值头（密集回报可以任意值）
        return policy, value


class MCTSNode:
    __slots__ = ('env', 'player', 'action', 'parent', 'N', 'W', 'P', 'children', 'is_terminal')

    def __init__(self, env, player, action, parent):
        self.env = env
        self.player = player
        self.action = action
        self.parent = parent
        self.N = 0
        self.W = 0.0
        self.P = None
        self.children = {}
        self.is_terminal = env.done


class MCTS:
    """AlphaZero 蒙特卡洛树搜索：用网络指导搜索，返回改进后的策略分布。"""

    def __init__(self, net, n_sims=50, c_puct=1.0, size=10):
        self.net = net
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.size = size

    def search(self, env):
        """从 env 出发做 n_sims 次模拟，返回 400 维的策略分布（按访问次数）。"""
        root_player = env.current_player()
        acts = env.legal_actions(root_player)
        if not acts:
            return None
        root = MCTSNode(env.clone(), root_player, None, None)
        for _ in range(self.n_sims):
            node = root
            while not node.is_terminal and node.P is not None:
                node = self._select(node)
            value = self._expand(node)
            self._backup(node, value)
        probs = np.zeros(self.size * self.size * N_DIRS, dtype=np.float32)
        total = sum(c.N for c in root.children.values())
        if total > 0:
            for a in acts:
                if a in root.children:
                    probs[a] = root.children[a].N / total
        return probs

    def _select(self, node):
        acts = node.env.legal_actions(node.player)
        sqrtN = math.sqrt(node.N + 1e-8)
        best_a, best_u = None, -1e9
        for a in acts:
            p = node.P[a]
            if a in node.children:
                child = node.children[a]
                # child.W 存的是「子节点玩家(对方)视角」的价值，取负才是当前玩家视角
                q = -child.W / child.N if child.N > 0 else 0.0
                u = q + self.c_puct * p * sqrtN / (1 + child.N)
            else:
                u = self.c_puct * p * sqrtN
            if u > best_u:
                best_u, best_a = u, a
        if best_a is None:
            return node
        if best_a not in node.children:
            child_env = node.env.clone()
            child_env.step_one(best_a)
            node.children[best_a] = MCTSNode(child_env, child_env.current_player(), best_a, node)
        return node.children[best_a]

    def _expand(self, node):
        if node.is_terminal:
            if node.env.winner is None:
                return 0.0  # draw
            return 1.0 if node.env.winner == node.player else -1.0
        acts = node.env.legal_actions(node.player)
        x = torch.from_numpy(node.env.to_channels(node.player)).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.net(x)
        if not acts:
            node.P = np.zeros(self.size * self.size * N_DIRS, dtype=np.float32)
            node.is_terminal = True  # 无合法着法：停止展开该分支
            return value.item()
        probs = torch.softmax(logits[0], dim=0).numpy()
        masked = np.zeros_like(probs)
        masked[acts] = probs[acts]
        s = masked.sum()
        node.P = masked / s if s > 0 else np.full_like(masked, 1.0 / len(acts))
        return value.item()

    def _backup(self, node, value):
        while node is not None:
            node.N += 1
            node.W += value
            value = -value
            node = node.parent


def sample_action(probs, temp=1.0):
    if temp == 0:
        return int(np.argmax(probs))
    p = np.asarray(probs, dtype=np.float64) ** (1.0 / temp)
    p = p / p.sum()
    return int(np.random.choice(len(p), p=p))


def self_play(net, env_factory, n_games=10, n_sims=25, temp=1.0, size=10):
    """自对弈：当前网络（经 MCTS）自己和自己下，返回 (状态, MCTS 策略, 胜负 z)。"""
    from .engine import P1, P2

    mcts = MCTS(net, n_sims=n_sims, size=size)
    examples = []
    for g in range(n_games):
        env = env_factory()
        states = []
        while not env.done:
            player = env.current_player()
            probs = mcts.search(env)
            if probs is None:
                env.step_one(None)
                continue
            action = sample_action(probs, temp)
            states.append((env.to_channels(player), probs, player))
            env.step_one(action)
        winner = env.winner
        # 和棋时用「兵力优势」做塑形奖励（游戏偏和棋，纯 ±1 让价值头永远学不到信号）
        army1 = int(env.army[env.owner == P1].sum())
        army2 = int(env.army[env.owner == P2].sum())
        for ch, p, player in states:
            if winner is None:
                adv = army1 - army2 if player == P1 else army2 - army1
                z = math.tanh(adv / 100.0)
            else:
                z = 1.0 if winner == player else -1.0
            examples.append((ch, p, z))
    return examples


def train_az(net, examples, epochs=5, batch_size=256, lr=1e-3, device=None):
    """AlphaZero 训练：交叉熵(策略) + MSE(价值)。"""
    from .bc import _device
    device = device or _device()
    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    X = np.stack([e[0] for e in examples]).astype(np.float32)
    P = np.stack([e[1] for e in examples]).astype(np.float32)
    Z = np.array([e[2] for e in examples], dtype=np.float32)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(P), torch.from_numpy(Z))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
    losses = []
    for ep in range(epochs):
        tot, n = 0.0, 0
        for xb, pb, zb in dl:
            xb, pb, zb = xb.to(device), pb.to(device), zb.to(device)
            logits, value = net(xb)
            policy_loss = -torch.sum(pb * torch.log_softmax(logits, dim=-1), dim=-1).mean()
            value_loss = torch.mean((value - zb) ** 2)
            loss = policy_loss + value_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        losses.append(tot / n)
        print(f"  epoch {ep} loss {tot / n:.4f}")
    return net.to("cpu"), losses


class AZAgent:
    """用 MCTS + 网络下棋的智能体（act 接口，可接入 play_game / 评估）。"""

    def __init__(self, net, n_sims=50, temp=0, size=10):
        self.net = net
        self.net.eval()
        self.mcts = MCTS(net, n_sims=n_sims, size=size)
        self.temp = temp
        self.size = size

    def act(self, env, player):
        probs = self.mcts.search(env)
        if probs is None:
            return None
        return sample_action(probs, self.temp)


def evaluate_az(net, opponent_factory, env_factory, n_games=20, n_sims=50, size=10):
    """AZ 智能体（P1）vs 对手（P2），返回 AZ 的胜率。"""
    from .engine import P1

    agent = AZAgent(net, n_sims=n_sims, temp=0, size=size)
    wins = 0
    for g in range(n_games):
        env = env_factory()
        opp = opponent_factory()
        while not env.done:
            player = env.current_player()
            a = agent.act(env, player) if player == P1 else opp.act(env, player)
            env.step_one(a)
        if env.winner == P1:
            wins += 1
    return wins / n_games


def warm_start(net, env_factory, games=50, epochs=5, size=10, device=None):
    """BC 预热：策略头拟合基线 bot 走法；价值头拟合「优势」Φ(p)−Φ(对手)，且双方视角都采。

    关键：价值头必须预测「优势」而不是「己方潜力」——否则 vs_pass 时树只有一层
    （对手无着法），己方走子不改变对手潜力，价值信号对己方所有走法都一样，MCTS
    只能靠（几乎均匀的）策略先验乱走 → 振荡。优势随己方走子变化，才能区分走法。"""
    from .bc import _device
    from .bots import BaselineBot, RandomBot
    from .engine import P1, P2, MOVES_PER_TURN

    device = device or _device()
    Xp, yp, Xv, Zv = [], [], [], []
    for g in range(games):
        env = env_factory()
        agent = BaselineBot(seed=0)
        opp = RandomBot(seed=1)
        while not env.done:
            for _ in range(MOVES_PER_TURN):
                a1 = agent.act(env, P1)
                a2 = opp.act(env, P2)
                if a1 is not None:
                    Xp.append(env.to_channels(P1))
                    yp.append(a1)
                # 价值目标：双方各自视角的优势（full-info 的胜率代理）
                Xv.append(env.to_channels(P1))
                Zv.append(_score(env, P1) - _score(env, P2))
                Xv.append(env.to_channels(P2))
                Zv.append(_score(env, P2) - _score(env, P1))
                env.step(a1, a2)
                if env.done:
                    break
    Xp = np.stack(Xp).astype(np.float32)
    yp = np.array(yp, dtype=np.int64)
    Xv = np.stack(Xv).astype(np.float32)
    Zv = np.array(Zv, dtype=np.float32)
    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    dlp = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xp), torch.from_numpy(yp)),
        batch_size=256, shuffle=True)
    dlv = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xv), torch.from_numpy(Zv)),
        batch_size=256, shuffle=True)
    for ep in range(epochs):
        tot_p = n_p = 0.0
        for xb, yb in dlp:
            xb, yb = xb.to(device), yb.to(device)
            logits, _ = net(xb)
            loss = ce(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_p += loss.item() * len(xb)
            n_p += len(xb)
        tot_v = n_v = 0.0
        for xb, zb in dlv:
            xb, zb = xb.to(device), zb.to(device)
            _, value = net(xb)
            loss = mse(value, zb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_v += loss.item() * len(xb)
            n_v += len(xb)
        print(f"  warmup epoch {ep} policy {tot_p/n_p:.4f} value {tot_v/n_v:.4f}")
    return net.to("cpu")


def _score(env, p):
    """战略潜力 Φ（迷雾一致）：总军力 + 10×城堡 + 4×领地 + 3×战略扩张。

    刻意不含「最大一股兵」——它会诱导 agent 在将军上原地来回攒一股兵（振荡），
    因为来回移动 + 将军产兵会让这一股兵越来越大、Φ 越涨越高。改成奖励「扩张」
    （领地、战略纵深）和「经济」（城堡、总军力），原地振荡就涨不了分。

    所有项只依赖 p 自己可见的信息（自己的格子/城堡/将军），迷雾一致。"""
    from .engine import P1, P2
    mine = env.owner == p
    total_army = int(env.army[mine].sum())
    castles = int((mine & env.city).sum())
    territory = int(mine.sum())
    g = np.argwhere(env.general & (env.owner == p))
    my = np.argwhere(mine)
    progress = 0.0
    if len(g) and len(my):
        progress = max(abs(r - g[0][0]) + abs(c - g[0][1]) for r, c in my)
    # 归一化到 ~[0, 10]，让线性价值头在 warm start 里能快速拟合（否则 MSE 在
    # 几百量级上收敛太慢，MCTS 还是被没训好的 value 带偏）。
    # 城堡权重取 40（≈它在整局里能产出的兵），否则「吃掉 40 兵城堡」在 Φ 里是
    # 净亏（-40 兵 +10 城堡），价值头就学不会「城堡值得打」。
    return (total_army + 40.0 * castles + 4.0 * territory + 3.0 * progress) / 50.0


def play_vs_opponent(net, opponent_factory, env_factory, n_games=20, n_sims=25, temp=1.0, size=10, gamma=0.99):
    """对抗训练（密集奖励版）：每步奖励 = 优势得分变化，价值目标 = 折现累计回报。"""
    from .engine import P1, P2

    mcts = MCTS(net, n_sims=n_sims, size=size)
    examples = []
    for g in range(n_games):
        env = env_factory()
        opp = opponent_factory()
        states = []
        rewards = []
        prev = _score(env, P1) - _score(env, P2)
        while not env.done:
            player = env.current_player()
            if player == P1:
                probs = mcts.search(env)
                if probs is None:
                    env.step_one(None)
                    continue
                action = sample_action(probs, temp)
                states.append((env.to_channels(P1), probs))
                env.step_one(action)
            else:
                env.step_one(opp.act(env, P2))
                cur = _score(env, P1) - _score(env, P2)
                rewards.append((cur - prev) / 20.0)
                prev = cur
        # 终局奖励（补齐 P1 走完即结束的局）
        term = 100.0 if env.winner == P1 else (-100.0 if env.winner == P2 else 0.0)
        while len(rewards) < len(states):
            rewards.append(0.0)
        rewards[-1] += term
        # 折现累计回报
        G = 0.0
        returns = []
        for r in reversed(rewards):
            G = r + gamma * G
            returns.append(G)
        returns.reverse()
        for (ch, p), G in zip(states, returns):
            examples.append((ch, p, G))
    return examples


def train_loop(env_factory, n_iters=10, n_games=20, n_sims=25, epochs=5,
               size=10, out="az_model.pt", eval_games=10, warm_games=50, warm_epochs=5,
               load=None, mode="vs_baseline"):
    """AlphaZero 训练主循环。mode: "vs_baseline"（对抗基线 bot，推荐）或 "self"（自对弈）。"""
    from .bots import BaselineBot, RandomBot, PassBot

    net = AZNet(size=size)
    if load is not None:
        print(f"=== 加载模型 {load}，跳过预热 ===")
        net.load_state_dict(torch.load(load, map_location="cpu"))
    elif warm_games > 0:
        print("=== warm start (behavior cloning) ===")
        net = warm_start(net, env_factory, games=warm_games, epochs=warm_epochs, size=size)
    for it in range(n_iters):
        print(f"=== iteration {it} ===")
        if mode == "self":
            examples = self_play(net, env_factory, n_games=n_games, n_sims=n_sims, size=size)
            eval_opp, label = (lambda: BaselineBot(seed=it)), "baseline"
        else:
            if mode == "vs_baseline":
                opp, label = (lambda: BaselineBot(seed=it)), "baseline"
            elif mode == "vs_random":
                opp, label = (lambda: RandomBot(seed=it)), "random"
            else:  # vs_pass
                opp, label = (lambda: PassBot()), "pass"
            examples = play_vs_opponent(net, opp, env_factory, n_games=n_games, n_sims=n_sims, size=size)
            eval_opp = opp
        print(f"  {len(examples)} examples")
        net, losses = train_az(net, examples, epochs=epochs)
        rate = evaluate_az(net, eval_opp, env_factory,
                           n_games=eval_games, n_sims=n_sims, size=size)
        print(f"  win rate vs {label}: {rate:.2f}")
        torch.save(net.state_dict(), out)
    return net


