import math
import numpy as np
import torch
import torch.nn as nn
from .engine import N_DIRS
from .bc import n_actions


class AZNet(nn.Module):
    """AlphaZero 网络：f(状态) -> (策略 logits, 胜率 win ∈ [-1,1], 优势 adv)。

    Dual-Head 价值：win 头学最终胜负（真正的目标），adv 头学战略优势 Φ（中间信号）。
    两者分开，避免「有优势」被误当成「会赢」。"""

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
        self.win_head = nn.Linear(256, 1)   # P(win)，tanh → [-1, 1]
        self.adv_head = nn.Linear(256, 1)   # 战略优势 Φ，线性（可任意值）

    def forward(self, x):
        h = self.trunk(x)
        policy = self.policy_head(h)
        win = torch.tanh(self.win_head(h).squeeze(-1))
        adv = self.adv_head(h).squeeze(-1)
        return policy, win, adv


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

    def __init__(self, net, n_sims=50, c_puct=1.0, size=10, value_mix=0.3):
        self.net = net
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.size = size
        # MCTS 叶节点估值 = win + value_mix * adv。win 是「真目标」但冷启动时几乎
        # 平坦（warm start 学出「打随机 bot 基本都赢」→ 对己方走法无区分度），
        # adv 头有密集信号，用来 bootstrap 搜索、产生非和棋对局，反哺 win 头。
        self.value_mix = value_mix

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
            logits, win, adv = self.net(x)
        value = win.item() + self.value_mix * adv.item()  # win 为主，adv 辅助 bootstrap
        if not acts:
            node.P = np.zeros(self.size * self.size * N_DIRS, dtype=np.float32)
            node.is_terminal = True  # 无合法着法：停止展开该分支
            return value
        probs = torch.softmax(logits[0], dim=0).numpy()
        masked = np.zeros_like(probs)
        masked[acts] = probs[acts]
        s = masked.sum()
        node.P = masked / s if s > 0 else np.full_like(masked, 1.0 / len(acts))
        return value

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


def _advantage(env, p):
    """玩家 p 的战略优势 = 自身潜力 Φ(p)（迷雾一致）。

    只依赖 p 自己可观测的信息（自己的军力/领土/城堡 + 敌方将军的固定已知位置）。
    刻意不再减 Φ(对手)：那会用到对手隐藏在迷雾里的军力和领土，造成
    observation-target mismatch（观测不变、标签却随对手隐藏状态跳变）。"""
    return _score(env, p)


def _outcome(winner, p):
    """从 p 的视角：赢=+1，输=−1，和=0。"""
    if winner is None:
        return 0.0
    return 1.0 if winner == p else -1.0


def self_play(net, env_factory, n_games=10, n_sims=25, temp=1.0, size=10):
    """自对弈：返回 (状态, MCTS 策略, 胜负 z, 优势 Φ) 四元组。"""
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
            states.append((env.to_channels(player), probs, player, _advantage(env, player)))
            env.step_one(action)
        winner = env.winner
        for ch, p, player, adv in states:
            examples.append((ch, p, _outcome(winner, player), adv))
    return examples


def train_az(net, examples, epochs=5, batch_size=256, lr=1e-3, device=None):
    """训练：交叉熵(策略) + MSE(胜率 win) + MSE(优势 adv)。"""
    from .bc import _device
    device = device or _device()
    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    X = np.stack([e[0] for e in examples]).astype(np.float32)
    P = np.stack([e[1] for e in examples]).astype(np.float32)
    Zw = np.array([e[2] for e in examples], dtype=np.float32)
    Za = np.array([e[3] for e in examples], dtype=np.float32)
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(X), torch.from_numpy(P), torch.from_numpy(Zw), torch.from_numpy(Za))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
    losses = []
    for ep in range(epochs):
        tot, n = 0.0, 0
        for xb, pb, wb, ab in dl:
            xb, pb, wb, ab = xb.to(device), pb.to(device), wb.to(device), ab.to(device)
            logits, win, adv = net(xb)
            policy_loss = -torch.sum(pb * torch.log_softmax(logits, dim=-1), dim=-1).mean()
            win_loss = torch.mean((win - wb) ** 2)
            adv_loss = torch.mean((adv - ab) ** 2)
            loss = policy_loss + win_loss + adv_loss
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
    """BC 预热：同时训练三个头。

    - 策略头：拟合基线 bot 走法（CE）。
    - win 头：拟合对局最终胜负（MSE，双方视角）。
    - adv 头：拟合战略优势 Φ(p)−Φ(对手)（MSE，双方视角）。

    这样 MCTS 一开始就有「非随机」的胜率信号（而不是随机 value 带偏搜索）。"""
    from .bc import _device
    from .bots import BaselineBot, RandomBot
    from .engine import P1, P2, MOVES_PER_TURN

    device = device or _device()
    Xp, yp, Xw, Zw, Xa, Za = [], [], [], [], [], []
    for g in range(games):
        env = env_factory()
        agent = BaselineBot(seed=0)
        opp = RandomBot(seed=1)
        buf_p, buf_w, buf_a = [], [], []
        while not env.done:
            for _ in range(MOVES_PER_TURN):
                a1 = agent.act(env, P1)
                a2 = opp.act(env, P2)
                if a1 is not None:
                    buf_p.append((env.to_channels(P1), a1))
                buf_w.append((env.to_channels(P1), P1))
                buf_w.append((env.to_channels(P2), P2))
                buf_a.append((env.to_channels(P1), _advantage(env, P1)))
                buf_a.append((env.to_channels(P2), _advantage(env, P2)))
                env.step(a1, a2)
                if env.done:
                    break
        winner = env.winner
        for ch, a in buf_p:
            Xp.append(ch); yp.append(a)
        for ch, p in buf_w:
            Xw.append(ch); Zw.append(_outcome(winner, p))
        for ch, adv in buf_a:
            Xa.append(ch); Za.append(adv)

    Xp = np.stack(Xp).astype(np.float32)
    yp = np.array(yp, dtype=np.int64)
    Xw = np.stack(Xw).astype(np.float32)
    Zw = np.array(Zw, dtype=np.float32)
    Xa = np.stack(Xa).astype(np.float32)
    Za = np.array(Za, dtype=np.float32)

    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    dlp = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xp), torch.from_numpy(yp)),
        batch_size=256, shuffle=True)
    dlw = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xw), torch.from_numpy(Zw)),
        batch_size=256, shuffle=True)
    dla = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xa), torch.from_numpy(Za)),
        batch_size=256, shuffle=True)

    def _run(dl, head):
        tot = n = 0.0
        for xb, zb in dl:
            xb, zb = xb.to(device), zb.to(device)
            _, win, adv = net(xb)
            out = win if head == "win" else adv
            loss = mse(out, zb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        return tot / n

    for ep in range(epochs):
        tot_p = n_p = 0.0
        for xb, yb in dlp:
            xb, yb = xb.to(device), yb.to(device)
            logits, _, _ = net(xb)
            loss = ce(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_p += loss.item() * len(xb)
            n_p += len(xb)
        lw = _run(dlw, "win")
        la = _run(dla, "adv")
        print(f"  warmup epoch {ep} policy {tot_p/n_p:.4f} win {lw:.4f} adv {la:.4f}")
    return net.to("cpu")


def _score(env, p):
    """战略潜力 Φ：总军力 + 40×城堡 + 4×领地 + 3×战略扩张 − 15×离敌方将军距离。

    刻意不含「最大一股兵」——它会诱导 agent 在将军上原地来回攒一股兵（振荡）。
    城堡权重 40 ≈ 它整局能产出的兵，否则「吃掉 40 兵城堡」在 Φ 里是净亏。

    注意：敌方将军位置在本引擎里是固定常量 (n-2,n-2)，不是迷雾隐藏的信息
    （迷雾只藏军队和领地）。所以「离敌方将军距离」是合法信号，且是唯一直接
    指向胜利（吃掉将军）的项——删掉它 agent 只会扩张，学不会行军去赢。"""
    from .engine import P1, P2
    enemy = P1 if p == P2 else P2
    mine = env.owner == p
    total_army = int(env.army[mine].sum())
    castles = int((mine & env.city).sum())
    territory = int(mine.sum())
    g_own = np.argwhere(env.general & (env.owner == p))
    my = np.argwhere(mine)
    progress = 0.0
    if len(g_own) and len(my):
        progress = max(abs(r - g_own[0][0]) + abs(c - g_own[0][1]) for r, c in my)
    # 距离敌方将军（固定已知位置 (n-2,n-2)，不是迷雾隐藏信息）：越近越接近胜利
    dist_enemy = 0.0
    g_enemy = np.argwhere(env.general & (env.owner == enemy))
    if len(g_enemy) and len(my):
        dist_enemy = min(abs(r - g_enemy[0][0]) + abs(c - g_enemy[0][1]) for r, c in my)
    return (total_army + 40.0 * castles + 4.0 * territory + 3.0 * progress
            - 15.0 * dist_enemy) / 50.0


def play_vs_opponent(net, opponent_factory, env_factory, n_games=20, n_sims=25, temp=1.0, size=10):
    """对抗训练：生成 (状态, MCTS 策略, 胜负, 优势) 四元组。

    win 目标 = 最终胜负（稀疏、真目标）；adv 目标 = 战略优势 Φ（密集、辅助）。"""
    from .engine import P1, P2

    mcts = MCTS(net, n_sims=n_sims, size=size)
    examples = []
    for g in range(n_games):
        env = env_factory()
        opp = opponent_factory()
        states = []
        while not env.done:
            player = env.current_player()
            if player == P1:
                probs = mcts.search(env)
                if probs is None:
                    env.step_one(None)
                    continue
                action = sample_action(probs, temp)
                states.append((env.to_channels(P1), probs, _advantage(env, P1)))
                env.step_one(action)
            else:
                env.step_one(opp.act(env, P2))
        winner = env.winner
        for ch, p, adv in states:
            examples.append((ch, p, _outcome(winner, P1), adv))
    return examples


def train_loop(env_factory, n_iters=10, n_games=20, n_sims=25, epochs=5,
               size=10, out="az_model.pt", eval_games=10, warm_games=50, warm_epochs=5,
               load=None, mode="vs_baseline"):
    """AlphaZero 训练主循环。mode: "vs_baseline"（对抗基线 bot）或 "self"（自对弈）。"""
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
