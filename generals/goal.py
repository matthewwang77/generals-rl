"""目标条件化（goal-conditioned）策略。

诊断结论：瓶颈是「扇形扩张 → 集结散兵 → 择时总攻」的多阶段协调。普通策略网络
state→action 没有「当前子目标」的概念，MCTS 也发现不了这套序列。

目标条件化把「当前子目标」（一个目标格）作为额外输入通道喂给网络，网络学会
「朝目标格走、能吃就吃」。高层（这里先用脚本，将来可换成学出来的战略策略）
给出子目标序列：占城堡 → 集结到出击点 → 吃将军。
"""
import numpy as np
import torch
import torch.nn as nn
from .engine import Env, P1, P2, EMPTY, DIRS, N_DIRS
from .bc import n_actions
from . import curriculum


def to_goal_channels(env, player, goal):
    """8 通道 = 基础 7 通道 + 1 个「目标格」通道（目标位置为 1，其余 0）。"""
    base = env.to_channels(player)
    n = env.size
    g = np.zeros((n, n), dtype=np.float32)
    if goal is not None:
        g[goal[0], goal[1]] = 1.0
    return np.concatenate([base, g[None]], axis=0)


class GoalNet(nn.Module):
    """目标条件化策略网络：8 通道输入 → 走法 logits。"""

    def __init__(self, size=5):
        super().__init__()
        self.n_actions = n_actions(size)
        self.net = nn.Sequential(
            nn.Conv2d(8, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * size * size, 256), nn.ReLU(),
            nn.Linear(256, self.n_actions),
        )

    def forward(self, x):
        return self.net(x)


def gen_goal_data(n=400, seed=0):
    """从 S1–S4 场景造 (目标条件化状态, 专家动作) 数据。

    每种场景的目标不同（s1/s2=敌将军，s3/s4=城堡），网络由此学会「不管目标是
    什么，只要通道里标记了它，就朝它走、能吃就吃」。
    """
    X, y = [], []
    for kind in ["s1", "s2", "s3", "s4"]:
        rng = np.random.default_rng(seed + hash(kind) % 1000)
        for _ in range(n // 4):
            env = curriculum.gen(kind, rng)
            while not env.done and env.turn < 15:
                target = curriculum._target(kind, env)
                a = curriculum.expert_act(env, P1, kind)
                if target is not None and a is not None:
                    X.append(to_goal_channels(env, P1, target))
                    y.append(a)
                env.step_one(a)
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64)


def gen_goal_data_baseline(n_games=200, size=5, seed=0):
    """用 BaselineBot 的 Dijkstra 行军当低层 expert（而非 greedy「朝目标走」）。

    在完整游戏（baseline vs random）里收集 (目标条件化状态, baseline 的 Dijkstra
    走子)。让 GoalNet 学到完整游戏真正需要的执行能力：只进不退、优先大股兵、集结。
    """
    from .bots import BaselineBot, RandomBot
    from .oracle import baseline_oracle
    X, y = [], []
    for g in range(n_games):
        env = Env(size=size, seed=seed + g, max_turns=80)
        agent = BaselineBot(seed=0)
        opp = RandomBot(seed=1)
        while not env.done:
            p = env.current_player()
            if p == P1:
                acts = env.legal_actions(P1)
                intent, target = baseline_oracle(env, P1)
                if target is not None:
                    a = agent._march(env, P1, P2, acts, target)
                    if a is not None:
                        X.append(to_goal_channels(env, P1, target))
                        y.append(a)
                env.step_one(agent.act(env, P1))
            else:
                env.step_one(opp.act(env, P2))
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64)


def rally_point(env, player):
    """动态集结点：必须是「己方格」（散兵能增援上去、收成一股），不是被挡住的城堡。

    优先选城堡旁的己方格（staging tile，离城堡最近、兵力最多），否则己方将军。
    """
    from .engine import P2, DIRS
    enemy = P1 if player == P2 else P2
    castles = [tuple(x) for x in np.argwhere(env.city & (env.owner == EMPTY))]
    for c in castles:
        best_stage, best_army = None, -1
        for dr, dc in DIRS:
            rr, cc = int(c[0]) + dr, int(c[1]) + dc
            if 0 <= rr < env.size and 0 <= cc < env.size and env.owner[rr, cc] == player:
                if env.army[rr, cc] > best_army:
                    best_army = int(env.army[rr, cc]); best_stage = (rr, cc)
        if best_stage is not None:
            return best_stage
    g = np.argwhere(env.general & (env.owner == player))
    if len(g):
        return tuple(g[0])
    return None


def train_goal_policy(net, X, y, epochs=15, lr=1e-3, batch_size=64):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
    for ep in range(epochs):
        tot, n = 0.0, 0
        for xb, yb in dl:
            loss = ce(net(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb); n += len(xb)
        if ep % 5 == 0:
            print(f"  goal epoch {ep} loss {tot/n:.4f}")
    net.eval()
    return net


def goal_act(net, env, player, goal):
    """目标条件化网络的走子：朝 goal 走，能吃就吃；打不过就等待（攒兵）。

    守门（对齐 BaselineBot._march 的「攻不下不硬上」）：只保留「朝目标推进、且
    落点不是打不过的受守格」的走子；若没有，返回 None（本回合不动、继续攒兵）。
    """
    acts = env.legal_actions(player)
    if not acts:
        return None
    if goal is None:
        return None
    n = env.size
    gr, gc = goal

    safe = []
    for a in acts:
        d = a % N_DIRS; src = a // N_DIRS
        r, c = src // n, src % n
        dr, dc = DIRS[d]; rr, cc = r + dr, c + dc
        # 只进不退（朝目标）
        if abs(rr - gr) + abs(cc - gc) >= abs(r - gr) + abs(c - gc):
            continue
        # 打不过的受守格（敌方/中立有兵且 m<=de）：不硬上
        de = env.army[rr, cc]
        if de > 0 and env.owner[rr, cc] != player and env.army[r, c] - 1 <= de:
            continue
        safe.append(a)

    if not safe:
        return None  # 没有安全推进的走子 → 等待攒兵

    x = torch.from_numpy(to_goal_channels(env, player, goal)).unsqueeze(0)
    with torch.no_grad():
        logits = net(x)[0].numpy()
    mask = np.full(n_actions(env.size), -1e9, dtype=np.float32)
    mask[safe] = 0.0
    return int(np.argmax(logits + mask))


def scripted_plan(env, p, threshold=25):
    """高层脚本：返回当前子目标格。先占最近城堡，再攒到 threshold，再打敌将军。

    （这是「人类战略」；将来可用学出来的高层策略替换。）"""
    mine = [tuple(x) for x in np.argwhere(env.owner == p)]
    if not mine:
        return None
    castles = [tuple(x) for x in np.argwhere(env.city & (env.owner == EMPTY))]
    if castles:
        return min(castles, key=lambda t: min(abs(r - t[0]) + abs(c - t[1]) for r, c in mine))
    if int(env.army[env.owner == p].max()) < threshold:
        return None  # 攒兵（不行动）
    g = np.argwhere(env.general & (env.owner == P2))
    return tuple(g[0]) if len(g) else None


def goal_agent_factory(net, threshold=25):
    """返回一个 (env, p) → action 的智能体：脚本给子目标，网络执行。"""
    def agent(env, p):
        goal = scripted_plan(env, p, threshold)
        return goal_act(net, env, p, goal)
    return agent
