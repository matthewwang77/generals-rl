"""分层强化学习（HRL）最小版：高层策略在「意图」空间里做 RL，低层执行。

- 高层动作 = 4 种意图：EXPAND / CASTLE / GATHER / ATTACK。
- 低层 = 目标条件化策略（goal.GoalNet）：把意图映射成目标格，朝它走。
- 高层用 REINFORCE 训练，奖励 = 自身潜力 Φ 的增量（密集）+ 终局胜负（稀疏）。

目的：让高层自己学「什么时候扩张、什么时候占城堡、什么时候集结、什么时候总攻」，
而不是像之前那样靠手写脚本（脚本已证明不够精细）。
"""
import numpy as np
import torch
import torch.nn as nn
from .engine import Env, P1, P2, EMPTY, DIRS, N_DIRS
from .az import _score
from .goal import goal_act

INTENTS = ["expand", "castle", "gather", "attack"]
N_INTENTS = len(INTENTS)


class HighLevelNet(nn.Module):
    """高层策略：7 通道状态 → 4 种意图的 logits。"""

    def __init__(self, size=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(7, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * size * size, 128), nn.ReLU(),
            nn.Linear(128, N_INTENTS),
        )

    def forward(self, x):
        return self.net(x)


def intent_to_tile(env, p, intent):
    """把意图映射成目标格；目标不存在返回 None。"""
    mine = [tuple(x) for x in np.argwhere(env.owner == p)]
    if not mine:
        return None
    if intent == "castle":
        castles = [tuple(x) for x in np.argwhere(env.city & (env.owner == EMPTY))]
        if not castles:
            return None
        return min(castles, key=lambda t: min(abs(r - t[0]) + abs(c - t[1]) for r, c in mine))
    if intent == "attack":
        g = np.argwhere(env.general & (env.owner == P2))
        return tuple(g[0]) if len(g) else None
    if intent == "gather":
        return max(mine, key=lambda t: env.army[t[0], t[1]])  # 朝最大一股兵集结
    if intent == "expand":
        # 朝敌方将军方向的空地盘扩张（吃掉免费领土）
        g = np.argwhere(env.general & (env.owner == P2))
        empty = [tuple(x) for x in np.argwhere((env.owner == EMPTY) & (env.army == 0))]
        if len(g) and empty:
            return min(empty, key=lambda t: abs(t[0] - g[0][0]) + abs(t[1] - g[0][1]))
        return None
    return None


def sample_intent(net_h, env, p, rng):
    x = torch.from_numpy(env.to_channels(p)).unsqueeze(0)
    with torch.no_grad():
        logits = net_h(x)[0].numpy()
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    return int(rng.choice(N_INTENTS, p=probs)), probs


def _metrics(env, p):
    """高层奖励用的状态指标：城堡数/最大一股兵/领地数/离敌将军最小距离。"""
    from .engine import P2
    mine = env.owner == p
    enemy = P1 if p == P2 else P2
    g = np.argwhere(env.general & (env.owner == enemy))
    my = np.argwhere(mine)
    dist = (min(abs(r - g[0][0]) + abs(c - g[0][1]) for r, c in my)
            if len(g) and len(my) else 2 * env.size)
    return {
        "castles": int((mine & env.city).sum()),
        "biggest": int(env.army[mine].max()) if mine.any() else 0,
        "territory": int(mine.sum()),
        "dist": dist,
    }


def _objective_reward(env, p, intent, prev_metrics, scale):
    """目标完成奖励：当前意图的指标相对上一轮改善时给分（Φ 漏掉的部分，尤其集结）。"""
    if scale <= 0.0:
        return 0.0, prev_metrics
    m = _metrics(env, p)
    r = 0.0
    if intent == "castle" and m["castles"] > prev_metrics["castles"]:
        r += 1.0            # 占下一座城堡
    elif intent == "gather" and m["biggest"] > prev_metrics["biggest"]:
        r += 0.3            # 最大一股兵变大（真正集结了）
    elif intent == "attack" and m["dist"] < prev_metrics["dist"]:
        r += 0.3            # 朝敌将军推进
    elif intent == "expand" and m["territory"] > prev_metrics["territory"]:
        r += 0.1            # 吃下免费领地
    return scale * r, m


def rollout(net_h, net_l, env, gamma=0.99, hold=1, terminal_scale=100.0,
            objective_scale=0.0, rng=None):
    """玩一局。hold=意图持续步数；terminal_scale=终局奖励；objective_scale=目标完成奖励。

    返回 (状态, 意图索引, 意图概率, 折现回报) 列表。每个意图的回报 = 它持续期间
    (Φ 增量 + 目标完成奖励) 的折现和（+ 若期间终局，加 terminal_scale × 胜负）。
    """
    from .bots import PassBot
    opp = PassBot()
    episodes = []
    prev = _score(env, P1)
    prev_metrics = _metrics(env, P1)
    sel = None           # (channels, idx, prob) 当前打开的 option
    opt_rewards = []     # 当前 option 累计的每步奖励
    rng = rng or np.random.default_rng()
    while not env.done:
        p = env.current_player()
        if p == P1:
            if sel is None:
                idx, probs = sample_intent(net_h, env, P1, rng)
                sel = (env.to_channels(P1), idx, probs[idx])
            tile = intent_to_tile(env, P1, INTENTS[sel[1]])
            a = goal_act(net_l, env, P1, tile)
            env.step_one(a)
        else:
            env.step_one(opp.act(env, P2))
            cur = _score(env, P1)
            delta = cur - prev
            prev = cur
            obj, prev_metrics = _objective_reward(env, P1, INTENTS[sel[1]], prev_metrics,
                                                  objective_scale)
            opt_rewards.append(delta + obj)
            if sel is not None and len(opt_rewards) >= hold:
                G = 0.0
                for r in reversed(opt_rewards):
                    G = r + gamma * G
                episodes.append((sel[0], sel[1], sel[2], G))
                sel = None
                opt_rewards = []
    # 终局奖励归到最后打开的 option
    term = terminal_scale * (1.0 if env.winner == P1 else (-1.0 if env.winner == P2 else 0.0))
    if sel is not None:
        if not opt_rewards:
            opt_rewards.append(0.0)
        G = 0.0
        for r in reversed(opt_rewards):
            G = r + gamma * G
        G += term
        episodes.append((sel[0], sel[1], sel[2], G))
    elif episodes:
        ch, idx, prob, G = episodes[-1]
        episodes[-1] = (ch, idx, prob, G + term)
    return episodes, env.winner


def train_high_level(net_h, net_l, env_factory, n_episodes=200, lr=1e-3, gamma=0.99,
                     hold=1, terminal_scale=100.0, objective_scale=0.0, seed=0):
    """REINFORCE 训练高层策略（低层固定）。env_factory(seed) 需按 seed 建局。

    seed 控制：torch/numpy 随机种子 + 每局环境种子 seed*10000+ep，保证可复现。
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net_h.parameters(), lr=lr)
    wins = 0
    for ep in range(n_episodes):
        env = env_factory(seed * 10000 + ep)
        episodes, winner = rollout(net_h, net_l, env, gamma, hold, terminal_scale,
                                   objective_scale, rng)
        wins += winner == P1
        X = np.stack([e[0] for e in episodes]).astype(np.float32)
        idxs = np.array([e[1] for e in episodes], dtype=np.int64)
        probs = np.array([e[2] for e in episodes], dtype=np.float32)
        Gs = np.array([e[3] for e in episodes], dtype=np.float32)
        if not len(X):
            continue
        Gs = (Gs - Gs.mean()) / (Gs.std() + 1e-8)  # baseline：减均值降方差
        logits = net_h(torch.from_numpy(X))
        logp = torch.log_softmax(logits, dim=-1)
        picked = logp[range(len(idxs)), idxs]
        loss = -(picked * torch.from_numpy(Gs)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 50 == 0:
            print(f"  hrl ep {ep}: loss {loss.item():.4f} 累计胜率 {wins/(ep+1):.3f}")
    return net_h, wins / n_episodes


class HRLAgent:
    """高层策略 + 低层执行的智能体（每局新建，避免状态跨局）。"""

    def __init__(self, net_h, net_l, hold=1, seed=0):
        self.net_h = net_h
        self.net_l = net_l
        self.hold = hold
        self.rng = np.random.default_rng(seed)
        self.sel = None
        self.steps = hold  # 强制首次选择

    def act(self, env, p):
        if self.steps >= self.hold:
            idx, _ = sample_intent(self.net_h, env, p, self.rng)
            self.sel = idx
            self.steps = 0
        self.steps += 1
        tile = intent_to_tile(env, p, INTENTS[self.sel])
        return goal_act(self.net_l, env, p, tile)


def hrl_agent_factory(net_h, net_l, hold=1, seed=0):
    """返回「每局新建」的工厂（供评估框架用）。"""
    return lambda: HRLAgent(net_h, net_l, hold=hold, seed=seed)


def eval_high_level(net_h, net_l, env_factory, n_games=20, hold=1):
    """评估：高层策略 + 低层执行 vs pass 的胜率（hold = 意图持续步数）。"""
    from .bots import PassBot
    wins = 0
    for g in range(n_games):
        env = env_factory()
        opp = PassBot()
        sel = None
        steps = hold  # 强制首次选择
        rng = np.random.default_rng(0)
        while not env.done:
            p = env.current_player()
            if p == P1:
                if steps >= hold:
                    idx, _ = sample_intent(net_h, env, P1, rng)
                    sel = idx
                    steps = 0
                steps += 1
                tile = intent_to_tile(env, P1, INTENTS[sel])
                a = goal_act(net_l, env, P1, tile)
            else:
                a = opp.act(env, P2)
            env.step_one(a)
        wins += env.winner == P1
    return wins / n_games

