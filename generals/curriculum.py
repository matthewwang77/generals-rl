"""课程学习 Stage 1：S1–S5 战术场景的 BC 训练与可学习性验证。

每个场景用「随机变体生成器 + 手写 greedy expert」造训练数据，训练策略头，
再用留出的变体测准确率。目的：证明网络能分别学会五种基础能力，再进入完整游戏。

用法（见 tests/test_curriculum.py）：
    from generals.curriculum import learnability
    print(learnability("s4"))
"""
import numpy as np
import torch
import torch.nn as nn
from .engine import Env, P1, P2, EMPTY, DIRS, N_DIRS
from .az import AZNet


def _blank(size=5):
    env = Env(size=size, max_turns=30)
    env.owner[:] = EMPTY
    env.army[:] = 0
    env.city[:] = False
    env.general[:] = False
    env.turn = 0
    env.move_seq = 0
    env.done = False
    env.winner = None
    return env


def gen(kind, rng):
    """生成一个场景的随机变体（保持结构、随机位置和兵力）。"""
    if kind == "s1":
        e = _blank()
        r, c = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        dr, dc = DIRS[int(rng.integers(4))]
        e.owner[r, c] = P1; e.army[r, c] = int(rng.integers(5, 15)); e.general[r, c] = True
        e.owner[r + dr, c + dc] = P2; e.army[r + dr, c + dc] = int(rng.integers(1, 4)); e.general[r + dr, c + dc] = True
    elif kind == "s2":
        e = _blank()
        r, c = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        dr, dc = DIRS[int(rng.integers(4))]
        rr, cc = r + 2 * dr, c + 2 * dc
        if not (0 <= rr < 5 and 0 <= cc < 5):
            return gen(kind, rng)
        e.owner[r, c] = P1; e.army[r, c] = int(rng.integers(6, 10)); e.general[r, c] = True
        e.owner[rr, cc] = P2; e.army[rr, cc] = int(rng.integers(1, 3)); e.general[rr, cc] = True
    elif kind == "s3":
        e = _blank()
        r, c = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        dr, dc = DIRS[int(rng.integers(4))]
        e.owner[r, c] = P1; e.army[r, c] = int(rng.integers(45, 60)); e.general[r, c] = True
        e.city[r + dr, c + dc] = True; e.army[r + dr, c + dc] = int(rng.integers(35, 45))
        e.owner[4, 4] = P2; e.army[4, 4] = 100; e.general[4, 4] = True
    elif kind == "s4":
        e = _blank()
        r, c = int(rng.integers(1, 4)), int(rng.integers(1, 3))
        dr, dc = DIRS[int(rng.integers(4))]
        rr, cc = r + 2 * dr, c + 2 * dc
        if not (0 <= rr < 5 and 0 <= cc < 5):
            return gen(kind, rng)
        e.owner[r, c] = P1; e.army[r, c] = int(rng.integers(15, 25)); e.general[r, c] = True
        e.owner[r + dr, c + dc] = P1; e.army[r + dr, c + dc] = int(rng.integers(15, 25))
        e.city[rr, cc] = True; e.army[rr, cc] = int(rng.integers(25, 35))
        e.owner[4, 4] = P2; e.army[4, 4] = 100; e.general[4, 4] = True
    elif kind == "s5":
        e = _blank()
        r, c = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        dr, dc = DIRS[int(rng.integers(4))]
        e.owner[r, c] = P1; e.army[r, c] = int(rng.integers(5, 10)); e.general[r, c] = True
        r2, c2 = r - dr, c - dc
        if 0 <= r2 < 5 and 0 <= c2 < 5:
            e.owner[r2, c2] = P1; e.army[r2, c2] = int(rng.integers(12, 18))
        e.owner[r + dr, c + dc] = P2; e.army[r + dr, c + dc] = int(rng.integers(10, 20))
        e.owner[4, 4] = P2; e.army[4, 4] = 1; e.general[4, 4] = True
    else:
        raise ValueError(kind)
    return e


def _target(kind, env):
    if kind in ("s1", "s2"):
        g = np.argwhere(env.general & (env.owner == P2))
        return tuple(g[0]) if len(g) else None
    if kind in ("s3", "s4"):
        c = np.argwhere(env.city & (env.owner == EMPTY))
        return tuple(c[0]) if len(c) else None
    if kind == "s5":
        g = np.argwhere(env.general & (env.owner == P1))
        return tuple(g[0]) if len(g) else None
    return None


def expert_act(env, player, kind):
    """手写 greedy expert：能吃目标就吃，否则朝目标走（曼哈顿距离）。"""
    acts = env.legal_actions(player)
    if not acts:
        return None
    n = env.size
    t = _target(kind, env)
    if t is None:
        return acts[0]
    tr, tc = t
    for a in acts:
        d = a % N_DIRS; s = a // N_DIRS; r, c = s // n, s % n
        dr, dc = DIRS[d]; rr, cc = r + dr, c + dc
        m = env.army[r, c] - 1
        if (rr, cc) == t:
            if kind == "s5":
                if env.owner[rr, cc] == player:  # 增援己方将军
                    return a
            elif m > env.army[rr, cc]:  # 吃掉目标
                return a
    best, bd = None, 1e9
    for a in acts:
        d = a % N_DIRS; s = a // N_DIRS; r, c = s // n, s % n
        dr, dc = DIRS[d]; rr, cc = r + dr, c + dc
        dist = abs(rr - tr) + abs(cc - tc)
        if dist < bd:
            bd, best = dist, a
    return best


def gen_data(kind, n, rng, max_turns=15):
    """用 greedy expert 玩 n 个变体，收集 (state, action) 训练数据。"""
    X, y = [], []
    for _ in range(n):
        env = gen(kind, rng)
        while not env.done and env.turn < max_turns:
            p = env.current_player()
            a = expert_act(env, p, kind) if p == P1 else None
            if p == P1 and a is not None:
                X.append(env.to_channels(P1))
                y.append(a)
            env.step_one(a)
    if not X:
        return np.zeros((0, 7, 5, 5), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64)


def train_policy(net, X, y, epochs=12, lr=1e-3):
    """BC：只训练策略头（交叉熵）。"""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
    for _ in range(epochs):
        for xb, yb in dl:
            logits, _, _ = net(xb)
            loss = ce(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def learnability(kind, n_train=300, n_test=100, epochs=12, seed=0):
    """训练并返回该场景的留出集准确率（随机基线约 0.25）。"""
    Xtr, ytr = gen_data(kind, n_train, np.random.default_rng(seed))
    Xte, yte = gen_data(kind, n_test, np.random.default_rng(seed + 999))
    net = train_policy(AZNet(size=5), Xtr, ytr, epochs=epochs)
    with torch.no_grad():
        logits, _, _ = net(torch.from_numpy(Xte))
    return float((logits.argmax(1).numpy() == yte).mean())


def evaluate(net, kind, n_test=100, seed=0):
    """给定网络，测它在某个场景的留出集准确率。"""
    Xte, yte = gen_data(kind, n_test, np.random.default_rng(seed))
    if len(yte) == 0:
        return 1.0
    with torch.no_grad():
        logits, _, _ = net(torch.from_numpy(Xte))
    return float((logits.argmax(1).numpy() == yte).mean())


def train_curriculum(rounds=4, per_round=250, epochs=8, seed=0):
    """混合训练 + Prioritized Scenario Sampling。

    每轮按权重从各场景采样生成混合数据 → 训练 → 测每场景准确率 → 把弱场景
    （准确率低）的采样权重调高，下一轮多喂它。返回 (网络, 每轮准确率历史)。"""
    net = AZNet(size=5)
    weights = {k: 1.0 for k in ALL}
    history = []
    for r in range(rounds):
        total_w = sum(weights.values())
        Xs, ys = [], []
        for k in ALL:
            n = max(20, int(per_round * weights[k] / total_w))
            Xk, yk = gen_data(k, n, np.random.default_rng(seed + r * 1000))
            Xs.append(Xk); ys.append(yk)
        X = np.concatenate(Xs); y = np.concatenate(ys)
        net = train_policy(net, X, y, epochs=epochs)
        accs = {k: evaluate(net, k, n_test=80, seed=seed + r * 1000 + 7) for k in ALL}
        # 弱场景（低准确率）获得更高采样权重；floor 0.1 防止完全被忽略
        weights = {k: max(0.1, 1.0 - accs[k]) for k in ALL}
        history.append(accs)
    return net, history


def _policy_act(net, env, player):
    """训练后的网络（greedy argmax）在场景里走子。"""
    acts = env.legal_actions(player)
    if not acts:
        return None
    x = torch.from_numpy(env.to_channels(player)).unsqueeze(0)
    with torch.no_grad():
        logits, _, _ = net(x)
    mask = np.full(logits.shape[1], -1e9, dtype=np.float32)
    mask[acts] = 0.0
    return int((logits[0] + torch.from_numpy(mask)).argmax())


def _opp_act(env, player, kind):
    """场景里 P2 的行为：S5 会真的进攻（朝 P1 将军走），其余不动。"""
    if kind != "s5" or player != P2:
        return None
    acts = env.legal_actions(P2)
    if not acts:
        return None
    n = env.size
    g = np.argwhere(env.general & (env.owner == P1))
    if not len(g):
        return acts[0]
    tr, tc = g[0]
    for a in acts:  # 能吃 P1 将军就直接吃
        d = a % N_DIRS; s = a // N_DIRS; r, c = s // n, s % n
        dr, dc = DIRS[d]; rr, cc = r + dr, c + dc
        m = env.army[r, c] - 1
        if (rr, cc) == (tr, tc) and m > env.army[rr, cc]:
            return a
    best, bd = None, 1e9
    for a in acts:
        d = a % N_DIRS; s = a // N_DIRS; r, c = s // n, s % n
        dr, dc = DIRS[d]; rr, cc = r + dr, c + dc
        dist = abs(rr - tr) + abs(cc - tc)
        if dist < bd:
            bd, best = dist, a
    return best


def task_success_rate(kind, net, n_trials=50, seed=0):
    """任务成功率：网络自己完整玩一局场景（不是模仿专家），检查真的完成目标。"""
    from . import scenarios
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(n_trials):
        env = gen(kind, rng)
        while not env.done and env.turn < 20:
            p = env.current_player()
            a = _policy_act(net, env, p) if p == P1 else _opp_act(env, p, kind)
            env.step_one(a)
        if scenarios.success(env, kind):
            wins += 1
    return wins / n_trials


ALL = ["s1", "s2", "s3", "s4", "s5"]
