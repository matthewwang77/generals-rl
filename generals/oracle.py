"""Strategic Oracle：把 BaselineBot 的高层决策抽成 (intent, target)。

目的（老师 Strategic Oracle Experiment 的 C 号 agent）：用一个「好的手写战略
控制器」动态选意图，低层交给 GoalNet 执行。若它能赢而 Learned HRL 不能，说明
瓶颈在高层战略选择；若它也赢不了，说明问题在低层执行/状态表示。
"""
import numpy as np
from .engine import Env, P1, P2, EMPTY, MOUNTAIN, DIRS, N_DIRS
from .goal import goal_act


def _decode(env, a):
    n = env.size
    d = a % N_DIRS
    src = a // N_DIRS
    return src // n, src % n, d


def _win_target(env, player, enemy, acts):
    for a in acts:
        r, c, d = _decode(env, a)
        rr, cc = r + DIRS[d][0], c + DIRS[d][1]
        if env.owner[rr, cc] == enemy and env.general[rr, cc] and env.army[r, c] - 1 > env.army[rr, cc]:
            return (rr, cc)
    return None


def _conquerable_castle(env, player, acts):
    for a in acts:
        r, c, d = _decode(env, a)
        rr, cc = r + DIRS[d][0], c + DIRS[d][1]
        if env.owner[rr, cc] == EMPTY and env.city[rr, cc] and env.army[r, c] - 1 > env.army[rr, cc]:
            return (rr, cc)
    return None


def _castle_gather_stage(env, player, vis):
    castles = np.argwhere(env.city & (env.owner == EMPTY) & vis)
    for cand in castles:
        cr, cc = int(cand[0]), int(cand[1])
        best_stage, best_army = None, -1
        for dr, dc in DIRS:
            rr, cc2 = cr + dr, cc + dc
            if 0 <= rr < env.size and 0 <= cc2 < env.size and env.owner[rr, cc2] == player:
                if int(env.army[rr, cc2]) > best_army:
                    best_army = int(env.army[rr, cc2])
                    best_stage = (rr, cc2)
        if best_stage is None or best_army - 1 > env.army[cr, cc]:
            continue
        nearby = sum(int(env.army[r, c])
                     for r, c in np.argwhere(env.owner == player)
                     if abs(r - cr) + abs(c - cc) <= 2)
        if nearby > env.army[cr, cc] + 5:
            return best_stage
    return None


def _cheap_attack_target(env, player, enemy, acts):
    best, best_score = None, -1e9
    for a in acts:
        r, c, d = _decode(env, a)
        rr, cc = r + DIRS[d][0], c + DIRS[d][1]
        if env.owner[rr, cc] == enemy and not env.general[rr, cc]:
            m, de = env.army[r, c] - 1, env.army[rr, cc]
            if m > de:
                score = (m - de) + (20.0 if env.city[rr, cc] else 0.0)
                if score > best_score:
                    best, best_score = (rr, cc), score
    return best


def _closest_tile(env, player, candidates):
    from collections import deque
    n = env.size
    dist = np.full((n, n), -1, dtype=int)
    q = deque()
    for r, c in np.argwhere(env.owner == player):
        dist[int(r), int(c)] = 0
        q.append((int(r), int(c)))
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < n and 0 <= cc < n and dist[rr, cc] < 0 and env.owner[rr, cc] != MOUNTAIN:
                dist[rr, cc] = dist[r, c] + 1
                q.append((rr, cc))
    best, bestd = None, 1e9
    for cand in candidates:
        r, c = int(cand[0]), int(cand[1])
        if dist[r, c] >= 0 and dist[r, c] < bestd:
            best, bestd = (r, c), dist[r, c]
    return best


def baseline_oracle(env, player):
    """BaselineBot 的高层决策，返回 (intent, target)。intent ∈ {attack, castle, gather, expand}。"""
    enemy = P1 if player == P2 else P2
    acts = env.legal_actions(player)
    if not acts:
        return None, None
    n = env.size
    vis = env.visible_mask(player)
    gen = np.argwhere(env.general & (env.owner == enemy))
    enemy_general = tuple(gen[0]) if len(gen) else (n - 2, n - 2) if player == P1 else (1, 1)
    gen_seen = bool(vis[enemy_general[0], enemy_general[1]])

    # 1. 能吃敌将军就吃
    if _win_target(env, player, enemy, acts) is not None:
        return "attack", enemy_general

    my_castles = int(((env.owner == player) & env.city).sum())
    enemy_castles = int(((env.owner == enemy) & env.city).sum())

    # 2. 城堡齐平/领先 + 发现敌人 → 进攻
    if gen_seen and my_castles >= enemy_castles:
        return "attack", enemy_general

    # 3. 能攻下中立城堡
    castle = _conquerable_castle(env, player, acts)
    if castle is not None:
        return "castle", castle

    # 3b. 散兵集结吃城堡
    stage = _castle_gather_stage(env, player, vis)
    if stage is not None:
        return "gather", stage

    # 4. 便宜吃敌
    cheap = _cheap_attack_target(env, player, enemy, acts)
    if cheap is not None:
        return "attack", cheap

    # 5. 发现敌将军（落后）→ 进攻
    if gen_seen:
        return "attack", enemy_general

    # 5b. 有中立城堡 → 优先占城堡攒经济（低层守门会自动「攒够了才吃」）
    castles = np.argwhere(env.city & (env.owner == EMPTY) & vis)
    if len(castles):
        t = _closest_tile(env, player, castles)
        if t is not None:
            return "castle", t

    # 5. 扩张：朝敌方国王塔方向的空地
    empty = np.argwhere((env.owner == EMPTY) & (env.army == 0) & vis)
    if len(empty) and int((env.owner == player).sum()) < 25:
        er, ec = (n - 2, n - 2) if player == P1 else (1, 1)
        target = min(((int(r), int(c)) for r, c in empty),
                     key=lambda t: abs(t[0] - er) + abs(t[1] - ec))
        return "expand", target

    # 6. 攻城（回退）
    castles = np.argwhere(env.city & (env.owner == EMPTY) & vis)
    if len(castles):
        t = _closest_tile(env, player, castles)
        if t is not None:
            return "castle", t
    return "attack", enemy_general


class OracleAgent:
    """动态 Oracle + GoalNet 低层执行（每局新建）。"""

    def __init__(self, net_l):
        self.net_l = net_l

    def act(self, env, player):
        intent, target = baseline_oracle(env, player)
        if target is None:
            return None
        return goal_act(self.net_l, env, player, target)


def oracle_agent_factory(net_l):
    return lambda: OracleAgent(net_l)
