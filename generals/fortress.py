"""Fortress Diagnostic（阶段 13）：诊断「为什么打不过堡垒防守」。

四种防守场景 F1–F4，控制地图/初始兵力/经济/位置，记录战略行为指标，
把 PassBot 的失败分解成五种模式：

  A 没攒够兵  B 有兵没集中  C 集中但时机错  D 时机对但突破不了  E 突破了转化不了

关键指标：首次进攻回合、首次进攻时总兵力、首次进攻时兵力集中度（最大一股/总兵）、
全程最大集中度、胜负。
"""
import numpy as np
from .engine import Env, P1, P2, EMPTY, DIRS, N_DIRS


def _blank(size=5, max_turns=80):
    env = Env(size=size, max_turns=max_turns)
    env.owner[:] = EMPTY
    env.army[:] = 0
    env.city[:] = False
    env.general[:] = False
    env.turn = 0
    env.move_seq = 0
    env.done = False
    env.winner = None
    return env


def _setup_attacker(env, rng):
    """攻击方统一从 1 兵起步 + 附近一座中立城堡（兵力随 seed 变化，对齐完整游戏经济）。"""
    env.owner[1, 1] = P1; env.army[1, 1] = 1; env.general[1, 1] = True
    env.city[2, 1] = True; env.army[2, 1] = int(rng.integers(35, 46))


def f1_weak_defense(seed=0):
    """F1 弱防守：少量兵力驻守将军。"""
    rng = np.random.default_rng(seed)
    env = _blank()
    _setup_attacker(env, rng)
    env.owner[3, 3] = P2; env.army[3, 3] = int(rng.integers(3, 8)); env.general[3, 3] = True
    return env


def f2_concentrated_defense(seed=0):
    """F2 集中防守：兵力集中成一股驻守将军旁。"""
    rng = np.random.default_rng(seed)
    env = _blank()
    _setup_attacker(env, rng)
    env.owner[3, 3] = P2; env.army[3, 3] = int(rng.integers(3, 8)); env.general[3, 3] = True
    env.owner[2, 3] = P2; env.army[2, 3] = int(rng.integers(10, 16))
    return env


def f3_distributed_defense(seed=0):
    """F3 分散防守：兵力分散在将军周围多个方向。"""
    rng = np.random.default_rng(seed)
    env = _blank()
    _setup_attacker(env, rng)
    env.owner[3, 3] = P2; env.army[3, 3] = int(rng.integers(3, 8)); env.general[3, 3] = True
    env.owner[2, 3] = P2; env.army[2, 3] = int(rng.integers(5, 9))
    env.owner[3, 2] = P2; env.army[3, 2] = int(rng.integers(5, 9))
    return env


def f4_reinforced_fortress(seed=0):
    """F4 增援堡垒：敌方将军持续产兵滚雪球（近似 pass bot 完整游戏）。"""
    rng = np.random.default_rng(seed)
    env = _blank()
    _setup_attacker(env, rng)
    env.owner[3, 3] = P2; env.army[3, 3] = int(rng.integers(1, 4)); env.general[3, 3] = True
    return env


FORTRESS = {"F1": f1_weak_defense, "F2": f2_concentrated_defense,
            "F3": f3_distributed_defense, "F4": f4_reinforced_fortress}


def record_game(agent, env):
    """玩一局（P2 静止防守），记录战略行为指标。"""
    n = env.size
    first_attack = None
    army_at_first = conc_at_first = movable_at_first = 0.0
    max_conc = 0.0
    min_movable = 1.0
    while not env.done:
        p = env.current_player()
        if p == P1:
            a = agent.act(env, P1)
            if a is not None:
                d = a % N_DIRS; src = a // N_DIRS
                r, c = src // n, src % n
                rr, cc = r + DIRS[d][0], c + DIRS[d][1]
                if env.owner[rr, cc] == P2 and first_attack is None:
                    first_attack = env.turn
                    mine = env.army[env.owner == P1]
                    army_at_first = float(mine.sum())
                    land = int((env.owner == P1).sum())
                    free = float(mine.sum() - land)
                    conc_at_first = float(mine.max() / mine.sum()) if mine.sum() > 0 else 0.0
                    movable_at_first = free / mine.sum() if mine.sum() > 0 else 0.0
            env.step_one(a)
        else:
            env.step_one(None)  # 防守方不动
        mine = env.army[env.owner == P1]
        if mine.sum() > 0:
            max_conc = max(max_conc, float(mine.max() / mine.sum()))
            land = int((env.owner == P1).sum())
            min_movable = min(min_movable, float(mine.sum() - land) / mine.sum())
    return {"win": env.winner == P1, "draw": env.winner is None,
            "first_attack": first_attack, "army_at_first": army_at_first,
            "conc_at_first": conc_at_first, "movable_at_first": movable_at_first,
            "max_conc": max_conc, "min_movable": min_movable, "turns": env.turn}


def run_fortress_diagnostic(agent_factory, n_games=20, verbose=True):
    """agent 打四种堡垒场景，返回各场景的指标均值。"""
    results = {}
    for name, make in FORTRESS.items():
        wins = never_attack = 0
        attrs = {"army_at_first": [], "conc_at_first": [], "movable_at_first": [],
                 "max_conc": [], "min_movable": [], "first_attack": [], "turns": []}
        for g in range(n_games):
            env = make(seed=g)
            agent = agent_factory()
            m = record_game(agent, env)
            wins += m["win"]
            if m["first_attack"] is None:
                never_attack += 1
            for k in attrs:
                v = m[k]
                if v is not None:
                    attrs[k].append(v)
        results[name] = {
            "win_rate": wins / n_games,
            "never_attack": never_attack / n_games,
            "avg_first_attack": float(np.mean(attrs["first_attack"])) if attrs["first_attack"] else None,
            "avg_army_at_first": float(np.mean(attrs["army_at_first"])) if attrs["army_at_first"] else None,
            "avg_conc_at_first": float(np.mean(attrs["conc_at_first"])) if attrs["conc_at_first"] else None,
            "avg_movable_at_first": float(np.mean(attrs["movable_at_first"])) if attrs["movable_at_first"] else None,
            "avg_max_conc": float(np.mean(attrs["max_conc"])) if attrs["max_conc"] else None,
            "avg_min_movable": float(np.mean(attrs["min_movable"])) if attrs["min_movable"] else None,
        }
        if verbose:
            r = results[name]
            print(f"  {name}: 胜率 {r['win_rate']:.2f} | 从未进攻 {r['never_attack']:.2f} | "
                  f"首攻回合 {r['avg_first_attack']} | 首攻兵力 {r['avg_army_at_first']:.0f} | "
                  f"首攻集中度 {r['avg_conc_at_first']:.2f} | 首攻可调动比 {r['avg_movable_at_first']:.2f} | "
                  f"最低可调动比 {r['avg_min_movable']:.2f}")
    return results
