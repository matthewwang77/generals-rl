"""评估框架：固定地图种子、报告胜率 + 95% 置信区间，四级对手。

目的（对应老师 Problem 3）：让「改奖励有没有用」能被可靠测量，而不是被
随机种子/过拟合淹没。所有模型在相同种子、相同对手下比较。

- L1 PassBot    基础规则与执行能力
- L2 RandomBot  基础战略能力
- L3 BaselineBot 对抗成熟启发式
- L4 Self-play  战略适应/长期竞争（需 checkpoint 历史，后续实现）

接口：agent_factory / opponent_factory 都是「每局新建」的工厂，返回带
`act(env, player)` 的对象（避免状态跨局泄漏）。
"""
import numpy as np
from .engine import Env, P1, P2
from .bots import PassBot, RandomBot, BaselineBot


def wilson_ci(wins, n, z=1.96):
    """二项比例的 Wilson 95% 置信区间（小样本下比正态近似更稳）。"""
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def evaluate(agent_factory, opponent_factory, n_games=50, size=5, max_turns=80, seed_base=0):
    """agent(P1) vs opponent(P2)，固定种子 seed_base..seed_base+n_games-1。

    每局都新建 agent/opponent。返回 win/draw/loss 比例 + 胜率 95% CI。
    """
    wins = draws = losses = 0
    for g in range(n_games):
        env = Env(size=size, seed=seed_base + g, max_turns=max_turns)
        agent = agent_factory()
        opp = opponent_factory()
        while not env.done:
            p = env.current_player()
            a = agent.act(env, p) if p == P1 else opp.act(env, p)
            env.step_one(a)
        wins += env.winner == P1
        draws += env.winner is None
        losses += env.winner == P2
    rate = wins / n_games
    lo, hi = wilson_ci(wins, n_games)
    return {"win": rate, "ci_low": lo, "ci_high": hi,
            "draw": draws / n_games, "loss": losses / n_games}


def evaluate_tiers(agent_factory, n_games=50, size=5, max_turns=80, seed_base=0, verbose=True):
    """四级评估（L1–L3，L4 后续）。"""
    tiers = {
        "L1 PassBot":     (lambda: PassBot()),
        "L2 RandomBot":   (lambda: RandomBot(seed=1)),
        "L3 BaselineBot": (lambda: BaselineBot(seed=1)),
    }
    results = {}
    for name, opp in tiers.items():
        r = evaluate(agent_factory, opp, n_games=n_games, size=size, max_turns=max_turns,
                     seed_base=seed_base)
        results[name] = r
        if verbose:
            print(f"  {name:14s} win {r['win']:.3f}  "
                  f"[95% CI {r['ci_low']:.3f}–{r['ci_high']:.3f}]  "
                  f"draw {r['draw']:.3f}  loss {r['loss']:.3f}")
    return results


def baseline_agent_factory(seed=0):
    """基线 bot 每局新建（参考黄金标准）。"""
    return lambda: BaselineBot(seed=seed)
