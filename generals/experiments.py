"""可复现的诊断实验。每个实验明确回答一个问题，不做「改一坨跑一次」的混沌实验。

- run_fixed_strategic_plan  → 瓶颈是「战略发现」还是「战略执行」？
- run_value_mix_ablation   → MCTS 的 win+λ*adv 混合尺度是否失衡？
- run_imitation_vs_success → S1–S5 是「会模仿」还是「真会做」？

运行：python -m generals.experiments [fsp|ablation|imitation|all]
"""
import numpy as np
import torch
from .engine import Env, P1, P2, EMPTY, DIRS, N_DIRS
from .az import AZNet, AZAgent, warm_start, MCTS, sample_action
from .bots import PassBot
from .curriculum import gen_data, train_policy, evaluate, task_success_rate, ALL


# ---------- 执行器（greedy，近似网络学到的专家动作） ----------

def _greedy_toward(env, p, target):
    """朝 target 走，能吃就吃。"""
    acts = env.legal_actions(p)
    if not acts:
        return None
    n, tr, tc = env.size, target[0], target[1]
    for a in acts:
        d = a % N_DIRS; s = a // N_DIRS; r, c = s // n, s % n
        dr, dc = DIRS[d]; rr, cc = r + dr, c + dc
        m = env.army[r, c] - 1
        if (rr, cc) == target and m > env.army[rr, cc]:
            return a
    best, bd = None, 1e9
    for a in acts:
        d = a % N_DIRS; s = a // N_DIRS; r, c = s // n, s % n
        dr, dc = DIRS[d]; rr, cc = r + dr, c + dc
        dist = abs(rr - tr) + abs(cc - tc)
        if dist < bd:
            bd, best = dist, a
    return best


def _agent_b(env, p, threshold=None):
    """人类策略：先占最近的城堡，再打敌方将军。threshold 给定时攒够再进攻。"""
    mine = [tuple(x) for x in np.argwhere(env.owner == p)]
    if not mine:
        return None
    castles = [tuple(x) for x in np.argwhere(env.city & (env.owner == EMPTY))]
    if castles:
        target = min(castles, key=lambda t: min(abs(r - t[0]) + abs(c - t[1]) for r, c in mine))
        return _greedy_toward(env, p, target)
    if threshold is not None and int(env.army[env.owner == p].max()) < threshold:
        return None  # 攒兵
    g = np.argwhere(env.general & (env.owner == P2))
    if not len(g):
        return None
    return _greedy_toward(env, p, tuple(g[0]))


# ---------- 通用评估 ----------

def _eval(agent_fn, n_games=8, size=5, max_turns=60):
    """让 P1 用 agent_fn 打 pass bot，返回 win/draw/loss/平均城堡数。"""
    wins = draws = losses = castles = 0
    for g in range(n_games):
        env = Env(size=size, seed=g, max_turns=max_turns)
        opp = PassBot()
        while not env.done:
            p = env.current_player()
            a = agent_fn(env, p) if p == P1 else opp.act(env, p)
            env.step_one(a)
        wins += env.winner == P1
        draws += env.winner is None
        losses += env.winner == P2
        castles += int(((env.owner == P1) & env.city).sum())
    return {"win": wins, "draw": draws, "loss": losses, "castles": castles / n_games}


# ---------- 实验一：Fixed Strategic Plan ----------

def run_fixed_strategic_plan(n_games=8, size=5, warm_games=40, warm_epochs=6, n_sims=50):
    """A(全 AI) vs B(人类战略+greedy 执行) vs B2(攒够再打)。

    回答：完整游戏卡在「发现不了战略」还是「执行不了战略」。
    """
    print("=== Fixed Strategic Plan (5×5 vs pass) ===")
    net = warm_start(AZNet(size=size), lambda: Env(size=size, seed=0, max_turns=60),
                     games=warm_games, epochs=warm_epochs, size=size)
    agent_a = AZAgent(net, n_sims=n_sims, temp=0, size=size)
    results = {
        "A  full AI (MCTS+网络)": _eval(lambda e, p: agent_a.act(e, p), n_games, size),
        "B  human strategy":       _eval(lambda e, p: _agent_b(e, p), n_games, size),
        "B2 accumulate→attack":    _eval(lambda e, p: _agent_b(e, p, threshold=25), n_games, size),
    }
    for name, r in results.items():
        print(f"  {name:24s} win={r['win']} draw={r['draw']} loss={r['loss']} 城堡={r['castles']:.2f}")
    return results


# ---------- 实验二：Value Mix 消融 ----------

def run_value_mix_ablation(mixes=(0.0, 0.05, 0.1, 0.3), n_games=8, size=5,
                           warm_games=40, warm_epochs=6, n_sims=50):
    """MCTS 叶节点估值 = win + λ*adv，扫 λ 看胜率/城堡数是否变化。

    回答：win 和 adv 的混合尺度是否失衡。
    """
    print("=== Value Mix Ablation ===")
    net = warm_start(AZNet(size=size), lambda: Env(size=size, seed=0, max_turns=60),
                     games=warm_games, epochs=warm_epochs, size=size)
    results = {}
    for mix in mixes:
        mcts = MCTS(net, n_sims=n_sims, size=size, value_mix=mix)
        def act(env, p, _mcts=mcts):
            probs = _mcts.search(env)
            return sample_action(probs, 0.0) if probs is not None else None
        r = _eval(act, n_games, size)
        results[mix] = r
        print(f"  value_mix={mix:.2f}: win={r['win']} draw={r['draw']} 城堡={r['castles']:.2f}")
    return results


# ---------- 实验三：模仿 vs 任务成功 ----------

def run_imitation_vs_success(n_train=300, n_test=100, n_trials=100, epochs=12, seed=0):
    """对每个场景训练策略头，报告模仿准确率 vs 任务成功率。

    回答：网络是「会模仿专家」还是「真会完成任务」。
    """
    print("=== Imitation vs Task Success (S1–S5) ===")
    print(f"  {'场景':6s} {'模仿':>6s} {'任务成功':>8s}")
    results = {}
    for k in ALL:
        rng = np.random.default_rng(seed)
        X, y = gen_data(k, n_train, rng)
        net = train_policy(AZNet(size=5), X, y, epochs=epochs)
        acc = evaluate(net, k, n_test=n_test, seed=seed + 999)
        succ = task_success_rate(k, net, n_trials=n_trials, seed=seed)
        results[k] = {"imitation": acc, "success": succ}
        print(f"  {k:6s} {acc:6.2f} {succ:8.2f}")
    return results


def run_goal_conditioned(n_train=400, epochs=15, n_games=8, threshold=20):
    """目标条件化策略：网络学会「朝给定目标走」，脚本给子目标序列，看能否赢。

    回答：执行能力够不够（朝目标走 99%+），以及给了目标序列后能不能赢。
    """
    from .goal import GoalNet, gen_goal_data, train_goal_policy, goal_agent_factory
    from .bots import PassBot

    print("=== Goal-Conditioned Policy (5×5 vs pass) ===")
    X, y = gen_goal_data(n=n_train, seed=0)
    net = train_goal_policy(GoalNet(size=5), X, y, epochs=epochs)
    # 留出集执行准确率
    from .goal import to_goal_channels
    Xte, yte = gen_goal_data(n=100, seed=999)
    with torch.no_grad():
        logits = net(torch.from_numpy(Xte))
    acc = float((logits.argmax(1).numpy() == yte).mean())
    print(f"  目标条件化执行准确率 = {acc:.3f}")

    agent = goal_agent_factory(net, threshold=threshold)
    wins = draws = castles = 0
    for g in range(n_games):
        env = Env(size=5, seed=g, max_turns=80)
        opp = PassBot()
        while not env.done:
            p = env.current_player()
            a = agent(env, p) if p == P1 else opp.act(env, p)
            env.step_one(a)
        wins += env.winner == P1
        draws += env.winner is None
        castles += int(((env.owner == P1) & env.city).sum())
    print(f"  脚本策略 + 目标网络 vs pass: win={wins} draw={draws} 城堡={castles/n_games:.2f}")
    return {"exec_accuracy": acc, "win": wins, "draw": draws, "castles": castles / n_games}


def run_hrl(n_episodes=200, n_games=8):
    """分层强化学习：高层 REINFORCE 学意图（expand/castle/gather/attack），低层执行。

    回答：高层自己学意图序列，能否比手写脚本更强地赢。
    """
    from .goal import GoalNet, gen_goal_data, train_goal_policy
    from .hrl import HighLevelNet, train_high_level, eval_high_level

    print("=== Hierarchical RL (5×5 vs pass) ===")
    X, y = gen_goal_data(n=400, seed=0)
    net_l = train_goal_policy(GoalNet(size=5), X, y, epochs=15)

    net_h = HighLevelNet(size=5)
    env_factory = lambda s: Env(size=5, seed=s, max_turns=80)
    net_h, train_rate = train_high_level(net_h, net_l, env_factory, n_episodes=n_episodes)
    print(f"  训练期采样胜率 = {train_rate:.3f}")

    rate = eval_high_level(net_h, net_l, lambda: Env(size=5, seed=0, max_turns=80), n_games=n_games)
    print(f"  评估胜率 = {rate:.3f}")
    return {"train_rate": train_rate, "eval_rate": rate}


def run_temporal_ablation(holds=(1, 5, 10, 20), n_episodes=150, n_games=20):
    """Fixed-Duration Strategic Options：高层意图持续 hold 步，扫 hold 看胜率变化。

    回答（E1 假设检验）：战略持续性是否是关键——若 hold=5/10/20 明显优于 1，
    则「无法持续执行正确战略」是瓶颈；否则持续性不是关键。
    """
    from .goal import GoalNet, gen_goal_data, train_goal_policy
    from .hrl import HighLevelNet, train_high_level, eval_high_level

    print("=== Fixed-Duration Strategic Options (hold 消融) ===")
    X, y = gen_goal_data(n=300, seed=0)
    net_l = train_goal_policy(GoalNet(size=5), X, y, epochs=15)
    results = {}
    for hold in holds:
        net_h = HighLevelNet(size=5)
        env_factory = lambda s: Env(size=5, seed=s, max_turns=80)
        _, train_rate = train_high_level(net_h, net_l, env_factory,
                                          n_episodes=n_episodes, hold=hold)
        rate = eval_high_level(net_h, net_l, lambda: Env(size=5, seed=0, max_turns=80),
                               n_games=n_games, hold=hold)
        results[hold] = {"train_rate": train_rate, "eval_rate": rate}
        print(f"  hold={hold:>2}: 训练采样 {train_rate:.3f}  评估 {rate:.3f}")
    return results


def run_eval_tiers(n_games=50, n_episodes=150, hold=10):
    """四级评估框架：基线 bot（参考）vs HRL 智能体，各打 L1/L2/L3，带 95% CI。

    回答：不同方法在可靠测量下，各层能力到底如何。
    """
    from .eval import evaluate_tiers, baseline_agent_factory
    from .goal import GoalNet, gen_goal_data, train_goal_policy
    from .hrl import HighLevelNet, train_high_level, hrl_agent_factory

    print("=== 四级评估（50 种子 + 95% CI）===")

    # 参考：基线 bot
    print("参考 · 基线 bot：")
    evaluate_tiers(baseline_agent_factory(seed=0), n_games=n_games, size=5, max_turns=80)

    # HRL 智能体
    X, y = gen_goal_data(n=300, seed=0)
    net_l = train_goal_policy(GoalNet(size=5), X, y, epochs=15)
    net_h = HighLevelNet(size=5)
    env_factory = lambda s: Env(size=5, seed=s, max_turns=80)
    train_high_level(net_h, net_l, env_factory, n_episodes=n_episodes, hold=hold)
    print("HRL 智能体（高层学意图 + 低层执行）：")
    return evaluate_tiers(hrl_agent_factory(net_h, net_l, hold), n_games=n_games, size=5, max_turns=80)


def _seed_everything(seed=0):
    """固定 torch/numpy 全局随机种子，保证 net 初始化、DataLoader shuffle 都确定。"""
    torch.manual_seed(seed)
    np.random.seed(seed)


def run_reward_ablation(n_seeds=5, n_episodes=150, n_games=30, hold=10,
                        variants=(("R0 ΔΦ only", 0.0, 0.0),
                                  ("R3 ΔΦ+objective", 0.0, 1.0))):
    """多种子重复的奖励消融（配对比较，同 seed 下同网络初始化）。

    variants = (名称, terminal_scale, objective_scale)。回答 Problem 2：哪项奖励有效。
    """
    from .eval import evaluate
    from .bots import PassBot, RandomBot, BaselineBot
    from .goal import GoalNet, gen_goal_data, train_goal_policy
    from .hrl import HighLevelNet, train_high_level, hrl_agent_factory

    _seed_everything(0)   # 固定 net_l 初始化 + DataLoader shuffle，堵复现性漏洞

    X, y = gen_goal_data(n=300, seed=0)
    net_l = train_goal_policy(GoalNet(size=5), X, y, epochs=15)
    env_factory = lambda s: Env(size=5, seed=s, max_turns=80)
    tiers = {"L1 PassBot": (lambda: PassBot()),
             "L2 RandomBot": (lambda: RandomBot(seed=1)),
             "L3 BaselineBot": (lambda: BaselineBot(seed=1))}

    results = {name: {t: [] for t in tiers} for name, _, _ in variants}
    for seed in range(n_seeds):
        for name, terminal_scale, objective_scale in variants:
            torch.manual_seed(seed)   # 同 seed 下各变体高层网络初始化相同（配对）
            net_h = HighLevelNet(size=5)
            train_high_level(net_h, net_l, env_factory, n_episodes=n_episodes,
                             hold=hold, terminal_scale=terminal_scale,
                             objective_scale=objective_scale, seed=seed)
            agent_factory = hrl_agent_factory(net_h, net_l, hold)
            for tname, opp in tiers.items():
                r = evaluate(agent_factory, opp, n_games=n_games, size=5, max_turns=80)
                results[name][tname].append(r["win"])

    for name, _, _ in variants:
        print(f"--- {name}（{n_seeds} 个种子）---")
        for tname in tiers:
            vals = np.array(results[name][tname])
            print(f"  {tname:12s} win {vals.mean():.3f} ± {vals.std():.3f}")
    return results


def run_strategic_oracle(n_episodes=150, n_games=50, hold=10):
    """Strategic Oracle Experiment：区分「高层战略选择」vs「低层执行」的瓶颈。

    A Learned HRL + GoalNet ／ C 动态 Oracle + GoalNet ／ D 手写 BaselineBot。
    若 C 赢而 A 不赢 → 瓶颈在高层选择；若 C 也赢不了 → 瓶颈在低层/表示。
    """
    from .eval import evaluate_tiers, baseline_agent_factory
    from .goal import GoalNet, gen_goal_data_baseline, train_goal_policy
    from .hrl import HighLevelNet, train_high_level, hrl_agent_factory
    from .oracle import oracle_agent_factory

    _seed_everything(0)
    X, y = gen_goal_data_baseline(n_games=150, seed=0)
    net_l = train_goal_policy(GoalNet(size=5), X, y, epochs=15)

    print("=== D 手写 BaselineBot（黄金标准）===")
    evaluate_tiers(baseline_agent_factory(seed=0), n_games=n_games, size=5, max_turns=80)

    print("=== C 动态 Oracle + GoalNet ===")
    evaluate_tiers(oracle_agent_factory(net_l), n_games=n_games, size=5, max_turns=80)

    print("=== A Learned HRL + GoalNet ===")
    net_h = HighLevelNet(size=5)
    env_factory = lambda s: Env(size=5, seed=s, max_turns=80)
    train_high_level(net_h, net_l, env_factory, n_episodes=n_episodes, hold=hold,
                     terminal_scale=0.0, objective_scale=0.0)
    return evaluate_tiers(hrl_agent_factory(net_h, net_l, hold),
                          n_games=n_games, size=5, max_turns=80)


def run_fortress(n_games=20, n_episodes=150, hold=10):
    """Fortress Diagnostic：Learned HRL / Oracle / Baseline 打 F1–F4，记录战略指标。

    回答（阶段 13）：PassBot 那 44% 失败是 A(没兵)/B(没集中)/C(时机错)/
    D(突破不了)/E(转化不了) 哪种。
    """
    from .fortress import run_fortress_diagnostic
    from .eval import baseline_agent_factory
    from .goal import GoalNet, gen_goal_data_baseline, train_goal_policy
    from .hrl import HighLevelNet, train_high_level, hrl_agent_factory
    from .oracle import oracle_agent_factory

    _seed_everything(0)
    X, y = gen_goal_data_baseline(n_games=150, seed=0)
    net_l = train_goal_policy(GoalNet(size=5), X, y, epochs=15)
    net_h = HighLevelNet(size=5)
    env_factory = lambda s: Env(size=5, seed=s, max_turns=80)
    train_high_level(net_h, net_l, env_factory, n_episodes=n_episodes, hold=hold,
                     terminal_scale=0.0, objective_scale=0.0)

    print("=== D 手写 BaselineBot ===")
    run_fortress_diagnostic(baseline_agent_factory(seed=0), n_games=n_games)
    print("=== C 动态 Oracle + GoalNet ===")
    run_fortress_diagnostic(oracle_agent_factory(net_l), n_games=n_games)
    print("=== A Learned HRL + GoalNet ===")
    run_fortress_diagnostic(hrl_agent_factory(net_h, net_l, hold), n_games=n_games)


def run_opening_ablation(n_games=20, n_episodes=150, hold=10):
    """Stage 14A：扇形开局是否带来足够经济优势（A1/A2/C1/C2 对照）。

    回答：早期扇形扩张能否让 agent 击败堡垒。关键看 A1 vs A2。
    """
    from .fortress import run_fortress_diagnostic
    from .goal import GoalNet, gen_goal_data_baseline, train_goal_policy, goal_act, rally_point
    from .hrl import HighLevelNet, train_high_level, hrl_agent_factory
    from .oracle import oracle_agent_factory
    from .opening import search_opening

    class FanoutGatherAgent:
        """扇形抢地 → 集结（朝 rally 目标）→ delegate。rally="general" 或 "dynamic"。"""
        def __init__(self, net_l, delegate, fanout_turns=25, gather_turns=0, rally="general"):
            self.net_l = net_l
            self.delegate = delegate
            self.fanout_turns = fanout_turns
            self.gather_turns = gather_turns
            self.rally = rally
            self.opening = None
            self.idx = 0
            self.gather_count = 0

        def _rally_target(self, env, player):
            if self.rally == "dynamic":
                return rally_point(env, player)
            g = np.argwhere(env.general & (env.owner == player))
            return tuple(g[0]) if len(g) else None

        def act(self, env, player):
            if self.opening is None:
                self.opening = search_opening(env, player,
                                              horizon_turns=self.fanout_turns, beam=60)
                self.idx = 0
            while self.idx < len(self.opening):
                a = self.opening[self.idx]
                self.idx += 1
                if a is None:
                    return None
                if a in env.legal_actions(player):
                    return a
            if self.gather_count < self.gather_turns:
                self.gather_count += 1
                t = self._rally_target(env, player)
                if t is not None:
                    a = goal_act(self.net_l, env, player, t)
                    if a is not None:
                        return a
            return self.delegate.act(env, player)

    _seed_everything(0)
    X, y = gen_goal_data_baseline(n_games=150, seed=0)
    net_l = train_goal_policy(GoalNet(size=5), X, y, epochs=15)
    net_h = HighLevelNet(size=5)
    env_factory = lambda s: Env(size=5, seed=s, max_turns=80)
    train_high_level(net_h, net_l, env_factory, n_episodes=n_episodes, hold=hold,
                     terminal_scale=0.0, objective_scale=0.0)

    hrl_factory = hrl_agent_factory(net_h, net_l, hold)
    oracle_factory = oracle_agent_factory(net_l)

    print("=== A1 Learned HRL（无开局）===")
    run_fortress_diagnostic(hrl_factory, n_games=n_games)
    print("=== A2 Learned HRL + 扇形开局 ===")
    run_fortress_diagnostic(lambda: FanoutGatherAgent(net_l, hrl_factory()), n_games=n_games)
    print("=== A3 Learned HRL + 扇形 + 集结 ===")
    run_fortress_diagnostic(lambda: FanoutGatherAgent(net_l, hrl_factory(), gather_turns=25),
                            n_games=n_games)
    print("=== A4 Learned HRL + 只集结（无扇形）===")
    run_fortress_diagnostic(lambda: FanoutGatherAgent(net_l, hrl_factory(),
                                                      fanout_turns=0, gather_turns=25),
                            n_games=n_games)
    print("=== A5 Learned HRL + 扇形 + 动态集结 ===")
    run_fortress_diagnostic(lambda: FanoutGatherAgent(net_l, hrl_factory(),
                                                      gather_turns=25, rally="dynamic"),
                            n_games=n_games)
    print("=== C1 Oracle（无开局）===")
    run_fortress_diagnostic(oracle_factory, n_games=n_games)
    print("=== C2 Oracle + 扇形开局 ===")
    run_fortress_diagnostic(lambda: FanoutGatherAgent(net_l, oracle_factory()), n_games=n_games)
    print("=== C3 Oracle + 扇形 + 集结 ===")
    run_fortress_diagnostic(lambda: FanoutGatherAgent(net_l, oracle_factory(), gather_turns=25),
                            n_games=n_games)
    print("=== C4 Oracle + 只集结（无扇形）===")
    run_fortress_diagnostic(lambda: FanoutGatherAgent(net_l, oracle_factory(),
                                                      fanout_turns=0, gather_turns=25),
                            n_games=n_games)
    print("=== C5 Oracle + 扇形 + 动态集结 ===")
    run_fortress_diagnostic(lambda: FanoutGatherAgent(net_l, oracle_factory(),
                                                      gather_turns=25, rally="dynamic"),
                            n_games=n_games)


ALL_EXPERIMENTS = {
    "fsp": run_fixed_strategic_plan,
    "ablation": run_value_mix_ablation,
    "imitation": run_imitation_vs_success,
    "goal": run_goal_conditioned,
    "hrl": run_hrl,
    "temporal": run_temporal_ablation,
    "eval": run_eval_tiers,
    "reward": run_reward_ablation,
    "oracle": run_strategic_oracle,
    "fortress": run_fortress,
    "opening": run_opening_ablation,
}


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "all":
        for fn in ALL_EXPERIMENTS.values():
            fn()
    else:
        ALL_EXPERIMENTS[which]()
