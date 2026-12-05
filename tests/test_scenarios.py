import numpy as np
from generals.engine import P1, P2, EMPTY
from generals.az import AZNet, AZAgent, _score
from generals import scenarios


def _play(env_factory, agent, max_moves=20):
    """P1 用 agent 走，P2 不动（pass），玩到结束。"""
    env = env_factory()
    for _ in range(max_moves):
        if env.done:
            break
        p = env.current_player()
        a = agent.act(env, p) if p == P1 else None
        env.step_one(a)
    return env


def test_mcts_solves_s1():
    """S1：一步吃将军，MCTS 必须选中它（终局信号，随机网络也能搜到）。"""
    agent = AZAgent(AZNet(size=5), n_sims=50, temp=0, size=5)
    env = _play(scenarios.s1_capture_general, agent)
    assert env.winner == P1


def test_mcts_solves_s2():
    """S2：3 步内吃将军（隔一格），MCTS 要搜到 terminal 才能赢。"""
    agent = AZAgent(AZNet(size=5), n_sims=200, temp=0, size=5)
    env = _play(scenarios.s2_capture_general_3moves, agent)
    assert env.winner == P1


def test_score_rewards_capturing_castle():
    """S3 的可学习性：吃掉中立城堡后，P1 的优势 Φ 应上升（价值头才有信号可学）。

    注意 S3/S4/S5 需要「学过的」价值头才能让 MCTS 走对（占城堡不是终局，随机
    value 头不知道城堡好），所以这里只验证奖励信号本身，不测 MCTS。"""
    env = scenarios.s3_capture_castle()
    before = _score(env, P1) - _score(env, P2)
    env.step_one((1 * 5 + 1) * 4 + 3)  # (1,1) 向右打 (1,2) 的中立城堡
    after = _score(env, P1) - _score(env, P2)
    assert after > before
    assert (env.owner[1, 2] == P1) and env.city[1, 2]  # 确实占下了城堡
