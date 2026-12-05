import numpy as np
from generals.engine import P1, P2, EMPTY
from generals.az import AZNet, AZAgent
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
    """S1：一步吃将军，MCTS 必须选中它。"""
    agent = AZAgent(AZNet(size=5), n_sims=50, temp=0, size=5)
    env = _play(scenarios.s1_capture_general, agent)
    assert env.winner == P1


def test_mcts_solves_s2():
    """S2：3 步内吃将军（隔一格），MCTS 要搜到 terminal 才能赢。"""
    agent = AZAgent(AZNet(size=5), n_sims=200, temp=0, size=5)
    env = _play(scenarios.s2_capture_general_3moves, agent)
    assert env.winner == P1


def test_mcts_solves_s3():
    """S3：50 兵贴 40 兵城堡，MCTS 应攻下城堡。"""
    agent = AZAgent(AZNet(size=5), n_sims=200, temp=0, size=5)
    env = _play(scenarios.s3_capture_castle, agent)
    assert scenarios.success(env, "s3")
