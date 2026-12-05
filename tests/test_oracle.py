import numpy as np
from generals.engine import Env, P1, P2, EMPTY
from generals.oracle import baseline_oracle, OracleAgent
from generals.goal import GoalNet


def test_baseline_oracle_returns_valid_intent():
    env = Env(size=5, seed=0)
    # 造一个有城堡 + 敌将军的局面
    env.owner[1, 1] = P1
    env.army[1, 1] = 20
    env.general[1, 1] = True
    env.owner[1, 2] = P2
    env.army[1, 2] = 5
    env.general[1, 2] = True
    intent, target = baseline_oracle(env, P1)
    # 贴脸敌将军 → 应是 attack
    assert intent == "attack"
    assert target == (1, 2)


def test_baseline_oracle_no_legal_moves():
    env = Env(size=5, seed=0)  # 开局 P1 将军只有 1 兵，不能动
    intent, target = baseline_oracle(env, P1)
    assert intent is None and target is None


def test_oracle_agent_returns_legal_move():
    net = GoalNet(size=5)
    agent = OracleAgent(net)
    env = Env(size=5, seed=0)
    env.owner[1, 1] = P1
    env.army[1, 1] = 20
    env.general[1, 1] = True
    env.owner[1, 2] = P2
    env.army[1, 2] = 5
    env.general[1, 2] = True
    a = agent.act(env, P1)
    assert a is None or a in env.legal_actions(P1)
