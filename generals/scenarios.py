"""5×5 战术场景：短手数、明确成功条件，用来验证学习管线能学到短期战略目标。

这是课程学习 Stage 1（对应计划里的 S1~S5）。每个场景返回一个自定义初始棋盘，
成功条件各不相同（吃掉将军 / 占城堡 / 守将军），先证明 policy/value 网络能在
短手数内学到「有意义」的走法，再放大到完整游戏。
"""
import numpy as np
from .engine import Env, P1, P2, EMPTY, MOUNTAIN


def _blank(size=5, max_turns=20):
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


def s1_capture_general():
    """S1：一步吃掉敌方将军（贴脸，兵 10 vs 1）。成功 = P1 赢。"""
    env = _blank()
    env.owner[1, 1] = P1; env.army[1, 1] = 10; env.general[1, 1] = True
    env.owner[1, 2] = P2; env.army[1, 2] = 1; env.general[1, 2] = True
    return env


def s2_capture_general_3moves():
    """S2：3 步内吃掉敌方将军（隔一格空地，兵 6 vs 1）。成功 = P1 赢。"""
    env = _blank()
    env.owner[1, 1] = P1; env.army[1, 1] = 6; env.general[1, 1] = True
    env.owner[1, 3] = P2; env.army[1, 3] = 1; env.general[1, 3] = True
    return env


def s3_capture_castle():
    """S3：夺取附近中立城堡（50 兵贴 40 兵城堡；敌方将军很远）。成功 = P1 占下城堡。"""
    env = _blank()
    env.owner[1, 1] = P1; env.army[1, 1] = 50; env.general[1, 1] = True
    env.city[1, 2] = True; env.army[1, 2] = 40  # 中立城堡：owner=EMPTY 但有兵
    env.owner[4, 4] = P2; env.army[4, 4] = 100; env.general[4, 4] = True
    return env


def s4_gather_and_capture_castle():
    """S4：集结散兵再攻占城堡（三股兵在一条线上，需先合并成 >30 兵再打城堡）。"""
    env = _blank()
    env.owner[1, 1] = P1; env.army[1, 1] = 20; env.general[1, 1] = True
    env.owner[1, 2] = P1; env.army[1, 2] = 20
    env.owner[1, 3] = P1; env.army[1, 3] = 20
    env.city[1, 4] = True; env.army[1, 4] = 30  # 中立城堡：单股 20 打不过，需合并
    env.owner[4, 4] = P2; env.army[4, 4] = 100; env.general[4, 4] = True
    return env


def s5_defend_general():
    """S5：保护己方将军（敌方 20 兵贴脸威胁己方将军）。成功 = P1 未输（守住）。"""
    env = _blank()
    env.owner[1, 1] = P1; env.army[1, 1] = 10; env.general[1, 1] = True
    env.owner[2, 1] = P1; env.army[2, 1] = 15  # 可调来防守的兵
    env.owner[1, 2] = P2; env.army[1, 2] = 20
    env.owner[4, 4] = P2; env.army[4, 4] = 1; env.general[4, 4] = True
    return env


SCENARIOS = {
    "s1": s1_capture_general,
    "s2": s2_capture_general_3moves,
    "s3": s3_capture_castle,
    "s4": s4_gather_and_capture_castle,
    "s5": s5_defend_general,
}


def success(env, kind):
    """场景的成功条件。"""
    if kind in ("s1", "s2"):
        return env.winner == P1
    if kind in ("s3", "s4"):
        return bool((env.owner == P1).any() and (env.city & (env.owner == P1)).any())
    if kind == "s5":
        return env.winner != P2  # 没被吃掉将军就算守住
    return False
