import numpy as np
import pytest
from generals.engine import Env, EMPTY, P1, P2, MOUNTAIN, DIRS, N_DIRS


def blank_env(size=4):
    env = Env(size=size, seed=0)
    env.owner[:] = EMPTY
    env.army[:] = 0
    env.city[:] = False
    env.general[:] = False
    env.turn = 0
    env.done = False
    env.winner = None
    return env


def action(env, r, c, d):
    return (r * env.size + c) * N_DIRS + d


def test_generals_symmetric():
    env = Env(size=10, seed=0)
    assert env.general[1, 1] and env.owner[1, 1] == P1
    assert env.general[8, 8] and env.owner[8, 8] == P2


def test_no_mountain_on_general():
    for seed in range(20):
        env = Env(size=10, seed=seed)
        assert env.owner[1, 1] != MOUNTAIN
        assert env.owner[8, 8] != MOUNTAIN


def test_generals_have_neighbors_reachable():
    for seed in range(20):
        env = Env(size=10, seed=seed)
        for r, c in [(1, 1), (8, 8)]:
            assert any(
                env.owner[r + dr, c + dc] != MOUNTAIN
                for dr, dc in DIRS
            )
