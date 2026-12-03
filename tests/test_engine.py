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


def test_production_plain_tile():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 3
    env._produce(P1)
    assert env.army[1, 1] == 4


def test_city_production_extra():
    env = blank_env()
    env.owner[3, 3] = P1
    env.army[3, 3] = 5
    env.city[3, 3] = True
    env._produce(P1)
    assert env.army[3, 3] == 7  # +1 tile, +1 city


def test_production_ignores_other_player():
    env = blank_env()
    env.owner[2, 2] = P2
    env.army[2, 2] = 9
    env._produce(P1)
    assert env.army[2, 2] == 9


RIGHT = DIRS.index((0, 1))


def test_move_halves_and_leaves_behind():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 7
    env._apply_move(P1, action(env, 1, 1, RIGHT))
    assert env.owner[1, 2] == P1 and env.army[1, 2] == 3  # floor(7/2)
    assert env.army[1, 1] == 4                              # 7 - 3


def test_move_onto_own_tile_stacks():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 6
    env.owner[1, 2] = P1
    env.army[1, 2] = 2
    env._apply_move(P1, action(env, 1, 1, RIGHT))
    assert env.army[1, 2] == 5


def test_capture_when_stronger():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.owner[1, 2] = P2
    env.army[1, 2] = 4
    env._apply_move(P1, action(env, 1, 1, RIGHT))
    assert env.owner[1, 2] == P1 and env.army[1, 2] == 1  # 5 - 4


def test_attack_fails_when_weaker_or_equal():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 6
    env.owner[1, 2] = P2
    env.army[1, 2] = 5
    env._apply_move(P1, action(env, 1, 1, RIGHT))
    assert env.owner[1, 2] == P2 and env.army[1, 2] == 2  # 5 - 3


def test_win_on_general_capture():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.owner[1, 2] = P2
    env.army[1, 2] = 1
    env.general[1, 2] = True
    env._apply_move(P1, action(env, 1, 1, RIGHT))
    assert env.done and env.winner == P1


def test_legal_actions_exclude_mountain():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 5
    env.owner[1, 2] = MOUNTAIN
    assert action(env, 1, 1, RIGHT) not in env.legal_actions()


def test_legal_actions_require_two_army():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 1
    assert env.legal_actions() == []


def test_current_player_alternates():
    env = blank_env()
    assert env.current_player() == P1
    env.turn = 1
    assert env.current_player() == P2


def test_step_produces_then_moves():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 3
    env.general[1, 1] = True
    env.owner[3, 3] = P2
    env.army[3, 3] = 1
    env.general[3, 3] = True
    # move right from (1,1); after produce army is 4, so 2 move
    env.step(action(env, 1, 1, RIGHT))
    assert env.army[1, 2] == 2
    assert env.turn == 1


def test_to_channels_shape_and_values():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 5
    ch = env.to_channels(P1)
    assert ch.shape == (6, env.size, env.size)
    assert ch[0, 1, 1] == 1.0  # my territory
    assert ch[2, 1, 1] == 0.25  # army / 20


def _random_act(env):
    acts = env.legal_actions()
    if not acts:
        return None
    return int(env.rng.choice(acts))


def test_determinism_same_seed():
    def play(seed):
        env = Env(size=10, seed=seed)
        seen = []
        while not env.done and env.turn < 500:
            env.step(_random_act(env))
            seen.append((env.turn, int(env.army.sum()), env.winner))
        return seen

    assert play(7) == play(7)


def test_random_play_invariants():
    # Random play does not reliably terminate (armies inflate unboundedly);
    # assert only per-step invariants over a bounded horizon. Win detection is
    # covered by test_win_on_general_capture and the baseline-bot tests.
    for seed in range(20):
        env = Env(size=10, seed=seed)
        steps = 0
        while steps < 2000:
            env.step(_random_act(env))
            steps += 1
            assert (env.army >= 0).all()
