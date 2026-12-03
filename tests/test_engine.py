import numpy as np
from generals.engine import (Env, EMPTY, P1, P2, MOUNTAIN, DIRS, N_DIRS, N_MOVES,
                             HALF, FULL)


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


def action(env, r, c, d, mt=HALF):
    return (r * env.size + c) * N_DIRS * N_MOVES + d * N_MOVES + mt


RIGHT = DIRS.index((0, 1))
LEFT = DIRS.index((0, -1))


# --- map generation ---
def test_generals_symmetric():
    env = Env(size=10, seed=0)
    assert env.general[1, 1] and env.owner[1, 1] == P1
    assert env.general[8, 8] and env.owner[8, 8] == P2


def test_no_mountain_on_general():
    for seed in range(20):
        env = Env(size=10, seed=seed)
        assert env.owner[1, 1] != MOUNTAIN
        assert env.owner[8, 8] != MOUNTAIN


def test_city_army_range():
    for seed in range(20):
        env = Env(size=10, seed=seed)
        city_armies = env.army[env.city]
        assert len(city_armies) > 0
        assert (city_armies >= 40).all() and (city_armies <= 50).all()


# --- production ---
def test_general_produces_every_turn():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 5
    env.general[1, 1] = True
    env._produce()
    assert env.army[1, 1] == 6


def test_city_produces_every_turn():
    env = blank_env()
    env.owner[2, 2] = P1
    env.army[2, 2] = 10
    env.city[2, 2] = True
    env._produce()
    assert env.army[2, 2] == 11


def test_normal_tile_produces_every_25_turns():
    env = blank_env()
    env.owner[3, 3] = P1
    env.army[3, 3] = 5
    env.turn = 7
    env._produce()
    assert env.army[3, 3] == 5
    env.turn = 25
    env._produce()
    assert env.army[3, 3] == 6
    env.turn = 26
    env._produce()
    assert env.army[3, 3] == 6


def test_production_is_global_both_players():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 5
    env.general[1, 1] = True
    env.owner[2, 2] = P2
    env.army[2, 2] = 5
    env.general[2, 2] = True
    env._produce()
    assert env.army[1, 1] == 6
    assert env.army[2, 2] == 6


def test_neutral_city_does_not_produce():
    env = blank_env()
    env.city[3, 3] = True
    env.army[3, 3] = 45
    env._produce()
    assert env.army[3, 3] == 45


# --- movement ---
def test_half_move():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 7
    env._apply_move(P1, action(env, 1, 1, RIGHT, HALF))
    assert env.owner[1, 2] == P1 and env.army[1, 2] == 3
    assert env.army[1, 1] == 4


def test_full_move_leaves_one():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 7
    env._apply_move(P1, action(env, 1, 1, RIGHT, FULL))
    assert env.owner[1, 2] == P1 and env.army[1, 2] == 6
    assert env.army[1, 1] == 1


def test_capture_when_stronger():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.owner[1, 2] = P2
    env.army[1, 2] = 4
    env._apply_move(P1, action(env, 1, 1, RIGHT, HALF))
    assert env.owner[1, 2] == P1 and env.army[1, 2] == 1


def test_attack_fails_when_weaker():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 6
    env.owner[1, 2] = P2
    env.army[1, 2] = 5
    env._apply_move(P1, action(env, 1, 1, RIGHT, HALF))
    assert env.owner[1, 2] == P2 and env.army[1, 2] == 2


def test_win_on_general_capture():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.owner[1, 2] = P2
    env.army[1, 2] = 1
    env.general[1, 2] = True
    env._apply_move(P1, action(env, 1, 1, RIGHT, FULL))
    assert env.done and env.winner == P1


def test_conquer_neutral_castle():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 100
    env.city[1, 2] = True
    env.army[1, 2] = 45
    env._apply_move(P1, action(env, 1, 1, RIGHT, FULL))
    assert env.owner[1, 2] == P1 and env.army[1, 2] == 99 - 45


def test_fail_to_conquer_neutral_castle():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 30
    env.city[1, 2] = True
    env.army[1, 2] = 45
    env._apply_move(P1, action(env, 1, 1, RIGHT, FULL))
    # 29 <= 45: attack fails, castle stays neutral with 45 - 29
    assert env.owner[1, 2] == EMPTY and env.army[1, 2] == 45 - 29


# --- legal actions ---
def test_legal_actions_include_both_move_types():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 5
    acts = env.legal_actions(P1)
    assert action(env, 1, 1, RIGHT, HALF) in acts
    assert action(env, 1, 1, RIGHT, FULL) in acts


def test_legal_actions_exclude_mountain_and_lt2():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 5
    env.owner[1, 2] = MOUNTAIN
    assert action(env, 1, 1, RIGHT, HALF) not in env.legal_actions(P1)
    env.owner[1, 2] = EMPTY
    env.army[1, 1] = 1
    assert env.legal_actions(P1) == []


# --- simultaneous turn & conflict resolution ---
def test_step_both_players_move():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.general[1, 1] = True
    env.owner[3, 3] = P2
    env.army[3, 3] = 10
    env.general[3, 3] = True
    env.step(action(env, 1, 1, RIGHT, FULL), action(env, 3, 3, LEFT, FULL))
    assert env.turn == 1
    assert env.owner[1, 2] == P1
    assert env.owner[3, 2] == P2


def test_conflict_empty_tie():
    # both full-move into the same empty tile with equal force -> 0 troops, one owner
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 5
    env.general[1, 1] = True
    env.owner[1, 3] = P2
    env.army[1, 3] = 5
    env.general[1, 3] = True
    env.step(action(env, 1, 1, RIGHT, FULL), action(env, 1, 3, LEFT, FULL))
    assert env.owner[1, 2] in (P1, P2)
    assert env.army[1, 2] == 0


def test_conflict_red_tile_red_bigger():
    # red tile: red reinforces (10+4=14) beats blue attack (7) -> red keeps 7
    env = blank_env()
    env.owner[1, 2] = P1
    env.army[1, 2] = 10
    env.owner[1, 1] = P1
    env.army[1, 1] = 5
    env.general[1, 1] = True
    env.owner[1, 3] = P2
    env.army[1, 3] = 8
    env.general[1, 3] = True
    env.step(action(env, 1, 1, RIGHT, FULL), action(env, 1, 3, LEFT, FULL))
    assert env.owner[1, 2] == P1
    assert env.army[1, 2] == 7


def test_conflict_red_tile_blue_bigger():
    # red tile: blue attack (19) beats red total (3+4=7) -> blue captures 12
    env = blank_env()
    env.owner[1, 2] = P1
    env.army[1, 2] = 3
    env.owner[1, 1] = P1
    env.army[1, 1] = 5
    env.general[1, 1] = True
    env.owner[1, 3] = P2
    env.army[1, 3] = 20
    env.general[1, 3] = True
    env.step(action(env, 1, 1, RIGHT, FULL), action(env, 1, 3, LEFT, FULL))
    assert env.owner[1, 2] == P2
    assert env.army[1, 2] == 12


# --- determinism & invariants ---
def _random_act(env, player):
    acts = env.legal_actions(player)
    if not acts:
        return None
    return int(env.rng.choice(acts))


def test_determinism_same_seed():
    def play(seed):
        env = Env(size=10, seed=seed)
        seen = []
        while not env.done and env.turn < 300:
            env.step(_random_act(env, P1), _random_act(env, P2))
            seen.append((env.turn, int(env.army.sum()), env.winner))
        return seen

    assert play(7) == play(7)


def test_random_play_invariants():
    for seed in range(20):
        env = Env(size=10, seed=seed)
        steps = 0
        while not env.done and steps < 500:
            env.step(_random_act(env, P1), _random_act(env, P2))
            steps += 1
            assert (env.army >= 0).all()
