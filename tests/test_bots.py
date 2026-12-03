import numpy as np
from generals.engine import Env, EMPTY, P1, P2, DIRS, N_DIRS, N_MOVES
from generals.bots import RandomBot, BaselineBot
from generals.play import play_game


def action(env, r, c, d, mt=0):
    return (r * env.size + c) * N_DIRS * N_MOVES + d * N_MOVES + mt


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


def test_random_bot_always_legal():
    env = Env(size=10, seed=0)
    bot = RandomBot(seed=1)
    for _ in range(200):
        if env.done:
            break
        a1 = bot.act(env, P1)
        a2 = bot.act(env, P2)
        assert a1 is None or a1 in env.legal_actions(P1)
        assert a2 is None or a2 in env.legal_actions(P2)
        env.step(a1, a2)


def test_baseline_takes_free_general():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.general[1, 1] = True
    env.owner[1, 2] = P2
    env.army[1, 2] = 1
    env.general[1, 2] = True
    bot = BaselineBot(seed=0)
    a = bot.act(env, P1)
    assert a == action(env, 1, 1, DIRS.index((0, 1)), 0)


def test_baseline_beats_random():
    wins = 0
    games = 10
    for seed in range(games):
        env = Env(size=10, seed=seed)
        b = BaselineBot(seed=seed)
        r = RandomBot(seed=seed + 1)
        winner = play_game(env, b, r, max_steps=2000)
        if winner == P1:
            wins += 1
    assert wins >= 0.5 * games
