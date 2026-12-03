import numpy as np
from generals.engine import Env, P1, P2
from generals.bots import RandomBot


def test_random_bot_always_legal():
    env = Env(size=10, seed=0)
    bot = RandomBot(seed=1)
    for _ in range(200):
        if env.done:
            break
        a = bot.act(env)
        assert a is None or a in env.legal_actions()
        env.step(a)


from generals.engine import MOUNTAIN, DIRS, N_DIRS
from generals.bots import BaselineBot


def action(env, r, c, d):
    return (r * env.size + c) * N_DIRS + d


def blank_env(size=4):
    from generals.engine import EMPTY
    env = Env(size=size, seed=0)
    env.owner[:] = EMPTY
    env.army[:] = 0
    env.city[:] = False
    env.general[:] = False
    env.turn = 0
    env.done = False
    env.winner = None
    return env


def test_baseline_takes_free_general():
    env = blank_env()
    env.owner[1, 1] = P1
    env.army[1, 1] = 10
    env.general[1, 1] = True
    env.owner[1, 2] = P2
    env.army[1, 2] = 1
    env.general[1, 2] = True
    bot = BaselineBot(seed=0)
    a = bot.act(env)
    assert a == action(env, 1, 1, DIRS.index((0, 1)))


def test_baseline_prefers_city_over_empty():
    env = blank_env()
    env.owner[2, 2] = P1
    env.army[2, 2] = 10
    env.general[2, 2] = True
    env.city[3, 2] = True      # city down
    # empty down-right
    bot = BaselineBot(seed=0)
    a = bot.act(env)
    assert a == action(env, 2, 2, DIRS.index((1, 0)))


def test_baseline_beats_random():
    wins = 0
    games = 20
    for seed in range(games):
        env = Env(size=10, seed=seed)
        b1 = BaselineBot(seed=seed)
        b2 = RandomBot(seed=seed + 1)
        while not env.done:
            p = env.current_player()
            env.step(b1.act(env) if p == P1 else b2.act(env))
        if env.winner == P1:
            wins += 1
    assert wins >= 0.7 * games
