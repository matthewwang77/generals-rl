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
