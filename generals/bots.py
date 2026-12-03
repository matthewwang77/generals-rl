import numpy as np
from .engine import EMPTY, P1, P2, MOUNTAIN, DIRS, N_DIRS


class RandomBot:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, env):
        acts = env.legal_actions()
        if not acts:
            return None
        return int(self.rng.choice(acts))
