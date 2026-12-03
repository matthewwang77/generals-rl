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


class BaselineBot:
    """阶段式启发策略：扩张(1-25) -> 聚兵(25-37) -> 出击(37-50) -> 后期(50+)。"""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.enemy_general = None

    def act(self, env):
        p = env.current_player()
        acts = env.legal_actions()
        if not acts:
            return None
        self._track_general(env, p)
        round_ = env.turn // 2
        if round_ < 25:
            phase = "expand"
        elif round_ < 37:
            phase = "gather"
        elif round_ < 50:
            phase = "attack"
        else:
            phase = "late"
        best, best_score = None, -1e9
        for a in acts:
            s = self._score(env, p, a, phase)
            if s > best_score:
                best, best_score = a, s
        return best

    def _track_general(self, env, p):
        enemy = P1 if p == P2 else P2
        idxs = np.argwhere(env.general & (env.owner == enemy))
        if len(idxs):
            self.enemy_general = (int(idxs[0][0]), int(idxs[0][1]))

    def _score(self, env, p, action, phase):
        n = env.size
        d = action % N_DIRS
        idx = action // N_DIRS
        r, c = idx // n, idx % n
        dr, dc = DIRS[d]
        rr, cc = r + dr, c + dc
        m = env.army[r, c] // 2
        to = env.owner[rr, cc]
        ta = env.army[rr, cc]
        score = 0.0
        if to == EMPTY:
            score += 0.2
            if env.city[rr, cc]:
                score += 2.0
        elif to == p:
            score += 0.05
        else:
            if env.general[rr, cc]:
                score += 100.0
            if m > ta:
                score += 1.0 + (m - ta) * 0.1
            else:
                score -= 3.0
        if phase == "expand" and to == EMPTY:
            score += 0.1
        elif phase == "attack" and to != p:
            score += 0.2
        if self.enemy_general is not None:
            d_now = abs(r - self.enemy_general[0]) + abs(c - self.enemy_general[1])
            d_next = abs(rr - self.enemy_general[0]) + abs(cc - self.enemy_general[1])
            if d_next < d_now:
                score += 0.3
        return score
