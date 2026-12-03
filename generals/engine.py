import numpy as np

EMPTY = 0
P1 = 1
P2 = 2
MOUNTAIN = -1
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
N_DIRS = 4


class Env:
    def __init__(self, size=10, seed=None):
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        n = self.size
        self.owner = np.zeros((n, n), dtype=np.int8)
        self.army = np.zeros((n, n), dtype=np.int32)
        self.city = np.zeros((n, n), dtype=bool)
        self.general = np.zeros((n, n), dtype=bool)
        self.turn = 0
        self.done = False
        self.winner = None
        self._gen_map()
        return self.get_state()

    def _gen_map(self):
        n = self.size
        self._place_general(P1, (1, 1))
        self._place_general(P2, (n - 2, n - 2))
        for _ in range(int(n * n * 0.06)):
            r = int(self.rng.integers(0, n))
            c = int(self.rng.integers(0, n))
            self._place_mountain(r, c)
            self._place_mountain(n - 1 - r, n - 1 - c)
        for _ in range(int(n * n * 0.04)):
            r = int(self.rng.integers(0, n))
            c = int(self.rng.integers(0, n))
            self._place_city(r, c)
            self._place_city(n - 1 - r, n - 1 - c)

    def _place_general(self, p, pos):
        r, c = pos
        self.owner[r, c] = p
        self.army[r, c] = 1
        self.general[r, c] = True

    def _place_mountain(self, r, c):
        if self.owner[r, c] != EMPTY or self.general[r, c]:
            return
        if self._near_general(r, c):
            return
        self.owner[r, c] = MOUNTAIN

    def _near_general(self, r, c):
        for dr, dc in DIRS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.size and 0 <= cc < self.size and self.general[rr, cc]:
                return True
        return False

    def _place_city(self, r, c):
        if self.owner[r, c] != EMPTY or self.general[r, c] or self.city[r, c]:
            return
        self.city[r, c] = True

    def _produce(self, p):
        mine = self.owner == p
        self.army[mine] += 1
        self.army[mine & self.city] += 1

    def _apply_move(self, p, action):
        n = self.size
        d = action % N_DIRS
        idx = action // N_DIRS
        r, c = idx // n, idx % n
        dr, dc = DIRS[d]
        rr, cc = r + dr, c + dc
        m = self.army[r, c] // 2
        self.army[r, c] -= m
        to = self.owner[rr, cc]
        if to == EMPTY or to == p:
            self.owner[rr, cc] = p
            self.army[rr, cc] += m
        else:
            de = self.army[rr, cc]
            if m > de:
                self.owner[rr, cc] = p
                self.army[rr, cc] = m - de
                if self.general[rr, cc]:
                    self.done = True
                    self.winner = p
            else:
                self.army[rr, cc] = de - m

    def get_state(self):
        return {"owner": self.owner.copy(), "army": self.army.copy(),
                "city": self.city.copy(), "general": self.general.copy(),
                "turn": self.turn}
