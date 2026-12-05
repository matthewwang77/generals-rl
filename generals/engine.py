import numpy as np

EMPTY = 0
P1 = 1
P2 = 2
MOUNTAIN = -1
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
N_DIRS = 4
PRODUCE_INTERVAL = 25   # normal tiles produce +1 every this many turns
MOVES_PER_TURN = 2      # each player moves this many times per turn


class Env:
    def __init__(self, size=10, seed=None, max_turns=None):
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.max_turns = max_turns
        self.reset()

    def reset(self):
        n = self.size
        self.owner = np.zeros((n, n), dtype=np.int8)
        self.army = np.zeros((n, n), dtype=np.int32)
        self.city = np.zeros((n, n), dtype=bool)
        self.general = np.zeros((n, n), dtype=bool)
        self.turn = 0
        self.move_seq = 0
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
        self.army[r, c] = int(self.rng.integers(40, 51))  # neutral castle: 40..50

    def _produce(self):
        # Global production: both players' tiles produce simultaneously each turn.
        owned = (self.owner == P1) | (self.owner == P2)
        # cities and generals: +1 every turn
        self.army[owned & (self.city | self.general)] += 1
        # normal tiles: +1 every 25 turns (turn 25, 50, 75, ...)
        if self.turn > 0 and self.turn % PRODUCE_INTERVAL == 0:
            self.army[owned & ~self.city & ~self.general] += 1

    def legal_actions(self, player):
        if self.done:
            return []
        n = self.size
        acts = []
        srcs = np.argwhere((self.owner == player) & (self.army >= 2))
        for r, c in srcs:
            base = (int(r) * n + int(c)) * N_DIRS
            for d, (dr, dc) in enumerate(DIRS):
                rr, cc = int(r) + dr, int(c) + dc
                if 0 <= rr < n and 0 <= cc < n and self.owner[rr, cc] != MOUNTAIN:
                    acts.append(base + d)
        return acts

    def current_player(self):
        return P1 if self.move_seq % 2 == 0 else P2

    def step_one(self, action):
        """Apply the current player's single move (for MCTS tree traversal)."""
        assert not self.done
        if self.move_seq == 0:
            self._produce()
        p = self.current_player()
        if action is not None:
            self._apply_move(p, action)
        self.move_seq = (self.move_seq + 1) % (2 * MOVES_PER_TURN)
        if self.move_seq == 0:
            self.turn += 1
            if self.max_turns is not None and self.turn >= self.max_turns:
                self.done = True      # 回合上限：和棋（winner 保持 None）
        return self.get_state(), self.done

    def step(self, a1, a2):
        """One move-round: P1 moves, then P2 moves (a turn = 2 move-rounds)."""
        self.step_one(a1)
        if not self.done:
            self.step_one(a2)
        return self.get_state(), self.done

    def _apply_move(self, p, action):
        n = self.size
        d = action % N_DIRS
        src = action // N_DIRS
        r, c = src // n, src % n
        dr, dc = DIRS[d]
        rr, cc = r + dr, c + dc
        N = self.army[r, c]
        m = N - 1  # full move: move all but 1
        self.army[r, c] -= m
        to = self.owner[rr, cc]
        de = self.army[rr, cc]
        if to == p:
            self.army[rr, cc] += m          # reinforce own tile
        elif to == EMPTY and de == 0:
            self.owner[rr, cc] = p          # freely occupy empty tile
            self.army[rr, cc] = m
        else:
            # enemy tile OR neutral-with-army (e.g. neutral castle): conquer if m > de
            if m > de:
                self.owner[rr, cc] = p
                self.army[rr, cc] = m - de
                if self.general[rr, cc]:
                    self.done = True
                    self.winner = p
            else:
                self.army[rr, cc] = de - m  # defender (or neutral) keeps de - m

    def _reward(self, p):
        if self.done:
            return 1.0 if self.winner == p else -1.0
        return 0.0

    def visible_mask(self, player):
        """Each owned tile gives vision of itself + 4 neighbors (1-tile radius)."""
        n = self.size
        vis = np.zeros((n, n), dtype=bool)
        for r, c in np.argwhere(self.owner == player):
            vis[r, c] = True
            for dr, dc in DIRS:
                rr, cc = r + dr, c + dc
                if 0 <= rr < n and 0 <= cc < n:
                    vis[rr, cc] = True
        return vis

    def leaderboard(self):
        return [
            {"name": "红", "color": "red",
             "army": int(self.army[self.owner == P1].sum()),
             "land": int((self.owner == P1).sum())},
            {"name": "蓝", "color": "blue",
             "army": int(self.army[self.owner == P2].sum()),
             "land": int((self.owner == P2).sum())},
        ]

    def to_channels(self, player):
        n = self.size
        enemy_p = P1 if player == P2 else P2
        # 敌方将军位置是固定已知常量 ((n-2,n-2))，不是迷雾隐藏的信息——恒视为可见。
        # 这样它出现在 enemy/army/general 通道里，网络才能用「离敌方将军多远」这个
        # 唯一指向胜利的信号（单独加一个通道网络学不动，实测全迷雾恒 0 胜）。
        enemy_general_mask = (self.general & (self.owner == enemy_p)).astype(np.float32)
        vis = np.maximum(self.visible_mask(player).astype(np.float32), enemy_general_mask)
        mine = ((self.owner == player) & (vis > 0)).astype(np.float32)
        enemy = ((self.owner == P1) | (self.owner == P2)) & (self.owner != player) & (vis > 0)
        enemy = enemy.astype(np.float32)
        army = (self.army / 50.0 * vis).astype(np.float32)
        city = (self.city & (vis > 0)).astype(np.float32)
        general = (self.general & (vis > 0)).astype(np.float32)
        mountain = ((self.owner == MOUNTAIN) & (vis > 0)).astype(np.float32)
        return np.stack([mine, enemy, army, city, general, mountain, vis], axis=0)

    def clone(self):
        import copy
        return copy.deepcopy(self)

    def get_state(self):
        return {"owner": self.owner.copy(), "army": self.army.copy(),
                "city": self.city.copy(), "general": self.general.copy(),
                "turn": self.turn}
