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
    """扩张占经济 -> 聚兵 -> 沿最小抵抗路径向敌方将军出击；标记并追踪敌方将军。"""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.enemy_general = None

    def act(self, env):
        p = env.current_player()
        acts = env.legal_actions()
        if not acts:
            return None
        self._track_general(env, p)
        enemy = P1 if p == P2 else P2

        # 1. 能一步吃将军就吃
        for a in acts:
            r, c, d = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            if (env.owner[rr, cc] == enemy and env.general[rr, cc]
                    and env.army[r, c] // 2 > env.army[rr, cc]):
                return a

        # 2. 扩张期（前 30 回合，抢经济）或未见敌：贪心扩张
        if env.turn // 2 < 30 or self.enemy_general is None:
            return self._expand(env, p, acts)

        # 3. 出击期：沿最小抵抗路径向敌方将军进军；无路可走则退回扩张
        a = self._march(env, p, enemy, acts)
        if a is not None:
            return a
        return self._expand(env, p, acts)

    def _track_general(self, env, p):
        enemy = P1 if p == P2 else P2
        idxs = np.argwhere(env.general & (env.owner == enemy))
        if len(idxs):
            self.enemy_general = (int(idxs[0][0]), int(idxs[0][1]))

    def _decode(self, env, a):
        n = env.size
        d = a % N_DIRS
        idx = a // N_DIRS
        return idx // n, idx % n, d

    def _march(self, env, p, enemy, acts):
        """最大军力沿最小抵抗路径（按敌方兵力加权）向将军走一步。"""
        import heapq

        n = env.size
        gr, gc = self.enemy_general
        # Dijkstra：从将军出发，站上某格的代价 = 1（我方/空地）或 敌方兵力+1
        dist = np.full((n, n), np.inf)
        dist[gr, gc] = 0.0
        pq = [(0.0, gr, gc)]
        while pq:
            cur, r, c = heapq.heappop(pq)
            if cur > dist[r, c]:
                continue
            for dr, dc in DIRS:
                rr, cc = r + dr, c + dc
                if not (0 <= rr < n and 0 <= cc < n):
                    continue
                o = env.owner[rr, cc]
                if o == MOUNTAIN:
                    continue
                w = env.army[rr, cc] + 1.0 if o == enemy else 1.0
                nd = cur + w
                if nd < dist[rr, cc]:
                    dist[rr, cc] = nd
                    heapq.heappush(pq, (nd, rr, cc))

        best_a, best_val = None, -1e9
        for a in acts:
            r, c, d = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            if not np.isfinite(dist[r, c]):
                continue
            # 打不过将军时别硬上，等邻近兵力集结
            if (env.owner[rr, cc] == enemy and env.general[rr, cc]
                    and env.army[r, c] // 2 <= env.army[rr, cc]):
                continue
            val = -dist[rr, cc] * 10.0 + env.army[r, c] * 0.05
            if env.owner[rr, cc] == enemy:
                val += 2.0
            if val > best_val:
                best_val, best_a = val, a
        return best_a

    def _expand(self, env, p, acts):
        best_a, best_score = None, -1e9
        for a in acts:
            r, c, d = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            to = env.owner[rr, cc]
            score = 0.0
            if to == EMPTY:
                score += 0.2 + (2.0 if env.city[rr, cc] else 0.0)
            elif to == p:
                score += 0.05
            else:
                m = env.army[r, c] // 2
                if m > env.army[rr, cc]:
                    score += 1.0 + (m - env.army[rr, cc]) * 0.1
                else:
                    score -= 3.0
            if score > best_score:
                best_score, best_a = score, a
        return best_a
