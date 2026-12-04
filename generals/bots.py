import numpy as np
from .engine import EMPTY, P1, P2, MOUNTAIN, DIRS, N_DIRS
from .opening import search_opening


class RandomBot:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, env, player):
        acts = env.legal_actions(player)
        if not acts:
            return None
        return int(self.rng.choice(acts))


class PassBot:
    """永远不动的对手（课程学习第一级：让网络学会「抓将军」）。"""

    def act(self, env, player):
        return None


class BaselineBot:
    """前期扩地攒爆发 -> 攒兵攻城堡 -> 便宜吃敌 -> 雪球碾压敌方将军。"""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.enemy_general = None
        self._opening = None    # 搜索出的最优开局走法序列
        self._opening_idx = 0

    def act(self, env, player):
        acts = env.legal_actions(player)
        if not acts:
            return None
        vis = env.visible_mask(player)
        self._track_general(env, player, vis)
        enemy = P1 if player == P2 else P2

        # 1. 能一步吃将军就吃
        a = self._find_win(env, player, enemy, acts)
        if a is not None:
            return a

        # 2. 城堡数齐平/领先 + 发现敌人 → 进攻优先于吃城堡
        my_castles = int(((env.owner == player) & env.city).sum())
        enemy_castles = int(((env.owner == enemy) & env.city).sum())
        if self.enemy_general is not None and my_castles >= enemy_castles:
            a = self._march(env, player, enemy, acts, self.enemy_general)
            if a is not None:
                return a

        # 3. 能攻下中立城堡就攻
        a = self._find_castle_conquer(env, acts)
        if a is not None:
            return a

        # 3a. 软攻城堡（先削一刀，下一股补刀吃下）
        a = self._find_castle_soften(env, acts)
        if a is not None:
            return a

        # 3b. 散兵集结吃城堡（周围散兵加起来够，就朝它汇兵）
        a = self._find_castle_gather(env, player, enemy, vis, acts)
        if a is not None:
            return a

        # 4. 便宜攻下敌方格子/城堡
        a = self._find_attack(env, enemy, acts)
        if a is not None:
            return a

        # 5. 发现敌方将军（城堡落后时）→ 进攻
        if self.enemy_general is not None:
            a = self._march(env, player, enemy, acts, self.enemy_general)
            if a is not None:
                return a

        # 5. 扩张：用搜索出的最优开局（扇形围地），失效则回退启发式
        cheap_empty = np.argwhere((env.owner == EMPTY) & (env.army == 0) & vis)
        my_land = int((env.owner == player).sum())
        if len(cheap_empty) > 0 and my_land < 25:
            if self._opening is None:
                self._opening = search_opening(env, player, horizon_turns=25, beam=60)
                self._opening_idx = 0
            while self._opening_idx < len(self._opening):
                a = self._opening[self._opening_idx]
                self._opening_idx += 1
                if a is None:
                    return None  # 等待攒兵
                if a in acts:
                    return a
                # 非法（对手干扰），继续试序列下一步
            # 序列用完/失效：回退到「朝敌方国王塔」启发式
            n = env.size
            er, ec = (n - 2, n - 2) if player == P1 else (1, 1)
            target, bestd = None, 1e9
            for cand in cheap_empty:
                r, c = int(cand[0]), int(cand[1])
                d = abs(r - er) + abs(c - ec)
                if d < bestd:
                    bestd, target = d, (r, c)
            a = self._march(env, player, enemy, acts, target)
            if a is not None:
                return a

        # 6. 攻城
        castles = np.argwhere(env.city & (env.owner == EMPTY) & vis)
        if len(castles):
            a = self._march(env, player, enemy, acts, self._closest(env, player, castles))
            if a is not None:
                return a
        return acts[0]

    def _track_general(self, env, player, vis):
        enemy = P1 if player == P2 else P2
        idxs = np.argwhere(env.general & (env.owner == enemy) & vis)
        if len(idxs):
            self.enemy_general = (int(idxs[0][0]), int(idxs[0][1]))

    def _decode(self, env, a):
        n = env.size
        d = a % N_DIRS
        src = a // N_DIRS
        return src // n, src % n, d

    def _find_win(self, env, player, enemy, acts):
        for a in acts:
            r, c, d = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            m = env.army[r, c] - 1
            if (env.owner[rr, cc] == enemy and env.general[rr, cc]
                    and m > env.army[rr, cc]):
                return a
        return None

    def _find_castle_conquer(self, env, acts):
        best, best_m = None, -1
        for a in acts:
            r, c, d = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            if env.owner[rr, cc] == EMPTY and env.city[rr, cc]:
                m = env.army[r, c] - 1
                if m > env.army[rr, cc] and m > best_m:
                    best, best_m = a, m
        return best

    def _find_castle_soften(self, env, acts):
        """软攻城堡：先用一股兵削城堡，另一股兵下一步就能补刀吃下。"""
        for a in acts:
            r, c, d = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            if env.owner[rr, cc] == EMPTY and env.city[rr, cc]:
                m = env.army[r, c] - 1
                de = env.army[rr, cc]
                if m <= de:
                    for b in acts:
                        r2, c2, d2 = self._decode(env, b)
                        rr2, cc2 = r2 + DIRS[d2][0], c2 + DIRS[d2][1]
                        if (rr2, cc2) == (rr, cc) and (r2, c2) != (r, c):
                            m2 = env.army[r2, c2] - 1
                            if m2 > de - m + 1:  # +1 城堡下回合产兵
                                return a
        return None

    def _find_castle_gather(self, env, player, enemy, vis, acts):
        """附近城堡的散兵加起来能攻下 → 朝城堡集结（散兵汇成一股再吃）。"""
        castles = np.argwhere(env.city & (env.owner == EMPTY) & vis)
        for cand in castles:
            cr, cc = int(cand[0]), int(cand[1])
            nearby = 0
            for r, c in np.argwhere(env.owner == player):
                if abs(r - cr) + abs(c - cc) <= 3:
                    nearby += int(env.army[r, c])
            if nearby > env.army[cr, cc] + 5:  # 散兵总和足够且有余量
                a = self._march(env, player, enemy, acts, (cr, cc))
                if a is not None:
                    return a
        return None

    def _find_attack(self, env, enemy, acts):
        best, best_score = None, -1e9
        for a in acts:
            r, c, d = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            if env.owner[rr, cc] == enemy and not env.general[rr, cc]:
                m = env.army[r, c] - 1
                de = env.army[rr, cc]
                if m > de:
                    # 便宜吃敌（尤其敌城堡，是对方经济）
                    score = (m - de) + (20.0 if env.city[rr, cc] else 0.0)
                    if score > best_score:
                        best, best_score = a, score
        return best

    def _closest(self, env, player, candidates, furthest=False):
        n = env.size
        from collections import deque
        dist = np.full((n, n), -1, dtype=int)
        q = deque()
        for r, c in np.argwhere(env.owner == player):
            dist[int(r), int(c)] = 0
            q.append((int(r), int(c)))
        while q:
            r, c = q.popleft()
            for dr, dc in DIRS:
                rr, cc = r + dr, c + dc
                if (0 <= rr < n and 0 <= cc < n and dist[rr, cc] < 0
                        and env.owner[rr, cc] != MOUNTAIN):
                    dist[rr, cc] = dist[r, c] + 1
                    q.append((rr, cc))
        best, bestd = None, (-1 if furthest else 1e9)
        for cand in candidates:
            r, c = int(cand[0]), int(cand[1])
            if dist[r, c] < 0:
                continue
            if (furthest and dist[r, c] > bestd) or (not furthest and dist[r, c] < bestd):
                best, bestd = (r, c), dist[r, c]
        return best

    def _march(self, env, player, enemy, acts, target):
        if target is None:
            return None
        import heapq

        n = env.size
        tr, tc = target
        dist = np.full((n, n), np.inf)
        dist[tr, tc] = 0.0
        pq = [(0.0, tr, tc)]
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
                if o == enemy or (o == EMPTY and env.army[rr, cc] > 0):
                    w = env.army[rr, cc] + 1.0
                else:
                    w = 1.0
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
            de = env.army[rr, cc]
            # 攻不下的受守格（敌方格子或中立城堡）不硬上，等兵力集结
            if de > 0 and env.owner[rr, cc] != player and env.army[r, c] - 1 <= de:
                continue
            # 只走「向目标推进」的步，杜绝原地来回横跳
            if dist[rr, cc] >= dist[r, c]:
                continue
            val = (dist[r, c] - dist[rr, cc]) * 10.0 + env.army[r, c] * 0.05
            if val > best_val:
                best_val, best_a = val, a
        return best_a
