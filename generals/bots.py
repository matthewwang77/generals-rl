import numpy as np
from .engine import EMPTY, P1, P2, MOUNTAIN, DIRS, N_DIRS, N_MOVES, HALF, FULL


class RandomBot:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, env, player):
        acts = env.legal_actions(player)
        if not acts:
            return None
        return int(self.rng.choice(acts))


class BaselineBot:
    """攒兵 -> 攻城堡（唯一经济） -> 雪球 -> 碾压敌方将军。"""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.enemy_general = None

    def act(self, env, player):
        acts = env.legal_actions(player)
        if not acts:
            return None
        self._track_general(env, player)
        enemy = P1 if player == P2 else P2

        # 1. 能一步吃将军就吃
        a = self._find_win(env, player, enemy, acts)
        if a is not None:
            return a

        # 2. 能攻下中立城堡就攻（经济核心）
        a = self._find_castle_conquer(env, acts)
        if a is not None:
            return a

        # 3. 便宜攻下敌方格子/城堡（削弱对方）
        a = self._find_attack(env, enemy, acts)
        if a is not None:
            return a

        # 4. 前期扩张：turn 25 之前占空地，吃 25 回合的兵力爆发 + 攒防御纵深
        if env.turn < 25:
            a = self._expand(env, player, acts)
            if a is not None:
                return a

        # 3. 朝目标进军：兵力不够时目标是最近的城堡，够强则目标改为敌方将军
        target = self._objective(env, player, enemy)
        a = self._march(env, player, enemy, acts, target)
        if a is not None:
            return a
        return acts[0]

    def _track_general(self, env, player):
        enemy = P1 if player == P2 else P2
        idxs = np.argwhere(env.general & (env.owner == enemy))
        if len(idxs):
            self.enemy_general = (int(idxs[0][0]), int(idxs[0][1]))

    def _decode(self, env, a):
        n = env.size
        mt = a % N_MOVES
        idx = a // N_MOVES
        d = idx % N_DIRS
        src = idx // N_DIRS
        return src // n, src % n, d, mt

    def _move_amount(self, N, mt):
        return (N - 1) if mt == FULL else (N // 2)

    def _find_win(self, env, player, enemy, acts):
        for a in acts:
            r, c, d, mt = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            m = self._move_amount(env.army[r, c], mt)
            if (env.owner[rr, cc] == enemy and env.general[rr, cc]
                    and m > env.army[rr, cc]):
                return a
        return None

    def _find_castle_conquer(self, env, acts):
        best, best_m = None, -1
        for a in acts:
            r, c, d, mt = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            if env.owner[rr, cc] == EMPTY and env.city[rr, cc]:
                m = self._move_amount(env.army[r, c], mt)
                if m > env.army[rr, cc] and m > best_m:
                    best, best_m = a, m
        return best

    def _find_attack(self, env, enemy, acts):
        best, best_score = None, -1e9
        for a in acts:
            r, c, d, mt = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            if env.owner[rr, cc] == enemy and not env.general[rr, cc]:
                m = self._move_amount(env.army[r, c], mt)
                de = env.army[rr, cc]
                if m > de:
                    # 便宜吃敌（尤其敌城堡，是对方经济）
                    score = (m - de) + (20.0 if env.city[rr, cc] else 0.0)
                    if score > best_score:
                        best, best_score = a, score
        return best

    def _expand(self, env, player, acts):
        # 占空地：半移便宜地认领领土，供 25 回合爆发和防御纵深
        best, best_score = None, -1e9
        for a in acts:
            r, c, d, mt = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            if env.owner[rr, cc] == EMPTY and env.army[rr, cc] == 0:
                score = 2.0
                if mt == HALF:
                    score += 1.0          # 半移认领便宜，保持源格子存活
                if env.army[r, c] >= 4:
                    score += 0.5          # 用「出得起兵」的格子去认领
                if score > best_score:
                    best, best_score = a, score
        return best

    def _objective(self, env, player, enemy):
        my_army = int(env.army[env.owner == player].sum())
        enemy_army = int(env.army[env.owner == enemy].sum())
        castles = np.argwhere(env.city & (env.owner == EMPTY))
        # still castles to take, and no decisive lead -> grow economy first
        if len(castles) and my_army < enemy_army + 60:
            return self._nearest(env, player, castles)
        idxs = np.argwhere(env.general & (env.owner == enemy))
        return (int(idxs[0][0]), int(idxs[0][1])) if len(idxs) else None

    def _nearest(self, env, player, candidates):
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
        best, bestd = None, 1e9
        for cand in candidates:
            r, c = int(cand[0]), int(cand[1])
            if 0 <= dist[r, c] < bestd:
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
            r, c, d, mt = self._decode(env, a)
            rr, cc = r + DIRS[d][0], c + DIRS[d][1]
            if not np.isfinite(dist[r, c]):
                continue
            de = env.army[rr, cc]
            # 攻不下的受守格（敌方格子或中立城堡）不硬上，等兵力集结
            if de > 0 and env.owner[rr, cc] != player and self._move_amount(env.army[r, c], mt) <= de:
                continue
            val = -dist[rr, cc] * 10.0 + env.army[r, c] * 0.05
            if mt == FULL and env.army[r, c] >= 15:
                val += 1.0  # 大军全移更高效（集中兵力，不拆散）
            if val > best_val:
                best_val, best_a = val, a
        return best_a
