import numpy as np


def search_opening(env, player, horizon_turns=25, beam=60):
    """Beam search：找前 horizon_turns 回合内 `player` 占地最多的走法序列（假设对手不动）。

    返回走法列表（含 None 表示「等待攒兵」）。
    """
    states = [(env.clone(), [])]
    for _ in range(horizon_turns * 2):  # 每回合 2 个走步轮
        cands = []
        for e, moves in states:
            if e.done:
                cands.append((e, moves))
                continue
            if e.current_player() == player:
                for a in e.legal_actions(player) + [None]:  # None = 等待
                    ne = e.clone()
                    ne.step_one(a)
                    if not ne.done:
                        ne.step_one(None)  # 对手不动
                    cands.append((ne, moves + [a]))
            else:  # 对手的回合：pass
                ne = e.clone()
                ne.step_one(None)
                cands.append((ne, moves))
        cands.sort(key=lambda t: (int((t[0].owner == player).sum()),
                                  int(t[0].army[t[0].owner == player].sum())),
                   reverse=True)
        states = cands[:beam]
    return states[0][1]
