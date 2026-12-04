from generals.engine import Env, P1
from generals.opening import search_opening


def test_search_opening_returns_valid_moves():
    env = Env(size=10, seed=0)
    moves = search_opening(env, P1, horizon_turns=10, beam=20)
    assert isinstance(moves, list)
    assert len(moves) > 0
    # 每个动作要么是 None（等待），要么是合法动作
    e = env.clone()
    for a in moves:
        assert a is None or a in e.legal_actions(P1)
        e.step_one(a)
        if not e.done:
            e.step_one(None)
