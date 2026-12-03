import json
from generals.engine import Env
from generals.bots import RandomBot, BaselineBot
from generals.replay import ReplayWriter
from generals.play import play_game


def test_replay_roundtrip(tmp_path):
    env = Env(size=10, seed=0)
    b = BaselineBot(seed=0)
    r = RandomBot(seed=1)
    path = tmp_path / "g.jsonl"
    w = ReplayWriter(str(path))
    play_game(env, b, r, writer=w, max_steps=500)
    w.close()
    lines = [json.loads(l) for l in open(path)]
    assert len(lines) == env.turn
    assert "a1" in lines[0] and "a2" in lines[0]
    assert len(lines[0]["army"]) == 10
