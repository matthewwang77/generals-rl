import json
from generals.engine import Env, P1, P2
from generals.bots import BaselineBot, RandomBot
from generals.replay import ReplayWriter
from generals.play import play_game


def test_replay_roundtrip(tmp_path):
    env = Env(size=10, seed=0)
    bot = BaselineBot(seed=1)
    other = RandomBot(seed=2)
    path = tmp_path / "g.jsonl"
    w = ReplayWriter(str(path))
    play_game(env, bot, other, writer=w)
    w.close()
    lines = [json.loads(l) for l in open(path)]
    assert len(lines) == env.turn
    assert lines[0]["player"] in (P1, P2)
    assert len(lines[0]["army"]) == 10
    assert lines[0]["turn"] == 0
