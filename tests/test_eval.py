import numpy as np
from generals.eval import wilson_ci, evaluate, evaluate_tiers
from generals.bots import PassBot


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(25, 50)
    assert 0.0 <= lo <= 25 / 50 <= hi <= 1.0
    lo0, hi0 = wilson_ci(0, 50)
    assert lo0 == 0.0 and hi0 <= 1.0


def test_evaluate_returns_consistent_shape():
    r = evaluate(lambda: PassBot(), lambda: PassBot(), n_games=4, size=5, max_turns=40)
    assert set(r) == {"win", "ci_low", "ci_high", "draw", "loss"}
    assert 0.0 <= r["win"] <= 1.0
    assert abs(r["win"] + r["draw"] + r["loss"] - 1.0) < 1e-9


def test_evaluate_tiers_runs():
    results = evaluate_tiers(lambda: PassBot(), n_games=3, size=5, max_turns=40, verbose=False)
    assert set(results) == {"L1 PassBot", "L2 RandomBot", "L3 BaselineBot"}
