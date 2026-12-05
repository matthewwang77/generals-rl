from generals.curriculum import learnability, ALL


def test_scenarios_are_learnable():
    """S1–S5 每个场景 BC 策略头都应显著高于随机基线（0.25）。

    S2（三步规划）天然最难，阈值放宽到 0.5；其余要求 0.8。"""
    for kind in ALL:
        acc = learnability(kind, n_train=300, n_test=80, epochs=12, seed=0)
        threshold = 0.5 if kind == "s2" else 0.8
        assert acc > threshold, f"{kind} 可学习性不足：{acc:.2f} <= {threshold}"
