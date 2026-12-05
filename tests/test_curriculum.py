from generals.curriculum import learnability, train_curriculum, ALL


def test_scenarios_are_learnable():
    """S1–S5 每个场景 BC 策略头都应显著高于随机基线（0.25）。

    S2（三步规划）天然最难，阈值放宽到 0.5；其余要求 0.8。"""
    for kind in ALL:
        acc = learnability(kind, n_train=300, n_test=80, epochs=12, seed=0)
        threshold = 0.5 if kind == "s2" else 0.8
        assert acc > threshold, f"{kind} 可学习性不足：{acc:.2f} <= {threshold}"


def test_curriculum_mixed_training_runs():
    """混合训练 + 优先采样能跑通，且每轮都记录五个场景的准确率。"""
    net, history = train_curriculum(rounds=2, per_round=120, epochs=5, seed=0)
    assert len(history) == 2
    for accs in history:
        assert set(accs) == set(ALL)
        assert all(0.0 <= v <= 1.0 for v in accs.values())
