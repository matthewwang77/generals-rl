# Generals RL

Generals.io 风格引擎 + 强化学习训练。v1：完整引擎 + 基线 bot + 回放器 + 行为克隆 + AlphaZero（Dual-Head 价值网络 + MCTS + 课程学习）。

## 模块

| 模块 | 作用 |
|---|---|
| `generals/engine.py` | 游戏引擎（同时制 2 步/回合、迷雾、产兵、战斗、胜负） |
| `generals/bots.py` | 手写基线 bot（扇形开局 + 城堡集结 + 进攻优先） |
| `generals/bc.py` | 行为克隆（PolicyNet、DAgger） |
| `generals/az.py` | AlphaZero：AZNet（policy + win 头 + adv 头）、MCTS、warm_start、自对弈、对抗训练 |
| `generals/scenarios.py` | S1–S5 五个 5×5 战术场景（短手数、明确成功条件） |
| `generals/curriculum.py` | 课程学习：场景变体生成 + greedy expert + 优先采样 + 任务成功率 |
| `generals/experiments.py` | 可复现诊断实验（Fixed Strategic Plan / value 消融 / 模仿 vs 成功） |
| `generals/serve.py` / `human.py` | 网页 / 终端人机对战 |
| `generals/replay.py` / `viewer/` | 回放系统 |

## Quickstart

```bash
pip install -r requirements.txt
pytest -q                                        # 48 个测试
python -m generals.cli play --seed 0 --replay out.jsonl   # 打一局并写回放
python -m generals.cli serve                       # 浏览器人机对战（WASD 操作）

# 行为克隆
python -m generals.cli gen_dataset --games 200 --out data.npz
python -m generals.cli train --data data.npz --epochs 10 --out model.pt

# AlphaZero
python -m generals.cli az_train --size 5 --mode vs_pass --iters 4

# 诊断实验
python -m generals.experiments imitation          # 模仿 vs 任务成功
python -m generals.experiments fsp                # Fixed Strategic Plan
python -m generals.experiments ablation           # value mix 消融
```

## 当前结论

- 局部战术（S1–S5）网络都能学会（模仿 95–100%，任务成功 65–100%）。
- 完整 5×5 游戏仍无法稳定获胜。经 Fixed Strategic Plan 实验定位：瓶颈是「扇形扩张 → 集结 → 择时总攻」这套**多阶段协调**，静态价值函数表达不了、浅层 MCTS 也搜不到。
- 详见 `docs/PROGRESS.md`（进度 + 诊断链）和 `docs/FINDINGS.md`（科研发现）。
