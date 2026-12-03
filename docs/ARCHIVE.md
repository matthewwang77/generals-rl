# v0 归档 与 v1 计划

> 项目：Generals.io 风格游戏引擎 + AI 训练（机器学习研究项目）
> 存档日期：2026-12-03

## 一句话概括

在本地搭了一个 generals.io 风格的策略游戏（**同时制**：每回合双方各走一步；走法为**全移**（走 N−1、原地留 1）；城市 40–50 初始兵力、每回合 +1，普通格每 25 回合 +1），做了手写规则 AI（基线 bot，对随机 ~100% 胜率），并用「行为克隆」（监督学习）训练了一个神经网络来模仿它。v0 验证了引擎和训练管线，也发现了行为克隆的根本局限；v1 将用 AlphaZero（强化学习自对弈）真正学会下棋。

## v0 已完成

| 文件 | 作用 |
|---|---|
| `generals/engine.py` | 游戏引擎：棋盘状态、每回合生产/移动/战斗、胜负判定 |
| `generals/bots.py` | 两个 AI：`RandomBot`（乱走）、`BaselineBot`（手写策略） |
| `generals/replay.py` | 把整局棋写成 JSONL 文件，供回放 |
| `generals/play.py` | 对局循环：让两个 AI 一直下到分出胜负 |
| `generals/bc.py` | 行为克隆：造数据、CNN 网络、训练、DAgger、评估、winning-move override |
| `generals/cli.py` | 命令行入口：`play` / `gen_dataset` / `train` / `eval` / `dagger` |
| `viewer/replay.html` | 浏览器回放器（单文件，无需服务器） |
| `tests/` | 28 个测试，全部通过 |

## v0 关键发现（行为克隆的局限）

- 基线 bot 对随机 bot 胜率 ~90%。
- 但「克隆体」（模仿基线 bot 的神经网络）在真正对局里 **0 胜**。
- 两个原因：
  1. **稀有制胜着法**：吃将军一局只出现一次，样本占比极低，网络学不会「能赢必赢」。
  2. **误差复利 / 分布漂移**：每步 ~10% 的偏差，几百步后彻底跑偏，退化成死循环。
- 结论：这正是需要强化学习的原因。

## 怎么跑

```bash
python3 -m pytest -q                                          # 跑测试（28 通过）
python3 -m generals.cli play --seed 0 --replay out.jsonl       # 打一局并写回放
python3 -m generals.cli gen_dataset --games 200 --out data.npz # 造训练数据
python3 -m generals.cli train --data data.npz --epochs 10 --out model.pt   # 训练
python3 -m generals.cli dagger --iterations 10 --out model.pt # DAgger 训练
python3 -m generals.cli eval --model model.pt --opponent random          # 评估胜率
# 用浏览器打开 viewer/replay.html，加载 out.jsonl 即可回放
```

## v1 计划（TODO）— AlphaZero 自对弈强化学习

1. **网络加「价值头」**：`f(状态) → (策略 π, 价值 v)`。
2. **MCTS 蒙特卡洛树搜索**：用网络指导搜索，选最好的走法。
3. **自对弈**：当前最优网络和自己下，记录 `(状态, 搜索改进后的策略, 最终胜负)`。
4. **训练**：`交叉熵(策略) + MSE(价值 vs 胜负)`（标准 AlphaZero 损失）。
5. **评估晋升**：新网络对战旧网络/基线 bot，Elo 追踪，赢了才保留。

**前置条件（必须先做）**：加「和棋规则 / 回合上限」，让自对弈能终局，价值头才有 `±1` 信号。

## 相关文档

- 设计文档：`docs/superpowers/specs/2026-12-03-generals-rl-design.md`（§12 记录了 v0 结论）
- 实现计划：`docs/superpowers/plans/2026-12-03-generals-v0.md`（含实现中发现并修复的偏差）
