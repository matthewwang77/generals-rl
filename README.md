# Generals RL

Generals.io 风格引擎 + 强化学习训练。v0：引擎 + 基线 bot + 回放器 + 行为克隆。

## Quickstart

```bash
pip install -r requirements.txt
pytest -q                                  # 跑测试
python -m generals.cli play --seed 0 --replay out.jsonl   # 打一局并写回放
# 用浏览器打开 viewer/replay.html，加载 out.jsonl 回放
python -m generals.cli gen_dataset --games 200 --out data.npz
python -m generals.cli train --data data.npz --epochs 10 --out model.pt
python -m generals.cli eval --model model.pt --opponent baseline --games 20
```
