# Colab 部署指南（v1 AlphaZero 训练）

目标：把本地这份代码搬到 Google Colab（免费 GPU），大规模训练 v1 的 AlphaZero 网络。

## 前置：打包代码

Colab 里跑训练只需要 `generals/` 这个包（引擎 + bot + bc + az）。在本地项目根目录执行：

```bash
cd /Users/mattsmacair/Desktop/Generals
zip -r generals.zip generals/
```

得到一个 `generals.zip`。

## Colab 步骤

打开 [colab.research.google.com](https://colab.research.google.com)，新建一个笔记本，按顺序跑下面的 cell。

### Cell 1：上传并解压

```python
from google.colab import files
import zipfile, os

uploaded = files.upload()          # 选择 generals.zip
for name in uploaded:
    with zipfile.ZipFile(name, 'r') as z:
        z.extractall('.')
print(os.listdir('.'))
```

### Cell 2：装依赖

```python
!pip install -q torch
```

（Colab 默认已带 torch，这步基本是幂等的。）

### Cell 3：确认 GPU 可用

```python
import torch
print("cuda:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
```

我们的代码会自动用 `cuda`（Colab GPU）而不是 `mps`/`cpu`，无需改任何东西。

### Cell 4：开始训练

```python
!python -m generals.cli az_train \
    --iters 20 --games 50 --sims 50 --epochs 5 \
    --max-turns 200 --eval-games 10 --out az_model.pt
```

参数含义：
- `--iters`：迭代轮数（自对弈 → 训练 → 评估 算一轮）。
- `--games`：每轮自对弈多少局（越多，数据越多、越慢）。
- `--sims`：MCTS 每次走子做多少次模拟（越多，走子越强、越慢）。
- `--epochs`：每轮训练几个 epoch。
- `--max-turns`：回合上限（和棋），自对弈必终局的保证。
- `--eval-games`：每轮评估打几局。

### Cell 5：训练完评估

```python
!python -m generals.cli az_eval \
    --model az_model.pt --opponent baseline --games 20 --sims 50 --max-turns 200
```

### Cell 6：下载训练好的模型回本地

```python
from google.colab import files
files.download('az_model.pt')
```

## 关键提醒

1. **冷启动很慢**：AlphaZero 从随机权重开始，前几轮自对弈几乎是随机局（价值全是和棋 0），网络学不到「赢」。要突破随机阶段通常需要**几千局**。所以 `--games 50 --iters 20` 只是热身，真正出效果要 `--games 200+ --iters 50+`。
2. **Colab 免费 GPU 有会话限制**：免费版连续跑几小时会被断，建议：
   - 每轮把 `az_model.pt` 存下来（代码已每轮 `torch.save`）；
   - 断线后用 Cell 1 重新上传 `generals.zip`，再加载上次的模型继续（可以改成 `train_loop` 支持 `--load`，见下方「断点续训」）。
3. **先小后大**：先用 `--games 5 --sims 15 --iters 3` 确认代码在 Colab 能跑通，再放大。

## 断点续训（可选改进）

当前 `train_loop` 每次从随机网络开始。想支持断点续训，给 `az.py` 的 `train_loop` 加个 `load` 参数即可：

```python
def train_loop(..., load=None):
    net = AZNet(size=size)
    if load is not None:
        net.load_state_dict(torch.load(load, map_location="cpu"))
    ...
```

## 备选：用 GitHub 同步（适合长期迭代）

1. 本地 `git init` 后推到 GitHub（`git remote add origin <url> && git push`）。
2. Colab 里 `!git clone <url>` 替代 Cell 1 的上传。
3. 好处：改代码后重新 clone 即可，不用反复传 zip。
