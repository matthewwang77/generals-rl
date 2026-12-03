import torch
import torch.nn as nn
from .bc import n_actions


class AZNet(nn.Module):
    """AlphaZero 网络：f(状态) -> (策略 logits, 价值 ∈ [-1, 1])。"""

    def __init__(self, size=10):
        super().__init__()
        self.n_actions = n_actions(size)
        self.trunk = nn.Sequential(
            nn.Conv2d(7, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * size * size, 256), nn.ReLU(),
        )
        self.policy_head = nn.Linear(256, self.n_actions)
        self.value_head = nn.Linear(256, 1)

    def forward(self, x):
        h = self.trunk(x)
        policy = self.policy_head(h)
        value = torch.tanh(self.value_head(h)).squeeze(-1)
        return policy, value
