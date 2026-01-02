# models/critic.py
from __future__ import annotations
import torch
import torch.nn as nn


class QCritic(nn.Module):
    """
    Q(s, u) critic over distribution parameters u (logits).
    Input: [state, u]
    Output: scalar Q value
    """
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, u], dim=-1)
        return self.net(x).squeeze(-1)


class VCritic(nn.Module):
    """
    V(s) critic baseline for standard (categorical) actor-critic.
    """
    def __init__(self, obs_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)

