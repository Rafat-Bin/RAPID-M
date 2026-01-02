# models/actor.py
from __future__ import annotations
import torch
import torch.nn as nn


class Actor(nn.Module):
    """
    Maps state -> distribution parameters (logits).
    In DP setting, logits are treated as the "action" u in parameter space.
    """
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)  # logits

