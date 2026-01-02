# algorithms/dp_actor_critic.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from models.actor import Actor
from models.critic import QCritic


@dataclass
class DPACConfig:
    gamma: float = 0.99
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    entropy_coef: float = 1e-3
    exploration_noise_std: float = 0.2  # added to logits for exploration
    grad_clip: float = 1.0
    device: str = "cpu"


class DPActorCritic:
    """
    Distribution-Parameterized Actor-Critic:
      - Actor outputs u (logits)
      - Environment samples discrete action from softmax(u)
      - Critic learns Q(s, u)
      - Actor is updated via deterministic gradient in parameter space:
            maximize Q(s, u) + entropy(pi(.|u))
    """
    def __init__(self, obs_dim: int, act_dim: int, cfg: DPACConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        self.actor = Actor(obs_dim, act_dim).to(self.device)
        self.critic = QCritic(obs_dim, act_dim).to(self.device)

        self.actor_opt = Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = Adam(self.critic.parameters(), lr=cfg.critic_lr)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.actor(obs).squeeze(0)
        # Exploration in parameter space (logit noise)
        noise = torch.randn_like(logits) * self.cfg.exploration_noise_std
        u = (logits + noise).cpu().numpy()
        return u

    def update(self, obs_np: np.ndarray, u_np: np.ndarray, reward: float, next_obs_np: np.ndarray, done: bool) -> Dict[str, float]:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        u = torch.as_tensor(u_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)

        # ------- Critic update: TD(0) on Q(s,u) -------
        with torch.no_grad():
            next_u = self.actor(next_obs)  # deterministic next parameter action
            target_q = self.critic(next_obs, next_u)
            y = torch.as_tensor(reward, dtype=torch.float32, device=self.device) + self.cfg.gamma * (1.0 - float(done)) * target_q

        q = self.critic(obs, u)
        critic_loss = F.mse_loss(q, y)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip)
        self.critic_opt.step()

        # ------- Actor update: maximize Q(s, actor(s)) + entropy -------
        actor_u = self.actor(obs)
        actor_q = self.critic(obs, actor_u)

        # entropy of induced categorical distribution softmax(u)
        probs = F.softmax(actor_u, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()

        actor_loss = (-actor_q.mean()) - self.cfg.entropy_coef * entropy

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
        self.actor_opt.step()

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "entropy": float(entropy.item()),
            "q": float(q.item()),
            "target_q": float(y.item()),
        }

    def save(self, path: str) -> None:
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "cfg": self.cfg.__dict__,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])

