# algorithms/baseline_actor_critic.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from models.actor import Actor
from models.critic import VCritic


@dataclass
class BaselineACConfig:
    gamma: float = 0.99
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    entropy_coef: float = 1e-3
    grad_clip: float = 1.0
    device: str = "cpu"


class BaselineActorCritic:
    """
    Standard categorical actor-critic for discrete actions:
      - Actor outputs logits over actions
      - Sample action a ~ Categorical(pi(.|s))
      - Critic learns V(s)
      - Actor update uses advantage: A = r + gamma V(s') - V(s)
    """
    def __init__(self, obs_dim: int, act_dim: int, cfg: BaselineACConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        self.actor = Actor(obs_dim, act_dim).to(self.device)
        self.critic = VCritic(obs_dim).to(self.device)

        self.actor_opt = Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = Adam(self.critic.parameters(), lr=cfg.critic_lr)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> int:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.actor(obs)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample().item()
        return int(a)

    def update(self, obs_np: np.ndarray, action: int, reward: float, next_obs_np: np.ndarray, done: bool) -> Dict[str, float]:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)

        v = self.critic(obs)
        with torch.no_grad():
            v_next = self.critic(next_obs)
            target = torch.as_tensor(reward, dtype=torch.float32, device=self.device) + self.cfg.gamma * (1.0 - float(done)) * v_next
            adv = target - v

        # Critic loss
        critic_loss = F.mse_loss(v, target)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip)
        self.critic_opt.step()

        # Actor loss (policy gradient with advantage)
        logits = self.actor(obs)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(torch.tensor(action, device=self.device))
        entropy = dist.entropy().mean()

        actor_loss = -(logp * adv.detach()).mean() - self.cfg.entropy_coef * entropy

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
        self.actor_opt.step()

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "entropy": float(entropy.item()),
            "v": float(v.item()),
            "target_v": float(target.item()),
            "adv": float(adv.item()),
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

