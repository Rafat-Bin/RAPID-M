# env/param_action_wrapper.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Dict, Any, Optional

import numpy as np
import gymnasium as gym


@dataclass
class StepInfo:
    sampled_action: int
    probs: np.ndarray


class ParamActionWrapper:
    """
    Shifts the agent-environment boundary:
      - Agent outputs distribution parameters u (logits or probs)
      - Environment samples the discrete action a ~ Categorical(u)
      - The sampled action is used to step the base environment

    This wrapper exposes:
      reset() -> obs
      step(u) -> obs, reward, terminated, truncated, info

    where u is a 1D array-like of size action_dim (logits recommended).
    """

    def __init__(self, env: gym.Env, use_logits: bool = True, seed: Optional[int] = None):
        assert isinstance(env.action_space, gym.spaces.Discrete), "Base env must have Discrete action space."
        self.env = env
        self.use_logits = use_logits
        self.action_dim = env.action_space.n
        self.rng = np.random.default_rng(seed)

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        obs = np.asarray(obs, dtype=np.float32)
        return obs, info

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - np.max(x)
        e = np.exp(x)
        return e / (np.sum(e) + 1e-8)

    def _to_probs(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float32).reshape(-1)
        if u.shape[0] != self.action_dim:
            raise ValueError(f"u must have shape ({self.action_dim},), got {u.shape}.")
        if self.use_logits:
            return self._softmax(u)
        # If u is already probs, clip and renormalize
        p = np.clip(u, 1e-6, 1.0)
        return p / np.sum(p)

    def step(self, u) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        probs = self._to_probs(np.asarray(u, dtype=np.float32))
        a = int(self.rng.choice(self.action_dim, p=probs))
        obs, reward, terminated, truncated, info = self.env.step(a)
        obs = np.asarray(obs, dtype=np.float32)

        # Attach sampling details
        info = dict(info)
        info["param_action"] = StepInfo(sampled_action=a, probs=probs)
        return obs, float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        self.env.close()

