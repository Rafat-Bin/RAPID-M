# evaluate.py
from __future__ import annotations
import argparse
import numpy as np
import gymnasium as gym
import torch

from env.param_action_wrapper import ParamActionWrapper
from algorithms.dp_actor_critic import DPActorCritic, DPACConfig
from algorithms.baseline_actor_critic import BaselineActorCritic, BaselineACConfig


def eval_dp(env_id: str, model_path: str, episodes: int, seed: int, device: str):
    env = gym.make(env_id, render_mode=None)
    env.reset(seed=seed)
    wrapped = ParamActionWrapper(env, use_logits=True, seed=seed)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    algo = DPActorCritic(obs_dim, act_dim, DPACConfig(device=device))
    algo.load(model_path)
    algo.actor.eval()
    algo.critic.eval()

    returns = []
    for ep in range(episodes):
        obs, _ = wrapped.reset()
        done = False
        ep_ret = 0.0
        while not done:
            with torch.no_grad():
                obs_t = torch.tensor(obs, dtype=torch.float32, device=torch.device(device)).unsqueeze(0)
                u = algo.actor(obs_t).squeeze(0).cpu().numpy()  # no exploration in eval
            obs, r, terminated, truncated, info = wrapped.step(u)
            done = terminated or truncated
            ep_ret += r
        returns.append(ep_ret)

    wrapped.close()
    print(f"[DP EVAL] episodes={episodes} mean_return={np.mean(returns):.2f} std={np.std(returns):.2f}")


def eval_baseline(env_id: str, model_path: str, episodes: int, seed: int, device: str):
    env = gym.make(env_id, render_mode=None)
    env.reset(seed=seed)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    algo = BaselineActorCritic(obs_dim, act_dim, BaselineACConfig(device=device))
    algo.load(model_path)
    algo.actor.eval()
    algo.critic.eval()

    returns = []
    for ep in range(episodes):
        obs, _ = env.reset()
        obs = np.asarray(obs, dtype=np.float32)
        done = False
        ep_ret = 0.0
        while not done:
            with torch.no_grad():
                obs_t = torch.tensor(obs, dtype=torch.float32, device=torch.device(device)).unsqueeze(0)
                logits = algo.actor(obs_t)
                a = torch.distributions.Categorical(logits=logits).sample().item()
            obs, r, terminated, truncated, info = env.step(int(a))
            obs = np.asarray(obs, dtype=np.float32)
            done = terminated or truncated
            ep_ret += float(r)
        returns.append(ep_ret)

    env.close()
    print(f"[BASE EVAL] episodes={episodes} mean_return={np.mean(returns):.2f} std={np.std(returns):.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dp", "baseline"], default="dp")
    p.add_argument("--env", type=str, default="CartPole-v1")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    if args.algo == "dp":
        eval_dp(args.env, args.model, args.episodes, args.seed, args.device)
    else:
        eval_baseline(args.env, args.model, args.episodes, args.seed, args.device)


if __name__ == "__main__":
    main()

