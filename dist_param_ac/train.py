# train.py
from __future__ import annotations
import os
import csv
import time
import argparse
from typing import Dict, Any

import numpy as np
import gymnasium as gym
import torch

from env.param_action_wrapper import ParamActionWrapper
from algorithms.dp_actor_critic import DPActorCritic, DPACConfig
from algorithms.baseline_actor_critic import BaselineActorCritic, BaselineACConfig


def make_env(env_id: str, seed: int) -> gym.Env:
    env = gym.make(env_id)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv_header(path: str, fieldnames):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()


def append_csv_row(path: str, row: Dict[str, Any], fieldnames):
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writerow(row)


def train_dp(env_id: str, total_steps: int, seed: int, out_dir: str, device: str):
    env = make_env(env_id, seed)
    wrapped = ParamActionWrapper(env, use_logits=True, seed=seed)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    cfg = DPACConfig(device=device)
    algo = DPActorCritic(obs_dim, act_dim, cfg)

    ensure_dir(out_dir)
    log_path = os.path.join(out_dir, "dp_train_log.csv")
    fieldnames = ["step", "episode", "ep_return", "ep_len", "critic_loss", "actor_loss", "entropy", "q", "target_q"]
    write_csv_header(log_path, fieldnames)

    obs, _ = wrapped.reset()
    ep_return, ep_len, episode = 0.0, 0, 0

    t0 = time.time()
    for step in range(1, total_steps + 1):
        u = algo.act(obs)
        next_obs, r, terminated, truncated, info = wrapped.step(u)
        done = terminated or truncated

        metrics = algo.update(obs, u, r, next_obs, done)

        ep_return += r
        ep_len += 1

        if done:
            episode += 1
            row = {
                "step": step,
                "episode": episode,
                "ep_return": ep_return,
                "ep_len": ep_len,
                **{k: metrics[k] for k in ["critic_loss", "actor_loss", "entropy", "q", "target_q"]},
            }
            append_csv_row(log_path, row, fieldnames)

            obs, _ = wrapped.reset()
            ep_return, ep_len = 0.0, 0
        else:
            obs = next_obs

        if step % 10000 == 0:
            ckpt_path = os.path.join(out_dir, "dp_model.pt")
            algo.save(ckpt_path)
            elapsed = time.time() - t0
            print(f"[DP] step={step} episodes={episode} elapsed={elapsed:.1f}s saved={ckpt_path}")

    algo.save(os.path.join(out_dir, "dp_model.pt"))
    wrapped.close()


def train_baseline(env_id: str, total_steps: int, seed: int, out_dir: str, device: str):
    env = make_env(env_id, seed)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    cfg = BaselineACConfig(device=device)
    algo = BaselineActorCritic(obs_dim, act_dim, cfg)

    ensure_dir(out_dir)
    log_path = os.path.join(out_dir, "baseline_train_log.csv")
    fieldnames = ["step", "episode", "ep_return", "ep_len", "critic_loss", "actor_loss", "entropy", "v", "target_v", "adv"]
    write_csv_header(log_path, fieldnames)

    obs, _ = env.reset()
    obs = np.asarray(obs, dtype=np.float32)
    ep_return, ep_len, episode = 0.0, 0, 0

    t0 = time.time()
    for step in range(1, total_steps + 1):
        a = algo.act(obs)
        next_obs, r, terminated, truncated, info = env.step(a)
        done = terminated or truncated
        next_obs = np.asarray(next_obs, dtype=np.float32)

        metrics = algo.update(obs, a, r, next_obs, done)

        ep_return += float(r)
        ep_len += 1

        if done:
            episode += 1
            row = {
                "step": step,
                "episode": episode,
                "ep_return": ep_return,
                "ep_len": ep_len,
                **{k: metrics[k] for k in ["critic_loss", "actor_loss", "entropy", "v", "target_v", "adv"]},
            }
            append_csv_row(log_path, row, fieldnames)

            obs, _ = env.reset()
            obs = np.asarray(obs, dtype=np.float32)
            ep_return, ep_len = 0.0, 0
        else:
            obs = next_obs

        if step % 10000 == 0:
            ckpt_path = os.path.join(out_dir, "baseline_model.pt")
            algo.save(ckpt_path)
            elapsed = time.time() - t0
            print(f"[BASE] step={step} episodes={episode} elapsed={elapsed:.1f}s saved={ckpt_path}")

    algo.save(os.path.join(out_dir, "baseline_model.pt"))
    env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dp", "baseline"], default="dp")
    p.add_argument("--env", type=str, default="CartPole-v1")
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="results")
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.algo == "dp":
        train_dp(args.env, args.steps, args.seed, args.out, args.device)
    else:
        train_baseline(args.env, args.steps, args.seed, args.out, args.device)


if __name__ == "__main__":
    main()

