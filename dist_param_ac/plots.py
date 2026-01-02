# plots.py
from __future__ import annotations
import argparse
import os
import csv
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt


def load_csv(path: str) -> Dict[str, List[float]]:
    data: Dict[str, List[float]] = {}
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                if k not in data:
                    data[k] = []
                try:
                    data[k].append(float(v))
                except (ValueError, TypeError):
                    pass
    return data


def moving_avg(x: np.ndarray, w: int) -> np.ndarray:
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()

    dp_path = os.path.join(args.results_dir, "dp_train_log.csv")
    base_path = os.path.join(args.results_dir, "baseline_train_log.csv")

    plt.figure()
    if os.path.exists(dp_path):
        dp = load_csv(dp_path)
        y = np.array(dp.get("ep_return", []), dtype=float)
        x = np.array(dp.get("episode", []), dtype=float)
        y_s = moving_avg(y, args.window)
        x_s = x[: len(y_s)]
        plt.plot(x_s, y_s, label="DP Actor-Critic (param-action)")

    if os.path.exists(base_path):
        base = load_csv(base_path)
        y = np.array(base.get("ep_return", []), dtype=float)
        x = np.array(base.get("episode", []), dtype=float)
        y_s = moving_avg(y, args.window)
        x_s = x[: len(y_s)]
        plt.plot(x_s, y_s, label="Baseline Actor-Critic")

    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("Training Performance")
    plt.legend()
    plt.grid(True)

    if args.save:
        out_path = os.path.join(args.results_dir, "learning_curve.png")
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"Saved {out_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()

