#!/usr/bin/env bash

# ============================
# dist_param_ac experiment runner
# ============================

set -e

# -------- Defaults --------
MODE="train"          # train | eval | plot
ALGO="dp"             # dp | baseline
ENV="CartPole-v1"
STEPS=200000
EPISODES=20
SEED=0
DEVICE="cpu"
OUT="results"
WINDOW=20
MODEL=""

# -------- Help --------
usage() {
  echo "Usage: ./run.sh [options]"
  echo ""
  echo "Options:"
  echo "  --mode        train | eval | plot          (default: train)"
  echo "  --algo        dp | baseline                (default: dp)"
  echo "  --env         Gym environment              (default: CartPole-v1)"
  echo "  --steps       Training steps               (default: 200000)"
  echo "  --episodes    Evaluation episodes          (default: 20)"
  echo "  --seed        Random seed                  (default: 0)"
  echo "  --device      cpu | cuda                   (default: cpu)"
  echo "  --out         Output directory             (default: results)"
  echo "  --window      Plot smoothing window        (default: 20)"
  echo "  --model       Model path (eval only)"
  echo "  -h, --help    Show this help"
  echo ""
  echo "Examples:"
  echo "  ./run.sh --mode train --algo dp"
  echo "  ./run.sh --mode eval --algo baseline --model results/baseline_model.pt"
  echo "  ./run.sh --mode plot --window 10"
  exit 0
}

# -------- Parse args --------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --algo) ALGO="$2"; shift 2 ;;
    --env) ENV="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --episodes) EPISODES="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --window) WINDOW="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "Unknown option: $1"; usage ;;
  esac
done

mkdir -p "$OUT"

# -------- Run --------
if [[ "$MODE" == "train" ]]; then
  echo "==> Training [$ALGO] on [$ENV]"
  python train.py \
    --algo "$ALGO" \
    --env "$ENV" \
    --steps "$STEPS" \
    --seed "$SEED" \
    --device "$DEVICE" \
    --out "$OUT"

elif [[ "$MODE" == "eval" ]]; then
  if [[ -z "$MODEL" ]]; then
    if [[ "$ALGO" == "dp" ]]; then
      MODEL="$OUT/dp_model.pt"
    else
      MODEL="$OUT/baseline_model.pt"
    fi
  fi

  echo "==> Evaluating [$ALGO] using [$MODEL]"
  python evaluate.py \
    --algo "$ALGO" \
    --env "$ENV" \
    --model "$MODEL" \
    --episodes "$EPISODES" \
    --seed "$SEED" \
    --device "$DEVICE"

elif [[ "$MODE" == "plot" ]]; then
  echo "==> Plotting results from [$OUT]"
  python plots.py \
    --results_dir "$OUT" \
    --window "$WINDOW"

else
  echo "Invalid --mode: $MODE"
  usage
fi

