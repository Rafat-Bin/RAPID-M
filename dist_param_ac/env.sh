#!/usr/bin/env bash

# ============================
# Environment setup for dist_param_ac
# ============================

set -e

ENV_NAME="dist_param_ac_env"
PYTHON_BIN=python3

echo ">>> Setting up virtual environment: $ENV_NAME"

# Create venv if it does not exist
if [ ! -d "$ENV_NAME" ]; then
  $PYTHON_BIN -m venv $ENV_NAME
  echo ">>> Virtual environment created"
else
  echo ">>> Virtual environment already exists"
fi

# Activate venv
source $ENV_NAME/bin/activate

echo ">>> Upgrading pip"
pip install --upgrade pip setuptools wheel

echo ">>> Installing required packages"
pip install \
  gymnasium==0.29.1 \
  torch \
  numpy \
  matplotlib

echo ">>> Environment setup complete"
echo ""
echo "To activate later, run:"
echo "  source $ENV_NAME/bin/activate"

