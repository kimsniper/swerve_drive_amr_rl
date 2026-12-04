#!/usr/bin/env bash
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "${PROJECT_ROOT}/.venv/bin/activate"

python -m pip install --upgrade pip

python -m pip install \
    numpy \
    scipy \
    matplotlib \
    opencv-python \
    gymnasium \
    stable-baselines3 \
    mujoco \
    tensorboard \
    pyyaml

echo ""
echo "=========================================="
echo "Dependency installation complete"
echo "=========================================="
echo ""

python - <<EOF
import gymnasium
import mujoco
import stable_baselines3
import torch

print("Gymnasium        :", gymnasium.__version__)
print("MuJoCo           :", mujoco.__version__)
print("Stable-Baselines :", stable_baselines3.__version__)
print("CUDA Available   :", torch.cuda.is_available())
EOF