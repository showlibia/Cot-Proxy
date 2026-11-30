#!/usr/bin/env bash
# Stage 1 LoRA SFT. Run from the checkout on a node with 1–8 GPUs (80 GB each).
# NPROC_PER_NODE=1 CONFIG_PATH=configs/sft_action_only.yaml bash scripts/04_train_sft_verl.sh
# Prepare the formatted JSONLs with the same CONFIG_PATH before training.
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD/src"

exec torchrun --nproc_per_node="${NPROC_PER_NODE:-8}" \
    -m cot_proxy.sft.verl_sft_trainer "${CONFIG_PATH:-configs/sft_cot_proxy.yaml}" "$@"
