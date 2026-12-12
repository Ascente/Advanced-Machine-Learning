#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export WANDB_MODE=offline HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OUTPUT_DIR=${OUTPUT_DIR:-/user-data/chaojh26/sft/runs/gsm8k-sft-fineweb-1}
mkdir -p "$OUTPUT_DIR"
exec >> "$OUTPUT_DIR/train.log" 2>&1
python -m torch.distributed.run --standalone --nproc_per_node=2 -m sft.train --output-dir "$OUTPUT_DIR" "$@"
bash sft/run_eval_sft.sh
