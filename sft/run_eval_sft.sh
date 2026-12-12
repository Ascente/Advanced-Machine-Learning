#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
run=${OUTPUT_DIR:-/user-data/chaojh26/sft/runs/gsm8k-sft-fineweb-1}
exec >> "$run/eval.log" 2>&1
python -m torch.distributed.run --standalone --nproc_per_node=2 -m sft.evaluate_sft "$run"
python -m torch.distributed.run --standalone --nproc_per_node=2 -m sft.evaluate_ppl "$run"
python -m sft.plot "$run"
