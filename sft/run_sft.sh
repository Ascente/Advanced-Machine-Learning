#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export WANDB_BASE_URL=https://forge.coreweave.com/api/wandb
export WANDB_APP_URL=https://forge.coreweave.com/wandb
export WANDB_MODE=online
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OUTPUT_DIR=${OUTPUT_DIR:-/user-data/chaojh26/sft/runs/gsm8k-sft-fineweb-10epochs}

mkdir -p "$OUTPUT_DIR"
exec >> "$OUTPUT_DIR/train.log" 2>&1
python -m torch.distributed.run --standalone --nproc_per_node=2 -m sft.train \
    --checkpoint /user-data/chaojh26/pretrain/runs/tinystories-fineweb-1/last.pt \
    --data-dir /user-data/chaojh26/data/gsm8k \
    --output-dir "$OUTPUT_DIR" \
    --epochs 10 \
    --batch-size 32 \
    --gradient-accumulation 1 \
    --learning-rate 5e-5 \
    --min-lr 5e-6 \
    --warmup-ratio 0.05 \
    --weight-decay 0.1 \
    --betas 0.9 0.95 \
    --grad-clip 1.0 \
    --eval-every 50 \
    --log-every 10 \
    --max-length 512 \
    --precision bf16 \
    --generation-batch-size 32 \
    --max-new-tokens 320 \
    --seed 42 \
    --wandb-mode "$WANDB_MODE" \
    --wandb-project gsm8k-sft \
    --run-name "${OUTPUT_DIR##*/}" \
    "$@"

bash sft/run_eval_sft.sh "$OUTPUT_DIR"
