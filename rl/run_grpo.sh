#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export WANDB_BASE_URL=https://forge.coreweave.com/api/wandb
export WANDB_APP_URL=https://forge.coreweave.com/wandb
export WANDB_MODE=${WANDB_MODE:-online}
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
root=/user-data/chaojh26
run=${OUTPUT_DIR:-$root/rl/runs/gsm8k-grpo-3}
mkdir -p "$run"
exec >> "$run/train.log" 2>&1
/usr/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 -m rl.train \
    --model "$root/rl/models/gsm8k-sft-fineweb-1-hf" \
    --data-dir "$root/rl/data" --pretrain-data "$root/data" --output-dir "$run" \
    --epochs 5 --prompt-batch-size 19 --group-size 16 --ppo-epochs 2 --micro-batch-size 4 \
    --temperature 1.0 --top-p 1.0 --max-new-tokens 320 --generation-batch-size 32 \
    --learning-rate 5e-6 --min-lr 5e-7 --warmup-ratio 0.05 --weight-decay 0.01 --grad-clip 1.0 \
    --clip-ratio 0.2 --kl-coef 0.04 --eval-every 25 --save-every 25 --seed 42 \
    --wandb-project gsm8k-grpo --wandb-mode "$WANDB_MODE" "$@"
if [[ " $* " != *" --preflight "* && " $* " != *" --max-steps"* ]]; then
    bash rl/run_eval_grpo.sh "$run"
fi
