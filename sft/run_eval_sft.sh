#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
run=${1:-${OUTPUT_DIR:-}}
if [[ -z "$run" || $# -gt 1 ]]; then
    echo "Usage: bash sft/run_eval_sft.sh RUN_DIR" >&2
    exit 2
fi
if [[ ! -f "$run/best.pt" || ! -f "$run/config.json" ]]; then
    echo "Expected best.pt and config.json in $run" >&2
    exit 1
fi
exec >> "$run/eval.log" 2>&1
python -m torch.distributed.run --standalone --nproc_per_node=2 -m sft.evaluate_sft "$run"
python -m torch.distributed.run --standalone --nproc_per_node=2 -m sft.evaluate_ppl "$run"
python -m sft.plot "$run"
