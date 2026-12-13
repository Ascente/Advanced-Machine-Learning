#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
run=${1:-${OUTPUT_DIR:-/user-data/chaojh26/rl/runs/gsm8k-grpo-1}}
[[ -f "$run/best.pt" ]] || { echo "Missing $run/best.pt" >&2; exit 1; }
exec >> "$run/eval.log" 2>&1
/usr/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 -m rl.evaluate "$run"
/usr/bin/python -m rl.plot "$run"
