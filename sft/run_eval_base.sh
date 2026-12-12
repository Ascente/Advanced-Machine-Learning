#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

models=/user-data/chaojh26/pretrain/runs
runs=/user-data/chaojh26/sft/runs
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
mkdir -p "$runs"
exec > >(tee -a "$runs/eval_base_chat.log") 2>&1

run_model() {
    CUDA_VISIBLE_DEVICES="$1" python -m sft.evaluate_base \
        --checkpoint "$models/$2/last.pt" \
        --output-dir "$runs/$3" --chat --batch-size 32 --max-new-tokens 320
}

run_model 0 20261113-tinystories-1 gsm8k-base-chat-tinystories &
tiny=$!
run_model 1 tinystories-fineweb-1 gsm8k-base-chat-fineweb &
fineweb=$!
status=0
wait "$tiny" || status=1
wait "$fineweb" || status=1
if (( status != 0 )); then
    exit "$status"
fi
python -m sft.compare_base "$runs" --chat
