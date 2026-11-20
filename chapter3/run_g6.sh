#!/usr/bin/env bash
# g6 = g5 with d3-d5 training levels, 50 steps, checkpoints every 5; then its evals, all in one script.
#   chapter3/run_g6.sh > chapter3/g6.log 2>&1 &
# Pause: kill this script's PID and the train_grpo.py child (by PID, not pkill -f: see lessons.md).
# Resume: chapter3/run_g6.sh --resume latest > chapter3/g6.log 2>&1 &   (extra args go to train_grpo.py;
#   a finished training run is skipped, so this also re-runs only the evals)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
RUN=g6-4b-d345-16k-nomask-coords
CK=chapter3/runs/$RUN/checkpoint-50
if [ ! -d "$CK" ]; then
  pkill -f "bin/vllm serv[e]" || true
  for i in $(seq 120); do curl -sf localhost:8000/v1/models >/dev/null || break; sleep 1; done
  sleep 10
  echo "start $(date '+%F %H:%M')"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  ( while sleep 60; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > chapter3/g6_gpu.txt &
  SAMPLER=$!
  .vllm-venv/bin/python chapter3/train_grpo.py --run $RUN --prompt coords \
    --difficulties 3,4,5 --n-per 2000 --max-steps 50 --max-completion 16384 --num-generations 8 \
    --prompts-per-step 4 --lr 1e-5 --lora-r 32 --vllm-mem 0.55 --no-mask-truncated --profile --save-steps 5 "$@"
  echo "train exit $? $(date '+%F %H:%M')"
  kill $SAMPLER
fi
[ -d "$CK" ] || { echo "no $CK (training didn't finish)"; exit 1; }

TAG=${RUN}_checkpoint-50
if [ -s chapter3/results/$TAG/${TAG}_d5.jsonl ]; then echo "skip g6 eval (exists)"
else echo "== g6 eval $(date '+%F %H:%M') =="; PROMPT=coords chapter3/eval_ckpt.sh "$CK"; fi
EV=".venv/bin/python -u scripts/eval_openai.py --max-tokens 32768 --timeout 3600 --samples 4"
if ! curl -sf localhost:8000/v1/models | grep -q "\"id\":\"$TAG\""; then
  nohup .vllm-venv/bin/vllm serve Qwen/Qwen3-4B --max-model-len 40960 --gpu-memory-utilization 0.85 --enable-lora \
    --max-lora-rank 64 --lora-modules "$TAG=$(pwd)/$CK" > chapter3/vllm_eval.log 2>&1 &
  for i in $(seq 1800); do curl -sf localhost:8000/v1/models 2>/dev/null | grep -q "\"id\":\"$TAG\"" && break; sleep 1; done
fi
run() { [ -d "${@: -1}" ] && [ -n "$(ls "${@: -1}" 2>/dev/null)" ] && { echo "skip ${@: -1} (exists)"; return; }; $EV "$@"; }
echo "== abab probe: base coords / base coords_timeline / g6 coords $(date '+%H:%M') =="
run --limit 60 --model Qwen/Qwen3-4B --prompt coords --levels chapter5/levels_abab --sets d2 --out chapter5/results/abab_coords
run --limit 60 --model Qwen/Qwen3-4B --prompt coords_timeline --levels chapter5/levels_abab --sets d2 --out chapter5/results/abab_coords_timeline
run --limit 60 --model $TAG --prompt coords --levels chapter5/levels_abab --sets d2 --out chapter5/results/abab_g6
echo "== coords_timeline d3/d5 $(date '+%H:%M') =="
run --limit 50 --model Qwen/Qwen3-4B --prompt coords_timeline --sets d3,d5 --out chapter4/results/coords_timeline
echo "== done $(date '+%H:%M') =="
pkill -f "bin/vllm serv[e]" || true
