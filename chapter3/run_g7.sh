#!/usr/bin/env bash
# g7 = g6 + --shaping hazard_progress (partial credit for hazard deaths only); then its eval. One script.
#   chapter3/run_g7.sh > chapter3/g7.log 2>&1 &
# Pause: kill this script's PID and the train_grpo.py child (by PID, not pkill -f: see lessons.md).
# Resume: chapter3/run_g7.sh --resume latest > chapter3/g7.log 2>&1 &   (extra args go to train_grpo.py;
#   a finished training run is skipped, so this also re-runs only the evals)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
RUN=g7-4b-d345-16k-nomask-coords-hzshape
CK=chapter3/runs/$RUN/checkpoint-50
if [ ! -d "$CK" ]; then
  pkill -f "bin/vllm serv[e]" || true
  for i in $(seq 120); do curl -sf localhost:8000/v1/models >/dev/null || break; sleep 1; done
  sleep 10
  echo "start $(date '+%F %H:%M')"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  ( while sleep 60; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > chapter3/g7_gpu.txt &
  SAMPLER=$!
  .vllm-venv/bin/python chapter3/train_grpo.py --run $RUN --prompt coords \
    --difficulties 3,4,5 --n-per 2000 --max-steps 50 --max-completion 16384 --num-generations 8 \
    --prompts-per-step 4 --lr 1e-5 --lora-r 32 --vllm-mem 0.55 --no-mask-truncated --profile --save-steps 5 --shaping hazard_progress "$@"
  echo "train exit $? $(date '+%F %H:%M')"
  kill $SAMPLER
fi
[ -d "$CK" ] || { echo "no $CK (training didn't finish)"; exit 1; }

TAG=${RUN}_checkpoint-50
if [ -s chapter3/results/$TAG/${TAG}_d5.jsonl ]; then echo "skip g7 eval (exists)"
else echo "== g7 eval $(date '+%F %H:%M') =="; PROMPT=coords chapter3/eval_ckpt.sh "$CK"; fi
echo "== done $(date '+%H:%M') =="
pkill -f "bin/vllm serv[e]" || true
