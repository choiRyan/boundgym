#!/usr/bin/env bash
# Start g5 (g4 config + coords prompt) after the PID given finishes. Stops the vLLM eval server first.
#   chapter3/queue_g5.sh <pid>      pause: kill the train_grpo process; resume: same command + --resume latest
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
[ -n "${1:-}" ] && tail --pid="$1" -f /dev/null
pkill -f "bin/vllm serv[e]" || true
for i in $(seq 120); do curl -sf localhost:8000/v1/models >/dev/null || break; sleep 1; done
sleep 10
echo "start $(date '+%F %H:%M')"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
( while sleep 60; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > chapter3/g5_gpu.txt &
SAMPLER=$!
.vllm-venv/bin/python chapter3/train_grpo.py --run g5-4b-d234-16k-nomask-coords --prompt coords \
  --difficulties 2,3,4 --n-per 2000 --max-steps 100 --max-completion 16384 --num-generations 8 \
  --prompts-per-step 4 --lr 1e-5 --lora-r 32 --vllm-mem 0.55 --no-mask-truncated --profile --save-steps 25 \
  "${@:2}"
echo "exit $? $(date '+%F %H:%M')"
kill $SAMPLER
