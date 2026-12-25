#!/usr/bin/env bash
# g8 = g6 with --is-mode token_truncate (+ the speed PRs); collapse checks at steps 20 and 30, then its eval.
#   nohup chapter3/run_g8.sh > chapter3/g8.log 2>&1 &
# Pause: kill -TERM "$(cat chapter3/g8.pid)"   (the trainer; saves at the end of the step, then this script exits)
# Resume: same command + --resume latest   (a finished training run is skipped, so this also re-runs only the eval)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
RUN=g8-4b-d345-16k-nomask-coords-tis
D=chapter3/runs/$RUN; CK=$D/checkpoint-50; REF=chapter3/runs/g6-4b-d345-16k-nomask-coords
[ -e $D/STOPPED ] && { echo "stopped by the collapse rule: $(cat $D/STOPPED)"; exit 1; }
if [ ! -d "$CK" ]; then
  echo "start $(date '+%F %H:%M')"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
  .vllm-venv/bin/python -u chapter3/train_grpo.py --run $RUN --prompt coords \
    --difficulties 3,4,5 --n-per 2000 --max-steps 50 --max-completion 16384 --num-generations 8 \
    --prompts-per-step 4 --lr 1e-5 --lora-r 32 --vllm-mem 0.55 --no-mask-truncated --profile --save-steps 5 \
    --is-mode token_truncate "$@" &
  P=$!; echo $P > chapter3/g8.pid
  for AT in 20 30; do
    while kill -0 $P 2>/dev/null; do
      OUT=$(.venv/bin/python chapter3/collapse_check.py $D $REF $AT); RC=$?
      [ $RC = 4 ] && { sleep 30; continue; }
      echo "collapse check $(date '+%H:%M'): $OUT (rc $RC)"
      if [ $RC = 3 ]; then echo "$OUT" > $D/STOPPED; kill -TERM $P; fi
      break
    done
    [ -e $D/STOPPED ] && break
  done
  wait $P; echo "train exit $? $(date '+%F %H:%M')"; rm -f chapter3/g8.pid
fi
[ -e $D/STOPPED ] && { echo "stopped by the collapse rule"; exit 1; }
[ -d "$CK" ] || { echo "no $CK (paused or failed)"; exit 1; }
echo "== g8 eval $(date '+%F %H:%M') =="
PROMPT=coords chapter3/eval_ckpt.sh "$CK" && .venv/bin/python chapter3/compare.py chapter4/results/coords "chapter3/results/${RUN}_checkpoint-50"
echo "== done $(date '+%F %H:%M') =="
pkill -f "bin/vllm serv[e]" || true
