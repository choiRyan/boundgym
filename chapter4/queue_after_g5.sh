#!/usr/bin/env bash
# After g5 finishes (pass the queue_g5.sh PID): eval g5 checkpoint-100 (coords prompt), then, on the same server,
# coords + coords_timeline on the abab probe set and coords_timeline on d3/d5.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
[ -n "${1:-}" ] && tail --pid="$1" -f /dev/null
CK=chapter3/runs/g5-4b-d234-16k-nomask-coords/checkpoint-100
[ -d "$CK" ] || { echo "no $CK (g5 didn't finish?)"; exit 1; }
echo "== g5 eval $(date '+%F %H:%M') =="
PROMPT=coords chapter3/eval_ckpt.sh "$CK"
TAG=g5-4b-d234-16k-nomask-coords_checkpoint-100
EV=".venv/bin/python -u scripts/eval_openai.py --limit 60 --samples 4 --max-tokens 32768 --timeout 3600"
echo "== abab probe: base coords / base coords_timeline / g5 coords $(date '+%H:%M') =="
$EV --model Qwen/Qwen3-4B --prompt coords --levels chapter5/levels_abab --sets d2 --out chapter5/results/abab_coords
$EV --model Qwen/Qwen3-4B --prompt coords_timeline --levels chapter5/levels_abab --sets d2 --out chapter5/results/abab_coords_timeline
$EV --model $TAG --prompt coords --levels chapter5/levels_abab --sets d2 --out chapter5/results/abab_g5
echo "== coords_timeline d3/d5 $(date '+%H:%M') =="
.venv/bin/python -u scripts/eval_openai.py --model Qwen/Qwen3-4B --prompt coords_timeline --sets d3,d5 --limit 50 \
  --samples 4 --max-tokens 32768 --timeout 3600 --out chapter4/results/coords_timeline
echo "== done $(date '+%H:%M') =="
