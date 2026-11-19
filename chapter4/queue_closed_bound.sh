#!/usr/bin/env bash
# Runs after the current eval chain (pass its PID): closed-loop local + pos, then base on the bound pattern levels.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
[ -n "${1:-}" ] && tail --pid="$1" -f /dev/null
for INFO in local pos; do
  echo "== closed $INFO $(date '+%F %H:%M') =="
  .venv/bin/python -u chapter4/closed_loop.py --model Qwen/Qwen3-4B --info $INFO --sets d3,d5 --limit 50 --samples 4 \
    --out chapter4/results/closed_$INFO
done
echo "== bound (coords prompt) $(date '+%H:%M') =="
.venv/bin/python -u scripts/eval_openai.py --model Qwen/Qwen3-4B --prompt coords --levels chapter2/levels_bound \
  --sets d3,d5 --limit 50 --samples 4 --max-tokens 32768 --timeout 3600 --out chapter2/results/bound_coords
echo "== done $(date '+%H:%M') =="
