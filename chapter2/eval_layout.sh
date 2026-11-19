#!/usr/bin/env bash
# Ch 2 layout diagnostics: base Qwen3-4B, modulo prompt, ch 3 base protocol, on the mirrored and free-layout sets.
#   chapter2/eval_layout.sh [mirror free]      (vLLM must already be serving Qwen/Qwen3-4B)
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
for SET in ${@:-mirror free}; do
  echo "== $SET $(date +%H:%M) =="
  .venv/bin/python -u scripts/eval_openai.py --model Qwen/Qwen3-4B --levels chapter2/levels_$SET --sets d3,d5 \
    --limit 50 --samples 4 --max-tokens 32768 --timeout 3600 --out chapter2/results/$SET
done
echo "== done $(date +%H:%M) =="
