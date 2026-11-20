"""Endings and waits in a run's saved training rollouts, by step range (no GPU). Used for g7's kill rule.

  .vllm-venv/bin/python chapter3/rollout_mix.py chapter3/runs/<run> [1-15 16-25 26-50]
"""
import glob, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from boundgym import Level, parse_moves, simulate
from boundgym.trl_hooks import make_records

run, ranges = sys.argv[1], sys.argv[2:] or ["1-15", "16-25", "26-50"]
args = json.load(open(os.path.join(run, "args.json")))
recs = make_records([int(d) for d in args["difficulties"].split(",")], args["n_per"], prompt=args.get("prompt", "modulo"))
bp = {r["prompt"][-1]["content"]: Level.from_json(r["level"]) for r in recs}
txt = lambda v: v if isinstance(v, str) else v[-1]["content"]
data = [x for f in sorted(glob.glob(os.path.join(run, "completions", "*.parquet"))) for _, x in pd.read_parquet(f).iterrows()]
print(f"{'steps':>7} {'n':>5} {'parsed':>7} {'illegal/parsed':>15} {'hazard/parsed':>14} {'W/plan':>7}")
for rg in ranges:
    lo, hi = map(int, rg.split("-"))
    n = parsed = ill = hz = w = 0
    for x in data:
        if not lo <= int(x["step"]) <= hi:
            continue
        n += 1
        mv = parse_moves(txt(x["completion"]))
        if mv is None:
            continue
        r = simulate(bp[txt(x["prompt"])], mv)
        parsed += 1; w += mv.count("W"); ill += r.reason == "illegal_move"; hz += r.reason == "hazard"
    if parsed:
        print(f"{rg:>7} {n:5d} {parsed:7d} {ill/parsed:15.3f} {hz/parsed:14.3f} {w/parsed:7.2f}")
