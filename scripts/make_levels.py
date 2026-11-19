"""Freeze eval level sets: levels/d{d}.jsonl, N levels per difficulty.
Eval seeds start at 1_000_000 so they never overlap with training seeds (0..).

  --layout free          start and goal anywhere (default lr: start in column 0, goal in the last column)
  --bound                bound-style pattern levels (boundgym/patterns.py; its own difficulty scale 1..6)
  --mirror SRC_DIR       instead of generating, write the left-right mirror of SRC_DIR/d{d}.jsonl (first N levels)
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from boundgym import Level, generate
from boundgym.generate import mirror

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "levels"))
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--difficulties", default="1,2,3,4,5,6,7,8")
ap.add_argument("--seed-base", type=int, default=1_000_000)
ap.add_argument("--layout", default="lr", choices=["lr", "free"])
ap.add_argument("--bound", action="store_true")
ap.add_argument("--allow-naive", action="store_true", help="with --bound: keep levels where running straight works")
ap.add_argument("--kinds", default=None, help="with --bound: comma list of patterns (abab,sweep_r,sweep_l,diag)")
ap.add_argument("--mirror", default=None, help="source dir to mirror instead of generating")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
for d in map(int, a.difficulties.split(",")):
    path = os.path.join(a.out, f"d{d}.jsonl")
    if a.mirror:
        with open(os.path.join(a.mirror, f"d{d}.jsonl")) as f:
            levels = [mirror(Level.from_json(l)) for l in f][: a.n]
    elif a.bound:
        from boundgym.patterns import generate_bound
        kw = {"kinds": tuple(a.kinds.split(","))} if a.kinds else {}
        kw["naive_must_die"] = not a.allow_naive
        levels = [generate_bound(d, a.seed_base + i, **kw) for i in range(a.n)]
    else:
        levels = [generate(d, a.seed_base + i, layout=a.layout) for i in range(a.n)]
    with open(path, "w") as f:
        for lvl in levels:
            f.write(lvl.to_json() + "\n")
    print("wrote", path)
