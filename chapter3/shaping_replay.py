"""Replay candidate shaped rewards on a finished run's saved training rollouts (no GPU).

Question (from g6): does a reward variant (1) give signal to groups the binary reward leaves flat, (2) rank wall /
off-grid endings below hazard deaths, (3) not penalise waiting? Rollouts are matched to levels by prompt text.

  .vllm-venv/bin/python chapter3/shaping_replay.py chapter3/runs/g6-4b-d345-16k-nomask-coords
"""
import glob, json, os, statistics as st, sys
from collections import defaultdict
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from boundgym import Level, parse_moves, simulate
from boundgym.trl_hooks import make_records

run = sys.argv[1]
args = json.load(open(os.path.join(run, "args.json")))
recs = make_records([int(d) for d in args["difficulties"].split(",")], args["n_per"], prompt=args.get("prompt", "modulo"))
by_prompt = {r["prompt"][-1]["content"]: Level.from_json(r["level"]) for r in recs}


def candidates(level, text):
    mv = parse_moves(text)
    if mv is None:
        return "unparsed", 0, {"binary": 0.0, "a_progress_all": 0.0, "b_progress_hazard": 0.0, "c_ticks_hazard": 0.0}
    r = simulate(level, mv)
    if r.success:
        return "goal", mv.count("W"), {k: 1.0 for k in ("binary", "a_progress_all", "b_progress_hazard", "c_ticks_hazard")}
    opt = level.optimal_moves or 1
    hz = r.reason == "hazard"
    return r.reason, mv.count("W"), {"binary": 0.0, "a_progress_all": 0.2 * r.progress,
                                     "b_progress_hazard": 0.2 * r.progress if hz else 0.0,
                                     "c_ticks_hazard": 0.2 * min(1.0, r.moves_used / opt) if hz else 0.0}


rows = []
for f in sorted(glob.glob(os.path.join(run, "completions", "*.parquet"))):
    d = pd.read_parquet(f)
    for _, x in d.iterrows():
        p = x["prompt"]
        p = p[-1]["content"] if not isinstance(p, str) else p
        lvl = by_prompt.get(p)
        if lvl is None:
            continue
        reason, waits, rw = candidates(lvl, x["completion"] if isinstance(x["completion"], str) else x["completion"][-1]["content"])
        rows.append({"step": int(x["step"]), "key": (int(x["step"]), lvl.difficulty, lvl.seed), "reason": reason,
                     "waits": waits, **rw})
print(f"{len(rows)} rollouts matched")
groups = defaultdict(list)
for r in rows:
    groups[r["key"]].append(r)
names = ["binary", "a_progress_all", "b_progress_hazard", "c_ticks_hazard"]
print(f"{'reward':>18} {'groups w/ signal':>17} {'mean by ending (hazard / illegal / unreached / unparsed)':>58} ")
for n in names:
    sig = sum(len({round(r[n], 6) for r in g}) > 1 for g in groups.values()) / len(groups)
    fails = [r for r in rows if r["reason"] != "goal"]
    m = lambda k: st.mean([r[n] for r in fails if r["reason"] == k] or [0])
    def corr(sub):
        xs, ys = [r["waits"] for r in sub], [r[n] for r in sub]
        return st.correlation(xs, ys) if len(set(ys)) > 1 and len(set(xs)) > 1 else float("nan")
    parsed = [r for r in fails if r["reason"] != "unparsed"]
    hzs = [r for r in fails if r["reason"] == "hazard"]
    print(f"{n:>18} {sig:17.0%} {m('hazard'):14.3f} / {m('illegal_move'):.3f} / {m('did_not_reach_goal'):.3f} / {m('unparsed'):.3f}"
          f"   corr(r, W): parsed fails {corr(parsed):5.2f}, hazard deaths {corr(hzs):5.2f}")
c = defaultdict(int)
for r in rows:
    c[r["reason"]] += 1
print("endings:", dict(c))
