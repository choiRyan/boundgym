"""Did the closed-loop model use the feedback? Per episode, walk the plan and the played moves together.
  .venv/bin/python chapter4/closed_check.py chapter4/results/closed_local [--levels levels]
Counts: turns where the planned next move was deadly (hazard active on arrival / wall / off-map) and what the
model played there (followed the plan / deviated safely / deviated and died); deviations when the planned move
was safe; closed vs plan outcome per attempt (paired, same sample)."""
import collections, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from boundgym import Level
from boundgym.level import MOVES

args = sys.argv[1:]
levels_dir = "levels"
if "--levels" in args:
    i = args.index("--levels"); levels_dir = args[i + 1]; del args[i:i + 2]
for d in args:
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        rows = [json.loads(l) for l in open(f)]
        L = [Level.from_json(x) for x in open(os.path.join(levels_dir, f"d{rows[0]['difficulty']}.jsonl"))]
        c = collections.Counter()
        for r in rows:
            l, plan, played = L[r["idx"]], r["plan"], r["moves"]
            c[("plan", r["plan_success"], "closed", r["success"])] += 1
            if not plan:
                continue
            pos, t = l.start, 0
            for k, mv in enumerate(played):
                planned = plan[k] if k < len(plan) else None
                if planned:
                    n = (pos[0] + MOVES[planned][0], pos[1] + MOVES[planned][1])
                    deadly = not l.passable(n) or l.hazard_active(n, t + 1)
                else:
                    deadly = None
                nxt = (pos[0] + MOVES[mv][0], pos[1] + MOVES[mv][1])
                died = not l.passable(nxt) or l.hazard_active(nxt, t + 1)
                if deadly:
                    c["deadly planned move: " + ("followed" if mv == planned else "deviated, died" if died
                                                 else "deviated, survived")] += 1
                elif planned and mv != planned:
                    c["deviated from a safe planned move"] += 1
                if died:
                    break
                pos, t = nxt, t + 1
        n = len(rows)
        print(f"\n{os.path.relpath(f)}  n={n}")
        for k in sorted(c, key=str):
            if isinstance(k, tuple):
                print(f"  plan {'ok ' if k[1] else 'bad'} -> closed {'ok ' if k[3] else 'bad'}: {c[k]}")
        for k in sorted(k for k in c if isinstance(k, str)):
            print(f"  {k}: {c[k]}")
