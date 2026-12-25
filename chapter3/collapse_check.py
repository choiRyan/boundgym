"""Pre-registered early stop: has a run collapsed relative to a reference run on the same levels?

  python chapter3/collapse_check.py <run_dir> <ref_run_dir> <step>

Compares means over the 10 steps ending at <step>. Stop (exit 3) if reward is >= 0.15 below the reference, or
>= 0.10 below with entropy >= 0.02 above (g3's pattern vs g2 when its learning rate was too high).
Exit 0 = continue, 4 = not enough steps yet.
"""
import json, os, sys


def window(run, end):
    m = {}
    for line in open(os.path.join(run, "metrics.jsonl")):
        x = json.loads(line)
        if "reward" in x:
            m[x["step"]] = x  # after a resume the later record wins
    steps = range(end - 9, end + 1)
    if any(s not in m for s in steps):
        return None
    return {k: sum(m[s][k] for s in steps) / 10 for k in ("reward", "entropy", "completions/clipped_ratio")}


if __name__ == "__main__":
    run, ref, end = sys.argv[1], sys.argv[2], int(sys.argv[3])
    if not os.path.exists(os.path.join(run, "metrics.jsonl")):
        sys.exit(4)
    a, b = window(run, end), window(ref, end)
    if a is None or b is None:
        sys.exit(4)
    drop, ent = b["reward"] - a["reward"], a["entropy"] - b["entropy"]
    stop = drop >= 0.15 or (drop >= 0.10 and ent >= 0.02)
    print(f"steps {end - 9}-{end}: reward {a['reward']:.3f} vs {b['reward']:.3f}, entropy {a['entropy']:.3f} vs {b['entropy']:.3f}, "
          f"cut off {a['completions/clipped_ratio']:.0%} vs {b['completions/clipped_ratio']:.0%} -> {'STOP' if stop else 'continue'}")
    sys.exit(3 if stop else 0)
