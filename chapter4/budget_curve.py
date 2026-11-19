"""Ch 4 rollout speed: what does each token budget buy? Counterfactual from saved 32k evals.

An attempt that finished in <= B completion tokens would have ended the same way under a hard cap of B (sampling is
the same up to B); one that ran longer would have been cut off (no answer -> reward 0). So, per budget B:
  solve@B       share of attempts solved within B tokens
  tokens@B      mean generated tokens with the cap, mean(min(tok, B))
  solves/Mtok   solve@B / tokens@B * 1e6 -- rollout efficiency (what GRPO generation pays per solved sample)
  mixed@B       share of levels whose 4 samples are mixed (some solved, some not) -- the GRPO signal at that cap
Checked against the real think-8k run (chapter1/results vs think32k).

  .venv/bin/python chapter4/budget_curve.py RESULTS_FILE [...]   (default: base, g4 on d3/d5 + ch1 4B think32k)
"""
import collections, glob, json, os, sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
BUDGETS = [4096, 6144, 8192, 10240, 12288, 16384, 20480, 24576, 32768]


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def at_budget(rows, B):
    solved = [r["success"] and (r["completion_tokens"] or 0) <= B for r in rows]
    toks = [min(r["completion_tokens"] or B, B) for r in rows]
    by_level = collections.defaultdict(list)
    for r, s in zip(rows, solved):
        by_level[r["idx"]].append(s)
    multi = [v for v in by_level.values() if len(v) > 1]
    mixed = sum(0 < sum(v) < len(v) for v in multi) / len(multi) if multi else float("nan")
    sr, mt = sum(solved) / len(rows), sum(toks) / len(rows)
    return sr, mt, sr / mt * 1e6, mixed


def main():
    files = sys.argv[1:] or (
        sorted(glob.glob(os.path.join(ROOT, "chapter3/results/base/*.jsonl")))
        + sorted(glob.glob(os.path.join(ROOT, "chapter3/results/g4-*/*.jsonl")))
        + sorted(glob.glob(os.path.join(ROOT, "chapter1/results/think32k/Qwen_Qwen3-4B_d[1235].jsonl"))))
    for f in files:
        rows = load(f)
        print(f"\n{os.path.relpath(f, ROOT)} (n={len(rows)})")
        print(f"  {'budget':>7} {'solve':>6} {'mean tok':>8} {'solves/Mtok':>11} {'mixed lvls':>10}")
        for B in BUDGETS:
            sr, mt, eff, mixed = at_budget(rows, B)
            print(f"  {B:>7} {sr:>6.1%} {mt:>8.0f} {eff:>11.1f} {mixed:>10.0%}")
    # validation: counterfactual 8k from think32k vs the real think-8k run (same levels, 1 sample each)
    print("\nvalidation (4B, counterfactual 8k from think32k vs real think 8k):")
    for d in (1, 2, 3, 5, 8):
        real = os.path.join(ROOT, f"chapter1/results/Qwen_Qwen3-4B_d{d}.jsonl")
        cf = os.path.join(ROOT, f"chapter1/results/think32k/Qwen_Qwen3-4B_d{d}.jsonl")
        if os.path.exists(real) and os.path.exists(cf):
            r, c = load(real), load(cf)
            print(f"  d{d}: real {sum(x['success'] for x in r) / len(r):.0%} (n={len(r)}), "
                  f"counterfactual {at_budget(c, 8192)[0]:.0%} (n={len(c)})")


if __name__ == "__main__":
    main()
