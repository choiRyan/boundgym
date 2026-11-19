"""Score the final <trace> of scratchpad-prompt completions against the real simulation.

  .venv/bin/python chapter4/trace_check.py chapter4/results/scratchpad [--levels levels] [--show N]

For each attempt, the trace lines (`t=<t> <move> (<r>,<c>) <cell>: <check>`) of the final <trace> block are
compared, line by line, with what really happens when the attempt's final moves are executed:
  t        the tick written vs the real tick (line k is tick k)
  move     the move written vs the k-th move of <moves>
  pos      the cell written vs the real cell after the move
  cell     the map character written vs the real one AT THE WRITTEN CELL (map misread, not tracking)
  verdict  "dead"/"ACTIVE" written vs the hazard really being active at the real cell and tick
The first mismatch (in that order of checks within a line) is the attempt's "first divergence".
Lines after the unit dies or leaves the map are not checked. Only the FIRST divergence is counted, so later
categories (e.g. the hazard verdict) are conditional on everything before them being right.
"len_mismatch": no divergence, but the trace has a different number of lines than <moves>.
"""
import argparse, collections, glob, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from boundgym import Level
from boundgym.level import MOVES

LINE = re.compile(r"t\s*=\s*(\d+)\s+([UDLRW])\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*([^\s:]?)\s*:?\s*(.*)")
TRACE = re.compile(r"<trace>(.*?)</trace>", re.S)


def cell_char(level, cell):
    if cell == level.start:
        return "S"
    if cell == level.goal:
        return "G"
    if cell in level.walls:
        return "#"
    h = level.hazard_at(cell)
    return h.name if h else "."


def check(level, completion, moves):
    """Returns (status, first_divergence or None, n_checked_lines)."""
    blocks = TRACE.findall(completion.split("</think>")[-1]) or TRACE.findall(completion)
    if not blocks:
        return "no_trace", None, 0
    lines = [m for m in (LINE.search(l) for l in blocks[-1].splitlines()) if m]
    if not lines:
        return "no_trace", None, 0
    if len(lines) != len(moves):
        len_note = "len_mismatch"
    else:
        len_note = "ok"
    pos, n = level.start, 0
    for k, m in enumerate(lines[: len(moves)], start=1):
        t, mv, r, c, ch, rest = int(m[1]), m[2], int(m[3]), int(m[4]), m[5], m[6]
        dr, dc = MOVES[moves[k - 1]]
        nxt = (pos[0] + dr, pos[1] + dc)
        if not (0 <= nxt[0] < level.height and 0 <= nxt[1] < level.width) or nxt in level.walls:
            return len_note, ("illegal_unflagged" if "wall" not in rest.lower() and "off" not in rest.lower()
                              else None), n
        pos, n = nxt, n + 1
        if t != k:
            return len_note, "t", n
        if mv != moves[k - 1]:
            return len_note, "move", n
        if (r, c) != pos:
            return len_note, "pos", n
        if ch and (0 <= r < level.height and 0 <= c < level.width) and ch != cell_char(level, (r, c)):
            return len_note, "cell", n
        h = level.hazard_at(pos)
        really_dead = bool(h and h.active(k))
        says_dead = bool(re.search(r"active|dead", rest, re.I)) and not re.search(r"not active|inactive", rest, re.I)
        if really_dead != says_dead:
            return len_note, ("missed_hazard" if really_dead else "false_alarm"), n
        if really_dead:
            return len_note, None, n
    return len_note, None, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--levels", default=os.path.join(os.path.dirname(__file__), "..", "levels"))
    ap.add_argument("--show", type=int, default=0, help="print N example divergences")
    a = ap.parse_args()
    for p in sorted(glob.glob(os.path.join(a.results, "*.jsonl"))):
        name = os.path.basename(p).rsplit("_", 1)[1][:-6]
        levels = [Level.from_json(l) for l in open(os.path.join(a.levels, f"{name}.jsonl"))]
        rows = [json.loads(l) for l in open(p)]
        by = collections.defaultdict(collections.Counter)
        shown = 0
        for r in rows:
            moves = list(r["moves"])
            if not moves:
                by["no_answer"][r["reason"]] += 1
                continue
            status, div, _ = check(levels[r["idx"]], r["completion"], moves)
            key = ("no_trace" if status == "no_trace" else div if div else
                   "consistent" if status == "ok" else "len_mismatch")  # shorter/longer trace, no divergence
            by[key][r["reason"]] += 1
            if div and shown < a.show:
                shown += 1
                print(f"-- {name} idx {r['idx']} s{r['sample']} {r['reason']}: first divergence {div}")
        n = len(rows)
        print(f"\n{name}: {n} attempts. First divergence of the final trace (columns: real outcome)")
        outs = sorted({o for c in by.values() for o in c})
        print(f"{'':>18} {'total':>6} " + " ".join(f"{o[:12]:>12}" for o in outs))
        for k, c in sorted(by.items(), key=lambda kv: -sum(kv[1].values())):
            print(f"{k:>18} {sum(c.values()):6d} " + " ".join(f"{c[o]:12d}" for o in outs))


if __name__ == "__main__":
    main()
