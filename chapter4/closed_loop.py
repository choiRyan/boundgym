"""Ch 4 closed-loop eval: plan ahead, then play one move at a time with feedback (the human way).

Turn 0 (plan): the coords prompt plus a note that play is turn by turn; thinking on, full budget. The model gives
its whole planned route as <moves>...</moves> (so the plan alone is also scored open-loop, same sample).
Turns 1..max_moves: the model is told the current tick and position (and, with --info local, what each of the
five moves would land on at the next tick); it answers with one move <move>X</move>, thinking off, short budget.
Its earlier turns stay in context (thinking text removed). Each turn also shows its "scratch paper": the plan,
the moves played so far and the planned next move (off with --no-notes: in the smoke test, without notes the
no-think turns lost their place in the plan and drifted off correct plans).
The episode ends on reaching G, dying, an illegal move, an unparseable reply, or the move limit.

  .venv/bin/python chapter4/closed_loop.py --model Qwen/Qwen3-4B --info pos --sets d3,d5 --limit 50 --samples 4 \
      --out chapter4/results/closed_pos

Per attempt it writes: success / reason of the closed-loop episode, the moves played, the plan, and
plan_success / plan_reason (the plan executed open-loop), plus token counts.
"""
import argparse, concurrent.futures as cf, glob, json, os, re, sys, time, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from boundgym import SYSTEM_PROMPT, Level, parse_moves, simulate
from boundgym.level import MOVES
from boundgym.render import PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", default="http://localhost:8000/v1")
ap.add_argument("--model", required=True)
ap.add_argument("--levels", default=os.path.join(os.path.dirname(__file__), "..", "levels"))
ap.add_argument("--sets", default="d3,d5")
ap.add_argument("--limit", type=int, default=50)
ap.add_argument("--samples", type=int, default=4)
ap.add_argument("--temperature", type=float, default=0.6)
ap.add_argument("--plan-tokens", type=int, default=32768)
ap.add_argument("--turn-tokens", type=int, default=256)
ap.add_argument("--prompt", default="coords", help="base prompt variant for the plan turn")
ap.add_argument("--info", default="pos", choices=["pos", "local"],
                help="pos: tick and position each turn; local: also what each move would land on at the next tick")
ap.add_argument("--no-notes", action="store_true",
                help="don't show the plan / moves played / planned next move each turn (the 'scratch paper')")
ap.add_argument("--concurrency", type=int, default=32)
ap.add_argument("--timeout", type=float, default=3600)
ap.add_argument("--out", required=True)
a = ap.parse_args()

PLAN_NOTE = """

This course is played turn by turn. First, plan your whole route now and give it as <moves>...</moves>.
After that, each turn you will be told the current tick t, your position (row, col) and your notes (your plan and
how far along it you are); reply with exactly one
move as <move>X</move> (X is U, D, L, R or W). You may follow your plan or change it."""


def chat(messages, max_tokens, think):
    payload = {"model": a.model, "temperature": a.temperature, "max_tokens": max_tokens, "messages": messages,
               "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=a.timeout) as r:
                j = json.load(r)
            ch = j["choices"][0]
            return ch["message"]["content"] or "", j.get("usage", {}), ch.get("finish_reason")
        except Exception as e:
            if attempt == 3:
                return f"<error>{e}</error>", {}, "error"
            time.sleep(2 ** attempt)


def cell_char(level, c):
    if not level.in_bounds(c):
        return "off the map"
    if c == level.goal:
        return "G"
    if c in level.walls:
        return "wall"
    h = level.hazard_at(c)
    return h.name if h else "."


def state_msg(level, pos, t, plan, played):
    msg = f"t={t}. You are at ({pos[0]},{pos[1]})."
    if not a.no_notes:  # the scratch paper: the plan as written, and where you are in it
        nxt = plan[len(played)] if len(played) < len(plan) else "(plan finished)"
        msg += (f" Your notes: plan {' '.join(plan)}; played so far: {' '.join(played) or '(none)'};"
                f" planned next move: {nxt}.")
    if a.info == "local":
        parts = []
        for m in "UDLRW":
            n = (pos[0] + MOVES[m][0], pos[1] + MOVES[m][1])
            ch = cell_char(level, n)
            if ch in ("off the map", "wall"):
                parts.append(f"{m}: ({n[0]},{n[1]}) {ch}")
            else:
                hz = level.hazard_at(n)
                st = (" ACTIVE at t=" if level.hazard_active(n, t + 1) else " safe at t=") + str(t + 1) if hz else ""
                parts.append(f"{m}: ({n[0]},{n[1]}) {ch}{st}")
        msg += " Your moves: " + "; ".join(parts) + "."
    return msg + " Your move?"


MOVE = re.compile(r"<move>\s*([UDLRW])\s*</move>")
strip_think = lambda s: s.split("</think>")[-1].strip()


def run_one(job):
    idx, sample, level = job
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": PROMPTS[a.prompt](level) + PLAN_NOTE}]
    text, usage, finish = chat(msgs, a.plan_tokens, True)
    plan = parse_moves(text)
    pr = simulate(level, plan) if plan is not None else None
    rec = {"idx": idx, "sample": sample, "seed": level.seed, "difficulty": level.difficulty, "info": a.info,
           "notes": not a.no_notes,
           "prompt": a.prompt, "plan": "".join(plan or []), "plan_success": bool(pr and pr.success),
           "plan_reason": pr.reason if pr else {"length": "truncated"}.get(finish, "bad_format"),
           "plan_tokens": usage.get("completion_tokens"), "plan_completion": text, "turn_tokens": 0, "turns": []}
    if plan is None:  # no plan: the episode can't start in the same way; count it as failed
        rec.update(success=False, reason=rec["plan_reason"], moves="")
        return rec
    msgs.append({"role": "assistant", "content": strip_think(text)})
    pos, t, moves = level.start, 0, []
    reason = "out_of_moves"
    while t < level.max_moves:
        msgs.append({"role": "user", "content": state_msg(level, pos, t, plan, moves)})
        reply, u, _ = chat(msgs, a.turn_tokens, False)
        rec["turn_tokens"] += u.get("completion_tokens") or 0
        rec["turns"].append(reply)
        found = MOVE.findall(reply)
        mv = found[-1] if found else ((parse_moves(reply) or [None])[0])
        if mv is None:
            reason = "bad_format"
            break
        msgs.append({"role": "assistant", "content": f"<move>{mv}</move>"})
        moves.append(mv)
        nxt = (pos[0] + MOVES[mv][0], pos[1] + MOVES[mv][1])
        t += 1
        if not level.passable(nxt):
            reason = "illegal_move"
            break
        pos = nxt
        if level.hazard_active(pos, t):
            reason = "hazard"
            break
        if pos == level.goal:
            reason = "goal"
            break
    rec.update(success=reason == "goal", reason=reason, moves="".join(moves))
    return rec


paths = sorted(glob.glob(os.path.join(a.levels, "d*.jsonl")), key=lambda s: int(os.path.basename(s)[1:-6]))
os.makedirs(a.out, exist_ok=True)
print(f"{'set':>4} {'closed':>7} {'plan':>6} {'hazard':>7} {'illegal':>8} {'bad_fmt':>8} {'plan_tok':>9} {'turn_tok':>9}")
for p in paths:
    name = os.path.basename(p)[:-6]
    if name not in a.sets.split(","):  # noqa
        continue
    levels = [Level.from_json(l) for l in open(p)][: a.limit]
    jobs = [(i, s, l) for i, l in enumerate(levels) for s in range(a.samples)]
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(run_one, jobs))
    with open(os.path.join(a.out, f"{a.model.replace('/', '_')}_{name}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = len(rows)
    c = lambda k: sum(r["reason"] == k for r in rows) / n
    pt = [r["plan_tokens"] for r in rows if r["plan_tokens"]]
    print(f"{name:>4} {sum(r['success'] for r in rows)/n:7.0%} {sum(r['plan_success'] for r in rows)/n:6.0%} "
          f"{c('hazard'):7.0%} {c('illegal_move'):8.0%} {c('bad_format'):8.0%} "
          f"{sum(pt)/max(1, len(pt)):9.0f} {sum(r['turn_tokens'] for r in rows)/n:9.0f}")
