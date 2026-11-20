import glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from boundgym import (Hazard, Level, generate, naive_moves, parse_moves, render_prompt,
                      reward, simulate, solve)


def tiny(max_moves=6):
    # S . A . G   hazard A at (0,2), active when t % 2 == 0
    return Level(5, 1, frozenset(), (0, 0), (0, 4),
                 (Hazard("A", ((0, 2),), 2, (0,)),), max_moves=max_moves)


def test_timing_semantics():
    l = tiny()
    r = simulate(l, list("RRRR"))           # reaches A at t=2 (active) -> dies
    assert not r.success and r.reason == "hazard" and r.moves_used == 2
    assert simulate(l, list("RWRRR")).success   # reaches A at t=3 (safe)
    assert solve(l) is not None and len(solve(l)) == 5


def test_failure_reasons():
    l = tiny()
    assert simulate(l, ["U"]).reason == "illegal_move"
    assert simulate(l, ["R"]).reason == "did_not_reach_goal"
    assert simulate(tiny(max_moves=4), list("RWRRR")).reason == "out_of_moves"
    assert solve(tiny(max_moves=4)) is None


def test_parse_and_reward():
    l = tiny()
    assert parse_moves("think... <moves>R W R R R</moves>") == list("RWRRR")
    assert parse_moves("<moves>bad</moves><moves>R,W,R,R,R</moves>") == list("RWRRR")  # last block wins
    assert parse_moves("<moves>R R and then go left</moves>") is None   # prose inside -> rejected
    assert parse_moves("R W R R R") is None
    # stray opening tag in the reasoning must not swallow the final answer
    assert parse_moves("I'll answer in <moves> format.\n</think>\n<moves>R W R R R</moves>") == list("RWRRR")
    assert reward(l, "<moves>RWRRR</moves>") == 1.0
    assert reward(l, "<moves>RRRR</moves>") == 0.0
    assert 0 < reward(l, "<moves>RRRR</moves>", shaped=True) <= 0.2
    assert reward(l, "no tags", shaped=True) == 0.0


@pytest.mark.parametrize("d", range(1, 11))
def test_generated_levels_are_valid(d):
    for seed in range(15):
        l = generate(d, seed)
        sol = solve(l)
        assert sol is not None and len(sol) == l.optimal_moves <= l.max_moves
        assert simulate(l, sol).success
        if d >= 2:
            assert not simulate(l, naive_moves(l)).success
        assert l.start not in l.walls and l.goal not in l.walls
        assert l.hazard_at(l.start) is None and l.hazard_at(l.goal) is None
        names = {h.name for h in l.hazards}
        assert not names & set("UDLRWSG")


def test_deterministic_and_roundtrip():
    a, b = generate(5, 42), generate(5, 42)
    assert a.to_json() == b.to_json()
    c = Level.from_json(a.to_json())
    assert c.to_json() == a.to_json() and solve(c) == solve(a)
    assert "<moves>" in render_prompt(a)


def test_gym_env_oracle_rollout():
    pytest.importorskip("gymnasium")
    from boundgym.env import ACTIONS, BoundGridEnv
    env = BoundGridEnv(difficulty=(1, 6))
    for seed in range(10):
        obs, _ = env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        total, done = 0.0, False
        for m in solve(env.level):
            obs, r, term, trunc, info = env.step(ACTIONS.index(m))
            total += r
            done = term or trunc
        assert done and total == 1.0 and info["reason"] == "goal"


def test_trl_hooks():
    from boundgym.trl_hooks import boundgym_reward, make_records
    recs = make_records([2], 3)
    lv = Level.from_json(recs[0]["level"])
    good = "<moves>" + " ".join(solve(lv)) + "</moves>"
    conv = [[{"role": "assistant", "content": good}], [{"role": "assistant", "content": "nope"}]]
    assert boundgym_reward(conv, [recs[0]["level"]] * 2) == [1.0, 0.0]
    from boundgym.render import render_prompt_coords
    rc = make_records([2], 3, prompt="coords")
    assert rc[0]["level"] == recs[0]["level"] and rc[0]["prompt"][1]["content"] == render_prompt_coords(lv)
    assert recs[0]["prompt"][1]["content"] == render_prompt(lv)            # default unchanged


def test_timeline_prompt_matches_hazard_rule():
    from boundgym.render import hazard_timeline
    l = generate(4, 7)
    lines = hazard_timeline(l).splitlines()
    assert len(lines) == l.max_moves
    for t, line in enumerate(lines, start=1):
        listed = set(line.split(":", 1)[1].split()) - {"-"}
        assert listed == {h.name for h in l.hazards if h.active(t)}


def test_viz_trace_matches_verifier(tmp_path):
    pytest.importorskip("PIL")
    from boundgym.viz import render_frames, save_gif, trace
    l = generate(3, 5)
    for moves in (solve(l), naive_moves(l), list("UUUUUUUU"), list("W")):
        tr = trace(l, moves)                       # asserts agreement with simulate()
        assert tr.reason == simulate(l, moves).reason
    frames = render_frames(l, trace(l, solve(l)), title="t")
    assert len(frames) == l.optimal_moves + 2      # one per t, plus held final banner
    save_gif(frames, str(tmp_path / "x.gif"))
    assert (tmp_path / "x.gif").stat().st_size > 0


def _brute_optimal(l):
    """Independent of solve(): BFS over the full time-expanded graph (cell, t), no t % cycle dedup."""
    from collections import deque
    from boundgym.level import MOVES
    seen, q = {(l.start, 0)}, deque([(l.start, 0)])
    while q:
        pos, t = q.popleft()
        if t >= l.max_moves:
            continue
        for dr, dc in MOVES.values():
            n = (pos[0] + dr, pos[1] + dc)
            if not l.passable(n) or l.hazard_active(n, t + 1):
                continue
            if n == l.goal:
                return t + 1
            if (n, t + 1) not in seen:
                seen.add((n, t + 1))
                q.append((n, t + 1))
    return None


def _some_static_shortest_path_survives(l):
    """True if ANY hazard-free shortest path (not just naive_moves' tie-break) survives the hazards."""
    from boundgym.level import MOVES
    from boundgym.solve import static_distances
    dist = static_distances(l)
    frontier = {l.start}
    for t in range(1, dist[l.start] + 1):
        frontier = {n for p in frontier for dr, dc in (MOVES[m] for m in "RDLU")
                    for n in [(p[0] + dr, p[1] + dc)]
                    if dist.get(n) == dist[p] - 1 and not l.hazard_active(n, t)}
    return l.goal in frontier


FROZEN = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "levels*", "d*.jsonl")))


@pytest.mark.parametrize("path", FROZEN, ids=lambda p: os.path.relpath(p, os.path.join(os.path.dirname(p), "..")))
def test_frozen_sets_optimal_and_reproducible(path):
    """Every frozen eval level: solvable, optimal_moves confirmed by an independent search,
    identical to the generator's output, and from d3 no hazard-free shortest path survives."""
    with open(path) as f:
        levels = [Level.from_json(line) for line in f]
    assert levels
    for l in levels:
        assert _brute_optimal(l) == l.optimal_moves == len(solve(l))
        assert generate(l.difficulty, l.seed).to_json() == l.to_json()
        if l.difficulty >= 3:
            assert not _some_static_shortest_path_survives(l)


def test_verifier_format_rules():
    """Documented leniencies: they relax format, never correctness."""
    l = tiny()
    assert reward(l, "<moves>r w r r r</moves>") == 1.0             # case-insensitive
    assert simulate(l, list("RWRRR") + list("UUUU")).success         # moves after reaching G are ignored
    assert reward(l, "<think><moves>RWRRR</moves></think> unsure") == 1.0  # last block counts, wherever it is
    assert reward(l, "<moves>RWRRR</moves> then <moves>RRRR</moves>") == 0.0  # ...and only the last


def test_scratchpad_prompt_extends_modulo_and_parses():
    from boundgym.render import PROMPTS, render_prompt
    lvl = generate(3, 0)
    sp, base = PROMPTS["scratchpad"](lvl), render_prompt(lvl)
    head = base.rsplit("\n\nGive your final answer", 1)[0]
    assert sp.startswith(head) and sp.endswith(base[len(head):]) and "<trace></trace>" in sp
    answer = "<trace>\nt=1 R (3,1) C: 1%2=1 in {1} ACTIVE -> dead\n</trace>\n<moves>R W D</moves>"
    assert parse_moves(answer) == ["R", "W", "D"]


def test_coords_prompt_lists_every_cell():
    import re
    from boundgym.render import PROMPTS, render_prompt
    for d in (3, 5):
        lvl = generate(d, 1)
        cp, base = PROMPTS["coords"](lvl), render_prompt(lvl)
        head, tail = base.split("\n\nLegend:", 1)
        assert cp.startswith(head) and cp.endswith("\n\nLegend:" + tail)   # only an inserted block
        block = cp[len(head):-len("\n\nLegend:" + tail)]
        cells = lambda label: {(int(r), int(c)) for r, c in re.findall(
            r"\((\d+),(\d+)\)", next(l for l in block.splitlines() if l.strip().startswith(label)))}
        assert cells("S (start)") == {lvl.start} and cells("G (goal)") == {lvl.goal}
        assert cells("# (walls)") == set(lvl.walls)
        for h in lvl.hazards:
            assert cells(f"{h.name}:") == set(h.cells)


def test_spaced_prompt_keeps_cells_in_columns():
    from boundgym.render import PROMPTS, render_map, render_prompt
    lvl = generate(5, 2)
    sp = PROMPTS["spaced"](lvl)
    dense = render_map(lvl)
    assert sp.replace(sp.split("Map (row numbers on the left, column numbers on top):\n")[1].split("\n\nLegend:")[0],
                      dense) == render_prompt(lvl)                     # only the map changed
    rows = sp.split("column numbers on top):\n")[1].split("\n\nLegend:")[0].split("\n")
    header = rows[0][3:].split(" ")
    for r, line in enumerate(rows[1:]):
        cells = line[3:].split(" ")
        assert len(cells) == lvl.width == len(header)
        assert cells[lvl.goal[1]] == "G" if r == lvl.goal[0] else True
        assert cells[lvl.start[1]] == "S" if r == lvl.start[0] else True


LAYOUT_SETS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "chapter2", "levels_*", "d*.jsonl")))


@pytest.mark.parametrize("path", LAYOUT_SETS, ids=lambda p: os.path.relpath(p, os.path.join(os.path.dirname(p), "../..")))
def test_layout_sets_optimal_and_reproducible(path):
    """ch 2 layout diagnostics: levels_mirror = mirror of levels/ (same optimal length), levels_free = layout "free"."""
    from boundgym.generate import mirror
    with open(path) as f:
        levels = [Level.from_json(line) for line in f]
    src = None
    if "levels_mirror" in path:
        with open(os.path.join(os.path.dirname(__file__), "..", "levels", os.path.basename(path))) as f:
            src = [Level.from_json(line) for line in f]
    for i, l in enumerate(levels):
        assert _brute_optimal(l) == l.optimal_moves == len(solve(l))
        if src:
            assert mirror(src[i]).to_json() == l.to_json() and l.goal[1] == 0 and l.start[1] == l.width - 1
            plan = [{"L": "R", "R": "L"}.get(m, m) for m in solve(src[i])]
            assert simulate(l, plan).success                        # mirrored optimal plan works
        elif "levels_bound" in path:
            from boundgym.patterns import generate_bound
            assert generate_bound(l.difficulty, l.seed).to_json() == l.to_json()
        else:
            assert generate(l.difficulty, l.seed, layout="free").to_json() == l.to_json()


def test_default_layout_unchanged():
    # layout="free" is opt-in; the default reproduces the original generator (frozen sets also checked above)
    assert generate(3, 1_000_000).to_json() == generate(3, 1_000_000, layout="lr").to_json()
    assert generate(3, 1_000_000).to_json() != generate(3, 1_000_000, layout="free").to_json()


def test_wait_at_edge_baseline():
    from boundgym import wait_at_edge_moves
    l = tiny()                                   # S . A . G, A active at even t: running straight dies at t=2
    assert not simulate(l, naive_moves(l)).success
    mv = wait_at_edge_moves(l)
    assert mv == list("WRRRR") and simulate(l, mv).success
    # stalls (no detour) when no timed gap exists: two-cell bar firing on both odd ticks in a 1-row corridor
    l2 = Level(5, 1, frozenset(), (0, 0), (0, 4), (Hazard("C", ((0, 1), (0, 2)), 2, (1,)),), max_moves=8)
    assert set(wait_at_edge_moves(l2)) == {"W"} and solve(l2) is None


def test_bound_patterns():
    import random
    from boundgym.patterns import generate_bound
    for d in range(1, 7):
        for seed in range(5):
            l = generate_bound(d, seed)
            assert l.to_json() == generate_bound(d, seed).to_json()        # deterministic
            assert len(solve(l)) == l.optimal_moves == _brute_optimal(l)
            assert not simulate(l, naive_moves(l)).success
            assert all(len(h.on) == 1 for h in l.hazards)                 # one active tick per period
    # abab, one section: once in sync, any wait-free walk is safe (a wait inside the field kills).
    # (With two sections the phases can differ: d3 seed 0 has the solver wait once between them.)
    l = generate_bound(2, 0, kinds=("abab",))
    assert len(l.layout) == 1
    rng = random.Random(0)
    first = solve(l)
    for _ in range(200):
        k = next(i for i, m in enumerate(first) if m != "W" and first[:i + 1].count("R") == 1)
        walk = first[:k + 1] + [rng.choice("UDLR") for _ in range(6)]   # enter the field as the solver does
        r = simulate(l, walk)
        assert r.reason != "hazard" or "W" in walk


def test_coords_timeline_prompt():
    from boundgym.render import PROMPTS
    lvl = generate(3, 4)
    cp, ct = PROMPTS["coords"](lvl), PROMPTS["coords_timeline"](lvl)
    head = cp.split("\n\nRules:", 1)[0]
    assert ct.startswith(head) and ct.endswith("\n\nRules:" + cp.split("\n\nRules:", 1)[1])
    for t in range(1, lvl.max_moves + 1):                       # every line matches the hazard rule
        line = next(l for l in ct.splitlines() if l.strip().startswith(f"t={t:>2}:") or l.strip().startswith(f"t={t}:"))
        on = set(line.split(":", 1)[1].split()) - {"-"}
        assert on == {h.name for h in lvl.hazards if h.active(t)}


def test_abab_probe_set():
    """chapter5/levels_abab: single-section abab levels, straight runs allowed; every level dies if the optimal
    plan is shifted by one tick (the t-1 off-by-one is always fatal at period 2)."""
    from boundgym.patterns import generate_bound
    path = os.path.join(os.path.dirname(__file__), "..", "chapter5", "levels_abab", "d2.jsonl")
    levels = [Level.from_json(l) for l in open(path)]
    for l in levels:
        assert generate_bound(2, l.seed, kinds=("abab",), naive_must_die=False).to_json() == l.to_json()
        s = solve(l)
        assert len(s) == l.optimal_moves == _brute_optimal(l) and s.count("W") <= 1
        shifted = s[:s.index("W")] + s[s.index("W") + 1:] if "W" in s else ["W"] + s
        assert simulate(l, shifted).reason == "hazard"
    waits = [solve(l).count("W") for l in levels]
    assert 0.3 < sum(waits) / len(waits) < 0.7                      # balanced: no fixed "wait once" answer


def test_hazard_progress_shaping():
    """hazard_progress pays partial credit for hazard deaths only; walls and stopping short get 0."""
    from boundgym import Hazard, Level
    from boundgym.verify import reward
    # 1x5 corridor, hazard at col 3 active on t=3 (odd); walking straight dies there at t=3
    l = Level(5, 1, frozenset(), (0, 0), (0, 4), (Hazard("A", ((0, 3),), 2, (1,)),), max_moves=10)
    assert reward(l, "<moves>RRR</moves>", shaping="hazard_progress") > 0          # hazard death after progress
    assert reward(l, "<moves>RR</moves>", shaping="hazard_progress") == 0.0        # stopped short
    assert reward(l, "<moves>U</moves>", shaping="hazard_progress") == 0.0         # off the grid
    assert reward(l, "<moves>RR</moves>", shaping="progress") > 0                  # old shaping pays stopping short
    assert reward(l, "<moves>RRWRR</moves>", shaping="hazard_progress") == 1.0
    assert reward(l, "<moves>RRR</moves>") == 0.0                                  # default is strict
