"""Bound-style pattern levels (ch 2, opt-in): fields fully covered by timed hazards with a rhythm, as in
StarCraft "bound" maps, instead of random bars.

A level is a row of sections, left to right, separated by safe columns ('.') where the unit can wait to change
its beat. S is in column 0, G in the last column (random rows). Each section is a rectangle of hazard cells in
one pattern; every cell is active for exactly one tick per period, at a phase that depends on its position:
  abab      checkerboard, period 2: phase (r + c) % 2      (enter on the beat, then never wait inside)
  sweep_r   a wave moving right, one column per tick: phase c % P   (P > section width leaves a gap)
  sweep_l   a wave moving left:  phase (-c) % P
  diag      a diagonal wave: phase (r + c) % P
Cells with the same (period, phase) share one hazard letter, so the existing Hazard / solver / verifier /
renderer work unchanged. Every level is checked solvable by the exact solver, and the naive run-straight path
must die.
"""
from __future__ import annotations

import random

from .generate import HAZARD_NAMES
from .level import Hazard, Level
from .solve import naive_moves, solve
from .verify import simulate

PATTERNS = ("abab", "sweep_r", "sweep_l", "diag")


def _phase(kind: str, r: int, c: int, period: int) -> int:
    if kind == "abab":
        return (r + c) % 2
    if kind == "sweep_r":
        return c % period
    if kind == "sweep_l":
        return (-c) % period
    if kind == "diag":
        return (r + c) % period
    raise ValueError(kind)


def bound_params(d: int) -> dict:
    """d 1..6: more sections, wider sections, longer periods."""
    if not 1 <= d <= 6:
        raise ValueError("bound difficulty must be in 1..6")
    return {"sections": 1 + (d - 1) // 2, "height": 5 + d // 2, "min_w": 2, "max_w": 2 + (d + 1) // 2,
            "max_period": 3 + d // 2}


def _try(rng: random.Random, d: int, seed: int, kinds: tuple[str, ...], naive_must_die: bool = True) -> Level | None:
    p = bound_params(d)
    H = p["height"]
    col, layout = 1, []  # column 0 is the start column
    for _ in range(p["sections"]):
        w = rng.randint(p["min_w"], p["max_w"])
        kind = rng.choice(kinds)
        period = 2 if kind == "abab" else rng.randint(max(2, w + 1 if kind.startswith("sweep") else 2),
                                                       max(p["max_period"], w + 1))
        offset = rng.randrange(period)
        layout.append((col, w, kind, period, offset))
        col += w + 1  # one safe column after each section
    W = col  # the last safe column is the goal column
    groups: dict[tuple[int, int], list] = {}
    for c0, w, kind, period, offset in layout:
        for r in range(H):
            for c in range(c0, c0 + w):
                ph = (_phase(kind, r, c - c0, period) + offset) % period
                groups.setdefault((period, ph), []).append((r, c))
    if len(groups) > len(HAZARD_NAMES):
        return None
    hazards = tuple(Hazard(HAZARD_NAMES[i], tuple(cells), per, (ph,))
                    for i, ((per, ph), cells) in enumerate(sorted(groups.items())))
    start, goal = (rng.randrange(H), 0), (rng.randrange(H), W - 1)
    lvl = Level(W, H, frozenset(), start, goal, hazards, max_moves=10_000, seed=seed, difficulty=d)
    sol = solve(lvl, max_moves=4 * W * H)
    if sol is None:
        return None
    opt = len(sol)
    lvl = Level(W, H, frozenset(), start, goal, hazards, max_moves=opt + max(3, opt // 3), seed=seed,
                difficulty=d, optimal_moves=opt)
    nm = naive_moves(lvl)
    if naive_must_die and nm is not None and simulate(lvl, nm).success:
        return None
    lvl.layout = layout  # type: ignore[attr-defined]  # for inspection only, not serialized
    return lvl


def generate_bound(difficulty: int, seed: int, kinds: tuple[str, ...] = PATTERNS, max_tries: int = 2000,
                   naive_must_die: bool = True) -> Level:
    """Deterministic: same (difficulty, seed, kinds, naive_must_die) gives the same level.
    naive_must_die=False also keeps levels where running straight works (balanced timing probes)."""
    rng = random.Random(seed * 1_000_033 + difficulty * 104_729 + 17)
    for _ in range(max_tries):
        lvl = _try(rng, difficulty, seed, kinds, naive_must_die)
        if lvl is not None:
            return lvl
    raise RuntimeError(f"could not generate bound level d={difficulty} seed={seed}")
