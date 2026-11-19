"""Text rendering for LLM prompts."""
from __future__ import annotations

from .level import Level

SYSTEM_PROMPT = (
    "You solve timed obstacle courses. Think step by step if you like, then give "
    "your final answer as moves inside <moves></moves>."
)


def render_map(level: Level) -> str:
    header = "   " + "".join(str(c % 10) for c in range(level.width))
    rows = [header]
    for r in range(level.height):
        line = []
        for c in range(level.width):
            cell = (r, c)
            if cell == level.start:
                ch = "S"
            elif cell == level.goal:
                ch = "G"
            elif cell in level.walls:
                ch = "#"
            else:
                h = level.hazard_at(cell)
                ch = h.name if h else "."
            line.append(ch)
        rows.append(f"{r:>2} " + "".join(line))
    return "\n".join(rows)


def render_prompt(level: Level) -> str:
    haz = []
    for h in level.hazards:
        phases = ", ".join(str(p) for p in h.on)
        haz.append(f"  {h.name}: active when t % {h.period} is in {{{phases}}}   "
                   f"(pattern from t%{h.period}=0: {h.timeline()})")
    haz_text = "\n".join(haz) if haz else "  (none)"
    return f"""Guide the unit from S to G through this timed obstacle course.

Map (row numbers on the left, column numbers on top):
{render_map(level)}

Legend: S start, G goal, # wall, . floor, capital letters are hazard cells.

Hazards (t is the number of moves made so far; t = 0 at the start):
{haz_text}

Rules:
- Each move is one of U (up), D (down), L (left), R (right), W (wait in place).
- Every move, including W, increases t by 1.
- After a move, if the unit stands on a hazard cell that is active at the new t, it dies.
- Moving into a wall or off the map fails the course.
- You must reach G within {level.max_moves} moves.

Give your final answer as space-separated moves, for example <moves>R R D W R</moves>."""


def hazard_timeline(level: Level, horizon: int | None = None) -> str:
    """One line per step t = 1..horizon listing the hazards active at that t."""
    horizon = level.max_moves if horizon is None else horizon
    lines = []
    for t in range(1, horizon + 1):
        on = [h.name for h in level.hazards if h.active(t)]
        lines.append(f"  t={t:>2}: {' '.join(on) if on else '-'}")
    return "\n".join(lines)


def render_prompt_timeline(level: Level) -> str:
    """Same as render_prompt, but the hazard rule is spelled out per step
    (no modulo arithmetic needed). Tests reading vs. reasoning."""
    return f"""Guide the unit from S to G through this timed obstacle course.

Map (row numbers on the left, column numbers on top):
{render_map(level)}

Legend: S start, G goal, # wall, . floor, capital letters are hazard cells.

Hazard schedule (t is the number of moves made so far; t = 0 at the start).
Each line lists the hazards that are active at that t ("-" means none):
{hazard_timeline(level)}

Rules:
- Each move is one of U (up), D (down), L (left), R (right), W (wait in place).
- Every move, including W, increases t by 1.
- After a move, if the unit stands on a hazard cell that is active at the new t, it dies.
- Moving into a wall or off the map fails the course.
- You must reach G within {level.max_moves} moves.

Give your final answer as space-separated moves, for example <moves>R R D W R</moves>."""


SCRATCHPAD_METHOD = """

Method (required): track the state one tick at a time. When you check a route, write one line per move:
  t=<new t> <move> (<row>,<col>) <cell>: <check>
where t is the value AFTER the move, (row,col) is the cell after the move (U is row-1, D row+1, L col-1, R col+1),
<cell> is its map character, and <check> is "safe" for a non-hazard cell, or for a hazard cell the explicit test
at the new t, e.g. "7%4=3 in {2,3} ACTIVE -> dead" or "8%4=0 not in {2,3} -> safe".
Example lines:
  t=1 R (0,1) .: safe
  t=2 D (1,1) A: 2%4=2 in {2,3} ACTIVE -> dead
If a line ends in dead, a wall, or off the map, change the plan (a W wait often fixes timing) and re-check from there.

Before the final answer, copy the trace of your chosen route, one line per move, inside <trace></trace>.
Then give the moves."""


def render_prompt_scratchpad(level: Level) -> str:
    """The modulo prompt plus a required per-tick trace (new t, position, explicit hazard test).
    Targets the hazard-timing off-by-one and position-tracking errors (ch 4 screen)."""
    base = render_prompt(level)
    head, tail = base.rsplit("\n\nGive your final answer", 1)
    return head + SCRATCHPAD_METHOD + "\n\nGive your final answer" + tail


def cell_positions(level: Level) -> str:
    """S, G, walls and each hazard's cells as explicit (row, col) lists, built from the Level (not the map text)."""
    fmt = lambda cells: ", ".join(f"({r},{c})" for r, c in sorted(cells)) or "(none)"
    lines = [f"  S (start): {fmt([level.start])}", f"  G (goal): {fmt([level.goal])}",
             f"  # (walls): {fmt(level.walls)}"]
    lines += [f"  {h.name}: {fmt(h.cells)}" for h in level.hazards]
    return "\n".join(lines)


def render_prompt_coords(level: Level) -> str:
    """The modulo prompt plus an explicit (row, col) list of S, G, walls and hazard cells after the map.
    Targets the map misread (goal read one column left, hazards on the wrong cell) from the ch 4 trace check."""
    base = render_prompt(level)
    head, tail = base.split("\n\nLegend:", 1)
    return (head + "\n\nThe same cells as (row, col) coordinates (row 0 is the top row, column 0 the left column):\n"
            + cell_positions(level) + "\n\nLegend:" + tail)


def render_prompt_spaced(level: Level) -> str:
    """The modulo prompt with the map written one cell per space-separated token (header and rows), so a row like
    `S....G` is not tokenized into runs of dots. Same text otherwise. Alternative map-reading fix to `coords`."""
    base = render_prompt(level)
    dense = render_map(level)
    lines = dense.split("\n")
    spaced = ["   " + " ".join(lines[0][3:])] + [l[:3] + " ".join(l[3:]) for l in lines[1:]]
    return base.replace(dense, "\n".join(spaced), 1)


def render_prompt_coords_timeline(level: Level) -> str:
    """coords + the per-step schedule (which hazards are active at each t = 1..max_moves) after the hazard rules.
    Removes the modulo arithmetic and the "which t?" step; the remaining error after coords is hazard timing."""
    base = render_prompt_coords(level)
    head, tail = base.split("\n\nRules:", 1)
    sched = ("\n\nSchedule (t = the number of moves made so far, i.e. after your move; '-' means none active):\n"
             + hazard_timeline(level))
    return head + sched + "\n\nRules:" + tail


# Prompt variants by name. "modulo" is the original and the reference for all ch 1 results.
PROMPTS = {"modulo": render_prompt, "timeline": render_prompt_timeline, "scratchpad": render_prompt_scratchpad,
           "coords": render_prompt_coords, "spaced": render_prompt_spaced,
           "coords_timeline": render_prompt_coords_timeline}
