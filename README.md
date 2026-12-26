# boundgym

**Goal:** wanted to go through the motions of a rudimentary RL-for-LLM workflow. This small verifiable RL env is based around 2D grid puzzles in the style of obstacle courses such as "Frogger" - the hazards are tiles that toggle between hazardous and safe, and they behave in a predictable pattern. There are also harmless walls that cannot be occupied by the player. (The name comes from "bound" maps, a StarCraft: Brood War custom-map genre built around dodging timed hazards.)

Build the env → measure → train with GRPO → diagnose → replicate

**Where it ended up:** listing the map's coordinates in the prompt helped far more than training did. It took the untrained 4B from 42% to 73% on d3 and from 18% to 46% on d5. The best GRPO run gained 12 points on each, on the original prompt. Two 50-step GRPO runs on top of the better prompt added nothing measurable.

<p align="center">
  <img src="docs/media/timing.gif" alt="One d3 level: the naive shortest path dies on a hazard; the exact solver waits once and walks through" width="720">
</p>

Shown: Two plans running on the same level. Running straight (left): game over on hazard C at t=3. The solver's optimal plan
(right) waits once and passes between the hazard toggling off/on. So this is about timing on top of pathfinding.

## What boundgym is

- Player walks from `S` to `G` on a grid. Hazard cells (letters) are active on a fixed cycle (`t % period`). Standing on an active hazard ends the run. Moves: U/D/L/R/W (up/down/left/right/wait)
- **Every level is solvable, plus the best answer is known.** The generator keeps only levels the exact solver proves to be solvable. On d2, the naive "run-straight" path (one hazard-free shortest path, fixed tie-break) must fail; other equally short paths may still survive. From d3, *every* hazard-free shortest path fails: the optimal route is longer, so the player has to wait or detour. An independent search over every (cell, time) state confirms solvability and the optimal length for all 900 frozen eval levels (`tests/test_core.py`).
- **Verifier = Reward.** It replays the moves and returns 1 only if the player reaches `G` alive within the move limit. There's no partial credit so we knock out a lot of reward hacks. Format rules: the last `<moves>` block in the output counts (case-insensitive, separators allowed), and moves after reaching `G` are ignored. These relax format only; a reward of 1 always needs a sequence that really reaches the goal.
- One difficulty knob (d1 to d8: grid size, hazard count, cycle lengths). Frozen held-out sets use seeds ≥ 1,000,000; training uses seeds from 0.
- The model sees the map and schedules as text, then answers with `<moves>…</moves>`.

## Why?

- This isn't a state-of-the-art solver. I wanted to work through the whole RL workflow on a problem small enough to verify every step:
  1. Environment correctness
  2. Eval trustworthiness
  3. Does training move the real metric, or just the training reward?
- Chapter 3's question: **Is GRPO teaching the 4B model to plan, or just change surface behaviour?**
- Chapter 4's question: **What is actually holding the model back?**

```mermaid
flowchart LR
  A[Build env<br/>generator · exact solver · verifier] --> B[Baselines<br/>model size, thinking, budget, prompt]
  B --> C[Eval protocol<br/>held-out sets · 4 tries · paired CIs]
  C --> D[GRPO runs<br/>g1–g4]
  D --> E{Did solve rate<br/>move at 32k?}
  E -- no --> F[Diagnose<br/>cut-off share · #solved / #finished · failure modes]
  F --> D
  E -- yes --> G[Replicate on<br/>fresh levels]
  G --> H[Prompt screens<br/>what limits the 4B?]
  H --> I[GRPO on the<br/>better prompt<br/>g6, g8]
```

## How the model fails

<p align="center">
  <img src="docs/media/failure_modes.gif" alt="Real Qwen3-4B attempts, one per outcome: success, hazard death, illegal move, stopped short, cut off" width="720">
</p>

- Real Qwen3-4B attempts (thinking mode, d3): success, hazard death, walking into a wall, stopping one cell short, and getting cut off by the token budget.
- Base Qwen3-4B on d5: 30% hazard deaths, 26% wall bumps, 20% stopping short. **Didn't show one single dominant error type** (`chapter5/failure_taxonomy.py`). Chapter 4 later traced most of the stopping short to a map-reading error.
- The individual outcomes are in [`docs/media/modes/`](docs/media/modes/) ([goal](docs/media/modes/goal.gif) · [hazard](docs/media/modes/hazard.gif) · [illegal move](docs/media/modes/illegal_move.gif) · [stopped short](docs/media/modes/did_not_reach_goal.gif) · [cut off](docs/media/modes/truncated.gif)).

## Baselines (chapter 1–2)

- "Before" curve at 32k, thinking mode (solve rate on d3 / d5): 1.7B 14% / 2%, **4B 44% / 22%**, 14B-AWQ 68% / 36% (one attempt per level; the 4-attempt protocol used from chapter 3 on gives 4B 42% / 18%). 4B sits in the useful range: it solves some levels, so there's signal, but leaves plenty of headroom for us to improve.
- Thinking matters: without it, 4B solves just 2% of d3 (vs 44% with thinking at 32k). So does the budget: at 8k with thinking, 60% of d3 attempts are cut off (leading to solve rate 18%).
- A per-step hazard timeline in the prompt didn't beat the modulo rule (ch 2).
- Practical learning: don't neglect the scorer. A parser bug was rejecting correct answers (up to 8 pts per set) until it was caught. The saved outputs were then re-scored.

## Training: what worked and what didn't (chapter 3)

<p align="center">
  <img src="docs/figures/training_budget.svg" alt="Share cut off and solved-of-finished over 100 training steps, g2 at 8k vs g4 at 16k" width="860">
</p>

- Setup: TRL GRPO, LoRA r=32, colocated vLLM, strict 0/1 reward, 4 levels × 8 attempts per step, on an RTX 5090.
- | run | change | outcome |
  |---|---|---|
  | g1, g2 | 8k budget | ~20% shorter answers, **no accuracy gain** |
  | g3 | LR 5e-5 | collapsed: longer, more random output |
  | g4 | **16k budget** | **observed accuracy gain** |
- **Key finding: token budget decides learnings from reward:** reward = (1 − share cut off) × solved-of-finished.
  - At 8k, ~55% of attempts were cut off, so the easiest gain was just finishing sooner.
  - At 16k, ~12% were cut off. So the gain had to come from solving (the right panel above).
- Reading training curves?
  - Viewing training reward graph alone: misleading
  - All runs see the same levels in the same order, so compare runs at the same step, not a run against its own start.

## Test Result

<p align="center">
  <img src="docs/figures/eval_vs_base.svg" alt="Solve-rate difference vs base per checkpoint with 95% intervals, d3 and d5" width="860">
</p>

- **Keep unused levels for unbiased testing.** g4 was picked as the winner on the original sets, which inflates those numbers. The fresh/unused set (seeds 2,000,000+) was generated afterwards.
- On fresh levels:
  - **d3: +14 pts [+3, +24]**, a clear gain (40% → 53%).
  - **d5: +6 [−2, +14]**, pointing the right way, but not significant enough alone.
  - Pooled with the originals: d3 +12.8 [+6.2, +19.2], d5 +9.0 [+3.2, +14.5].
- tl;dr **a clear gain at training-level difficulty, with a likely but smaller transfer to harder levels.**
- Answers got slightly *shorter*, so this isn't just the model thinking longer. The gain is mostly fewer wall bumps (better position tracking), followed by fewer hazard deaths.
- Limits:
  - One run per configuration
  - One model size
  - 100 steps (This alone being ~28 hours on one GPU...)

## What was holding the model back (chapter 4)

- **Mostly map reading, not planning.** The model often read the goal as one column too far left, so its plan stopped one step short. It seems to miscount cells along dense map rows, where one token can cover several cells.
- **The fix was the prompt.** I added a list of (row, column) positions for the start, goal, walls and hazards, with no training. All four gains are significant:

  | levels | original prompt | with coordinates | difference [95% CI] |
  |---|---|---|---|
  | d3 | 42% | **73%** | +32 [+23, +40] |
  | d5 | 18% | **46%** | +28 [+18, +36] |
  | d3, fresh levels | 40% | **64%** | +24 [+13, +36] |
  | d5, fresh levels | 23% | **53%** | +30 [+20, +40] |

- For scale: the 14B, on the original prompt, solves 68% / 36%.
- **Things that didn't raise the solve rate:**
  - A per-tick scratchpad: d3 +1 [−8, +9], d5 −4 [−11, +2].
  - A per-step hazard schedule on top of the coordinates. It removed the off-by-one timing error, but wall bumps and cut-offs rose to match.
  - Planning first, then playing one move at a time. Told that its next planned cell was active, the model moved there anyway about 75% of the time.
- **A simple rule still wins on harder levels.** "Follow the shortest path and wait at the edge of a hazard until it's safe" solves 72% / 77%, with no search. The model's problem is carrying out a plan, not coming up with one.

## Training on the better prompt (g5–g8)

- | run | change | outcome |
  |---|---|---|
  | g5 | coordinates prompt | stopped at step 8, no result |
  | g6 | plus d3–d5 training levels, 50 steps | **no significant change**: d3 +2 [−5, +8], d5 −7 [−14, +1] |
  | g7 | plus a shaped reward | stopped early, no result |
  | g8 | g6 with corrected loss weighting | **no significant change**: d3 +1 [−8, +9], d5 −3 [−10, +6] |
- Differences are against the untrained 4B with the same prompt. The intervals still leave room for small effects.
- **A library default was muting the training signal.** TRL corrects for small differences between vLLM's and the trainer's probabilities. Its default multiplies that correction over the whole answer, so at ~10k tokens most attempts counted for almost nothing (g6: median weight 0.006, where about 1 is expected). g8 corrects per token instead, which fixed the weights but not the solve rate.
- **Training got faster:** g8 took 636 s per step vs 1,188 s for g6, 46% less. Most of the saving came from no longer padding every answer to the longest in the batch, though g8's answers were also ~6% shorter.

## Practical things
##### These may not always carry over, but I'll recall encountering these
- Use a budget at which most attempts finish (watch the cut-off% next to training reward)
  - During training: track "solved among finished", not just the reward
- Given a fixed data order, compare runs at the same step
- Replicate the first significant result on new data, generated only after picking the winning checkpoint (g4 was picked for scoring best on the original levels, and part of that lead can be luck; levels made afterwards played no part in picking the winning checkpoint, so they'll give an honest score)
- Make checkpoints resumable from day one: a 100-step run was paused twice, and each pause lost the steps since the last checkpoint
- Try the prompt before training: a 1.5-hour prompt test beat every training run here
- Check a library's default loss weights in the logs before spending days of GPU time
- More: [notes/lessons.md](notes/lessons.md)

## Progress dashboard

<p align="center">
  <img src="docs/figures/dashboard.png" alt="boundgym progress dashboard: chapters, current status, todo" width="860">
</p>

- A local, low-cost/dep-free status page (`scripts/dashboard.py`). It shows:
  - chapters of work, status, todo
  - live training runs with pacing, ETA, and the three training charts
  - evals with paired CIs
- Used to keep a multi-day, frequently paused project resumable (in workflow and in mental state). [docs/dashboard.md](docs/dashboard.md)

## Quick start

- `git lfs install` before cloning: eval results and media are in Git LFS.
- `pip install -e ".[dev]"`, then `pytest -q`.
- Freeze held-out level sets: `python scripts/make_levels.py`; non-LLM baselines: `python scripts/baselines.py`.
- Evaluate a model served by vLLM: `scripts/eval_openai.py` (see `chapter1/README.md`).
- Train: `chapter3/train_grpo.py` (needs the vLLM venv; see `notes/environment.md`). Evaluate a checkpoint: `chapter3/eval_ckpt.sh`.
- Regenerate the README figures: `.venv/bin/python scripts/make_readme_figures.py`. Regenerate the demo animations: `python scripts/make_demo.py` (writes `.gif`, plus `.mp4` and `.webm` with the same timing, to `docs/media/`).

## Repository map

- `boundgym/`: the environment (level, generate, solve, verify, render, env, trl_hooks).
- `chapter1/` to `chapter5/`: experiments and their results; `chapter3/WRITEUP.md` is the chapter 3 story. Readability note: Other .md files in the repo contain autogenerated reports.
- `notes/`: results, findings, lessons, issues, changes. [`progress.md`](progress.md) is the hub for the project's work state; [`todo.md`](todo.md) is the task list. These were logged by the agent as it ran the project (see below).
- Full tree: [notes/architecture.md](notes/architecture.md)

## How this was built

- The project started in a Claude project session on claude.ai, where the chapter 1 kit (environment, exact solver, verifier, eval script) was written. It then moved to local development, with Claude Code as the agent running the experiments on my machine.
- The notes (`progress.md`, `todo.md`, `notes/*.md`, the run READMEs) were logged by the agent as it ran the project, which is why some of them are written in its voice.

## Next Steps

No runs are planned right now. If I pick this up again:

- Let the model check a route with a simulator before answering. Fixing one kind of error so far has only moved failures to another kind, so this targets timing and wall bumps together
- Teach execution directly: fine-tune on worked step-by-step solutions first, then GRPO
- Ch 5: look inside the model: probes for position and tick
