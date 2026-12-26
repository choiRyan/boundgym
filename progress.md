# boundgym progress

Hub for where the project stands. Details live in `notes/`; the task list in [todo.md](todo.md).
Live view: `.venv/bin/python scripts/dashboard.py --background`, then http://127.0.0.1:8765. Start / stop / restart: [docs/dashboard.md](docs/dashboard.md).

## The larger project

Storyline from `chapter1/README.md`:

| Ch | Goal | Status |
|---|---|---|
| 1 | Build the env (generator, exact solver, verifier = RL reward), get a first LLM baseline curve | **Exit task done**: env verified, "before" curves for 1.7B / 4B / 14B-AWQ |
| 2 | Evaluate properly (models, prompts, think vs no-think) | **Done**: think/no-think, budget, model size, prompt format; demo media |
| 3 | GRPO-train a small LLM on it (TRL, `boundgym/trl_hooks.py`) | **Done (initial validation)**: g4 (16k budget) beats base at 32k. Fresh levels: d3 +14 [+3, +24], d5 +6 [−2, +14] n.s. Clear gain at training difficulty, smaller transfer to d5. [Write-up](chapter3/WRITEUP.md). 8k runs only shortened output; g3 (LR 5e-5) collapsed. |
| 4 | Speed up rollouts (solve rate vs tokens trade-off) | **In progress**: prompt screens. Scratchpad n.s.; it exposed a goal-column misread (+14–16 pts if fixed). Coords: +32 / +28 pts (map reading was the bottleneck). Rollout speed not started |
| 5 | Look inside the model | **In progress** (paused): failure taxonomy done (`chapter5/failure_taxonomy.py`); probes not started |
| 6 | Publish | Not started |

## Current status (2026-11-19): coords prompt confirmed (+24 to +32 pts); closed-loop evals running

- **Coords prompt** (explicit (row, col) list of S, G, walls, hazard cells): d3 42 → 73% (+32), d5 18 → 46% (+28);
  fresh levels +24 / +30, all CIs exclude 0. Beats g4 (+12) and the 14B. It's the reference prompt now. Hazard
  timing is the main remaining error.
- **Why:** the layout diagnostics show the goal misread comes from counting along dense map rows from the left
  (mirror: it moves from G to S; free layouts: same (0, −1) offset), not stopping short or the edge.
- Also: wait-at-edge heuristic 72 / 77% beats all LLMs; LLM failures don't track planning depth (execution, not
  strategy). Solve-vs-budget: caps below 16k starve GRPO of signal. Bound-style pattern levels built.
- GRPO g6 (coords prompt, d3–d5 levels, 50 steps): **n.s.** vs the coords prompt alone (d3 +2, d5 −7, CIs span 0);
  on d5 it trades hazard deaths for wall hits. Five GRPO runs, no promote.
- Timing-aid prompt (coords_timeline): n.s., but it removes the off-by-one timing error; wall hits and cut-offs rise
  to match (same reshuffle as g6). abab probe at ceiling.
- **Dropped: g7** (g6 + hazard-only shaped reward), stopped at checkpoint-5 and not to be resumed (2026-12-24): its
  importance weighting gives most rollouts ~0 weight, as in g2–g6. The shaping idea is untested, not refuted.
- **GRPO g8** (g6 with per-token importance weighting + the compute PRs, 2026-12-25): **n.s.** vs the coords prompt (d3 +1,
  d5 −3, CIs span 0). The weights were right (mean 1.00) and steps took 46% less time, but solve rate didn't move. No run planned.

## Repository

Git repo since 2026-11-14 (branch `main`, remote `choiRyan/boundgym` on GitHub, **private while the repo is under review**). MIT licence. History was restarted from a single commit on 2026-11-14 to drop local-machine details (see `notes/changes.md`). Not tracked: virtualenvs, LoRA checkpoints and raw
training samples (`chapter3/runs/*/{checkpoint-*,final,completions}`, ~13 GB, kept on disk only), and `*.log`.
Training curves live in `runs/<run>/metrics.jsonl`. **Git LFS** holds the eval results
(`chapter*/results*/**/*.jsonl`) and `docs/media` GIFs/MP4s: 56 files, ~127 MB (patterns in `.gitattributes`); the
plain git pack is < 1 MB. Needs `git-lfs` installed to clone. GitHub Free includes 10 GiB LFS storage and 10 GiB/month
bandwidth; keep the LFS budget at $0 so overage is blocked, not billed. A push still uploads the GIFs: hold until ch 6.

## Where things are written down

| file | contents | update when |
|---|---|---|
| [todo.md](todo.md) | task list by chapter (Now / Next / Later / Done); the dashboard reads it | a task starts, finishes or is added |
| [notes/results.md](notes/results.md) | every measured number, with its protocol | a run or eval finishes |
| [notes/findings.md](notes/findings.md) | what the results mean | a result changes the story |
| [notes/issues.md](notes/issues.md) | dated log of things that went wrong here | something breaks |
| [notes/lessons.md](notes/lessons.md) | **project-independent lessons** distilled from the issues; reusable in other projects | an issue teaches something general |
| [notes/changes.md](notes/changes.md) | changes to the kit's code and why | code changes |
| [notes/architecture.md](notes/architecture.md) | layout, modules, data flow, system + workflow diagrams, contracts | structure changes |
| [notes/environment.md](notes/environment.md) | hardware, venvs, capacity | setup changes |
| [docs/dashboard.md](docs/dashboard.md) | dashboard: start / stop / restart, data sources, troubleshooting | dashboard changes |
| [notes/demo-media.md](notes/demo-media.md) | the GIFs in `docs/media/` | media regenerated |
