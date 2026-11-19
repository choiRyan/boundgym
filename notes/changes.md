# Changes to the kit

Every change made to the code as delivered in the chapter 1 kit, and why.

- `boundgym/verify.py`: `parse_moves` no longer lets a stray `<moves>` in the reasoning swallow the final
  answer (block body may not contain `<moves>`). Regression test added to `tests/test_core.py`. **This changes
  the reward function.**
- **Restructure (2026-11-08):** `boundgym/`, `levels/`, `scripts/`, `tests/`, `pyproject.toml` moved from
  `chapter1/` to the root; venv rebuilt at root. Default `levels/` paths in scripts are now script-relative.
- `boundgym/render.py`: `render_prompt_timeline()` + `hazard_timeline()` (per-step list of active hazards
  instead of the modulo rule) and `PROMPTS = {"modulo", "timeline"}`. `render_prompt` output verified
  byte-identical to before. Test added.
- `scripts/eval_openai.py --prompt {modulo,timeline}`; rows record `prompt`.
- `boundgym/viz.py` + `scripts/make_demo.py` (new): GIF renderer and demo builder. `pillow` added as the
  `viz` extra (and to `dev`). Test added.
- `chapter3/train_grpo.py`: `--profile` (TRL phase timings → `runs/<run>/profile.jsonl`) and
  `--no-mask-truncated`. `--resume CKPT|latest` (refuses if training args differ from `args.json`; logs to
  `resumes.jsonl`). Checkpoints now save optimizer/scheduler/RNG by default (~0.5 GB extra);
  `--model-only-ckpt` restores the old behaviour. (The prof-* run dirs were deleted after their numbers were recorded here.)
- **Pre-publication cleanup (2026-11-14):** MIT `LICENSE` added (`license` in `pyproject.toml`). Local-machine details
  (other services on the machine, home-directory paths) removed from `notes/issues.md`, `notes/lessons.md` and
  `docs/dashboard.md`. README: name origin, 1- vs 4-attempt baseline note, "How this was built" section, ops tips
  moved out. Git history restarted as one commit so the removed details don't survive in GitHub history.
- **Verifiability audit (2026-11-14):** tests added: an independent time-expanded BFS (no `t % cycle` shortcut)
  confirms solvability and `optimal_moves` for every frozen level; frozen sets equal the generator's output; from d3
  no hazard-free shortest path survives; the verifier's format rules (last block, case, moves after `G`) are pinned.
  Found: on d2, 56/100 frozen levels have *some* static shortest path that survives (only the tie-broken naive path
  is guaranteed to die). README wording corrected; d2 is training-only, so the eval sets are unaffected.
  No train/eval duplicates at d3 (training seeds 0–1999 vs both eval sets, compared on layout alone). No code changes.
- `scripts/serve.sh` (new): safe server swap (kills `vllm serve`, waits for port, checks served model id).
- `scripts/rescore.py` (new): re-scores saved `results/*.jsonl` with the current verifier, in place. Changed rows
  keep `reason_before_rescore`.
- `scripts/eval_openai.py`:
  - `truncated` column (from `finish_reason == "length"`), split out of `bad_format`. Server errors count under `bad_fmt`.
    Replaces the old `format_ok` column. Each row now records `finish_reason`.
  - `--no-think` (sends `chat_template_kwargs: {enable_thinking: false}`).
  - `--timeout` (per-request seconds, default 600).
  - `--out` subdirectories used per condition: `results/` (think 8k, original), `results/nothink/`, `results/think32k/`.
- `scripts/dashboard.py` (new, 2026-11-11): stdlib-only local status page. Reads progress.md, todo.md, runs, results
  and nvidia-smi on each request; writes nothing.
- `chapter3/train_grpo.py`: `MetricsLog` callback writes one JSON line per logged step to `runs/<run>/metrics.jsonl`
  (from g4 on; for g1–g3 the dashboard parses the dict lines in `chapter3/<prefix>.log`).
- Docs: `progress.md` split into a hub + `notes/*.md`; `todo.md` and `notes/lessons.md` added (2026-11-11).
- `scripts/dashboard.py`: lifecycle flags `--background`, `--status`, `--stop`, `--restart` (pidfile `.dashboard.pid`,
  log `.dashboard.log`), plus a "What you're looking at" intro with a difficulty table. Documented in `docs/dashboard.md`.
- `scripts/dashboard.py`: third chart per run, "solved, of those that finished" = reward ÷ (1 − cut off), with a
  10-step ratio-of-sums line, a whole-run value in the summary, and an explainer entry. It separates finishing more
  (brevity) from solving better; g2 fell 0.72 → 0.56 while reward rose (2026-11-11).
- Runs: g3 stopped at step 50 (2026-11-12 03:10) by the pre-set rule; g4 = g2 setup at a 16k budget started 03:10
  (`--max-completion 16384`, so `vllm_max_model_length` = 17408).
- `chapter5/failure_taxonomy.py`: failure breakdown over saved evals (ch 5 step 1, 2026-11-12).
- dashboard explainer: shared level order, compare runs at matched steps (2026-11-12).
- dashboard: metrics.jsonl keeps the latest entry per step (a resume re-logs the redone steps) (2026-11-13).
- `chapter3/eval_rep.sh` + `levels_rep/` (d3, d5; 50 levels each, seeds 2,000,000+): replication eval on never-used levels; results in `chapter3/results_rep/` (2026-11-14).
- dashboard: replication table from `chapter3/results_rep/` (2026-11-14).
- Stopping point 2026-11-14: ch 3 initial validation done (g4 replicated); docs updated.
- `chapter3/WRITEUP.md`: one-page ch 3 story (2026-11-14).
- Git repo initialized (2026-11-14): .gitignore covers venvs, checkpoints, completions, logs; g1–g3 metrics.jsonl backfilled from logs.
- Git LFS (2026-11-14): eval results + docs/media moved via `git lfs migrate import --everything` (local history rewritten before any push); all 136 files verified byte-identical.
- README.md skeleton (stubs + points to make, for handwriting) with GIFs, a mermaid workflow diagram and figures from
  `scripts/make_readme_figures.py` (`docs/figures/eval_vs_base.svg`, `training_budget.svg`) plus a dashboard
  snapshot (`docs/figures/dashboard.png`, LFS). progress.md status trimmed to current; dashboard explainer no longer
  says the budget is 8k (2026-11-14).
- Demo media: even frame timing (viz.evenly_timed; side_by_side/stack no longer take the max duration), WebM + MP4 for every animation, *.webm in LFS (2026-11-14).
- **Scratchpad screen (2026-11-17):** `boundgym/render.py`: `render_prompt_scratchpad()` = the modulo prompt plus a
  required per-tick trace and a final `<trace>` block; `PROMPTS["scratchpad"]`. `render_prompt` and `SYSTEM_PROMPT`
  untouched. Test added (30 pass). `scripts/serve.sh`: `VLLM_MEM` env var for the vLLM memory share (default 0.85,
  unchanged). `chapter4/trace_check.py` (new): first point where the final trace diverges from the real simulation
  (t / move / pos / map cell / hazard verdict; trace length mismatch reported separately).
- **Coords screen (2026-11-19):** `boundgym/render.py`: `cell_positions()` + `render_prompt_coords()` = the modulo
  prompt with an explicit (row, col) list of S, G, walls and hazard cells inserted after the map; `PROMPTS["coords"]`.
  Test added (31 pass). `chapter5/failure_taxonomy.py`: "stopped short" readout (end − goal offsets, one-R
  counterfactual), replacing the ad-hoc check from the scratchpad trace work. `.gitattributes`: chapter4 results in LFS.
  `render_prompt_spaced()` / `PROMPTS["spaced"]`: the same prompt with a space between map cells (one token per
  cell); test added (32 pass). Ready for the next screen, not run yet.
- **Generator layout check (ch 2, 2026-11-19):** `generate(..., layout="free")` (S and G anywhere, min Manhattan
  W − 1; walls/hazards may use edge columns), opt-in; the default `lr` path is byte-identical (frozen sets re-verified
  by the existing test). `generate.mirror(level)`: left-right mirror. `scripts/make_levels.py --layout free` /
  `--mirror SRC`. Diagnostic sets `chapter2/levels_mirror/` (mirror of levels/ d3, d5, first 50) and
  `chapter2/levels_free/` (seeds 3,000,000+); tested (optimal confirmed, reproducible, mirrored plans work).
  `chapter2/eval_layout.sh`. `failure_taxonomy.py`: `--levels DIR`; stop-short counterfactual is now one extra
  move in any direction (37 pass).
- `chapter4/budget_curve.py` (2026-11-19): solve rate / mean tokens / solves per M tokens / mixed-group share vs a
  token cap, counterfactual from saved 32k evals; validates against the real ch 1 think-8k run.
- `solve.wait_at_edge_moves()` (2026-11-19): human-style baseline (shortest path + wait at the edge, no detours);
  column `edge` in `scripts/baselines.py`; test added (38 pass).
- `boundgym/patterns.py` (2026-11-19): `generate_bound()` bound-style pattern levels (abab / sweep_r / sweep_l /
  diag sections, one-tick windows, safe columns between). `make_levels.py --bound`; `chapter2/levels_bound/` d3, d5
  (seeds 4,000,000+); tests (41 pass). `chapter4/closed_loop.py`: plan-then-play eval (`--info pos|local`).
- `train_grpo.py --prompt` / `make_records(prompt=)` (default modulo; resume refuses a prompt change; old args.json
  without the key count as modulo). `eval_ckpt.sh`: `PROMPT=coords`. `chapter3/queue_g5.sh` (2026-11-19).
- 2026-11-19: `PROMPTS["coords_timeline"]` (coords + per-step schedule; test). `generate_bound(..., naive_must_die=)`;
  `make_levels.py --kinds --allow-naive`; `chapter5/levels_abab/d2.jsonl` (60 single-section abab levels; test).
  `chapter4/closed_check.py` (did closed-loop play use the feedback). 43 tests pass.
