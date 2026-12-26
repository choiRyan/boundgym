# boundgym todo

Format (the dashboard parses it): sections `## Now`, `## Next`, `## Later`, `## Done`; one task per line as
`- [ ] (chN) text` or `- [x] (chN) text`. Move items between sections as they progress; keep Done as the record.

## Now
- [x] (ch3) g6 = g5 on d3–d5 levels, 50 steps: **n.s.** (d3 +2 [−5, +8], d5 −7 [−14, +1]); d5 hazard deaths → wall hits, longer answers. results.md "Ch 3 run g6"
- [x] (ch3) Why g6 d5 illegal moves rose: fewer waits, more sidesteps, dodges into walls / off the edge (results.md "Ch 3 run g6"). Feeds the shaped-reward run: penalise illegal moves separately from hazard deaths

- [ ] (ch3) Review compute PRs #1–#5 (`compute-wins/*`; numbers in results.md "Compute audit"; all five ran together in g8. #2 is a correctness fix, no solve-rate gain seen)

## Next
- [x] (ch4) Timing-aid screen `coords_timeline`: n.s. (d3 −2, d5 −1), but it removes the t−1 timing error; illegal moves and cut-offs rise to match (results.md)
- [x] (ch4) abab probe: at ceiling (coords 92%, timeline 95%, g6 91%), not informative
- [ ] (ch5) Harder abab probe: multi-section abab at bound d4–d6 (where abab killed most attempts), balanced wait / no-wait; re-run coords and coords_timeline on it
- [ ] (ch4) Route-check tool screen: give the model a `simulate(moves)` check it can call before answering (or closed loop with thinking on); targets the illegal + timing errors together, per the reshuffle finding

## Later
- [ ] (ch4) Closed loop with thinking-on turns (short budget, e.g. 1k): does per-turn reasoning make the model act on "next cell ACTIVE"? (thinking-off: ignores it ~75%)
- [ ] (ch2) Harder pattern variants: 2-tick windows, sections without a safe column between them
- [ ] (ch4) Procedure prompt screen: spell out the wait-at-the-edge rule (shortest path; before each step check the cell at the new t; wait if active; detour if no gap) — low prior given the split result (strategy isn't the bottleneck), but cheap (~1.75 h)
- [ ] (ch3) Execution warm start: SFT on solver/heuristic traces written as explicit per-tick reasoning (cell read, t, hazard test), then GRPO; tests whether teaching "execution" beats RL alone
- [ ] (ch4) Step-time levers: FP8 KV cache (TRL patch), Liger fused loss for micro-batch > 1; rent an H100 / 2-GPU server mode only for long confirm runs
- [ ] (ch5) Look inside the model: linear probes for position and tick t during the model's reasoning (where does tracking break?)
- [ ] (ch5) Moonshot: weight edit (direction removal / steering) for the one-tick-early hazard timing error, then the 32k paired eval
- [ ] (ch6) Publish: README with `docs/media` GIFs (don't upload media anywhere before this)

## Done
- [x] (ch3) g8 (g6 + `--is-mode token_truncate`, 50 steps): **n.s.** (d3 +1 [−8, +9], d5 −3 [−10, +6]); not promoted or extended. 46% less time per step than g6. results.md "Ch 3 run g8"
- [x] (ch3) g7 (g6 + `--shaping hazard_progress`): **dropped at checkpoint-5, no result** (2026-12-24). Same importance-weighting problem as g2–g6 (results.md "Compute audit"); don't resume
- [x] (ch5) abab timing probe set `chapter5/levels_abab` (60 levels; 0 or 1 wait balanced; one-tick shift always fatal)
- [x] (ch4) Closed-loop eval: ≈ its own plan (local 61 / 41% vs plan 66 / 40%; pos 65 / 37%); plays a move flagged ACTIVE ~75% of the time. Scratch-paper notes needed to keep its place (smoke). Plan instruction costs −6 to −10 vs coords
- [x] (ch2) Bound pattern eval (coords): 62% d3 / 20% d5 vs wait-at-edge 100%. abab kills most, on entry (wrong beat), never from waiting inside; riding a rightward wave nearly free
- [x] (ch4) Coords confirmed on fresh levels: rep d3 +24 [+13, +36], d5 +30 [+20, +40]. Coords is the reference prompt now
- [x] (ch2) Generator check + layout diagnostics: `layout="free"`, `mirror()`. Mirror n.s. (d3 +0, d5 +7 [−0, +15]); goal misread mostly gone when G is first in its row, moves to S; free layouts keep the (0, −1) offset. Counting from the left, not "one short", not the edge
- [x] (ch2) Bound-style pattern generator (`boundgym/patterns.py`: abab, sweeps, diagonal waves; safe columns between sections) + frozen `chapter2/levels_bound` d3/d5; wait-at-edge 100%
- [x] (ch4) Coords screen: **d3 +32 [+23, +40], d5 +28 [+18, +36]** (42 → 73%, 18 → 46%; above 14B). Stop-shorts 35 → 7 / 39 → 10, wall hits halve; hazard timing unchanged. Promoted
- [x] (ch1) Human-style baseline `wait_at_edge_moves` (no search): 72% d3 / 77% d5 / 64% d8, beats every LLM; LLMs do as well on its detour levels as on its easy ones, so the bottleneck is execution, not strategy
- [x] (ch4) Rollout speed vs budget (`chapter4/budget_curve.py`, counterfactual validated vs real 8k): caps below 16k save little (12k −7% tokens) and kill GRPO signal (8k: 42% mixed d3 vs 74%); generation cost tracks total tokens (r 0.98). Lever = throughput, not cap
- [x] (ch4) Scratchpad screen: n.s. (d3 +1 [−8, +9], d5 −4 [−11, +2]), no GRPO. Trace check: map misreads are the top error; stop-shorts are the goal read one column left (also in base and g4, ceiling +14–16); the timing off-by-one stays (traces starting at t=0)
- [x] (ch3) Write-up: `chapter3/WRITEUP.md`
- [x] (ch3) Replication on fresh levels: d3 +14 [+3, +24], d5 +6 [−2, +14]; pooled d3 +12.8 [+6.2, +19.2], d5 +9.0 [+3.2, +14.5]
- [x] (ch3) g4 eval at 32k: d3 54% (+12 [+4, +20]), d5 30% (+12 [+4, +20]) vs base, first significant gain
- [x] (ch3) g4 training: 100 steps at 16k, 2 pauses, gap to g2 −0.14 → +0.08
- [x] (ch3) g4 step-50 check (level-matched vs g2): gap closed −0.14 → −0.04, continue
- [x] (ch5) Failure taxonomy (`chapter5/failure_taxonomy.py`): no single dominant error; timing off-by-one is partial
- [x] (ch3) g3 (LR 5e-5): stopped at step 50 by the pre-set rule; reward collapsed 0.25 → 0.06 (LR too high)
- [x] (ch1) Environment verified: generator, exact solver, verifier, 18 tests
- [x] (ch1) "Before" curves: Qwen3 1.7B / 4B / 14B-AWQ, think, 32k
- [x] (ch1) Non-LLM baselines: oracle, naive, wait+run
- [x] (ch2) Think vs no-think, 8k vs 32k budget (4B)
- [x] (ch2) Prompt format: modulo vs timeline (n.s.; modulo stays the reference)
- [x] (ch2) Fix `parse_moves` stray-tag bug; rescore all results
- [x] (ch2) Demo media: timing.gif, failure_modes.gif, per-outcome GIFs
- [x] (ch3) GRPO pipeline: train_grpo.py, eval_ckpt.sh, compare.py; smoke test
- [x] (ch3) g1: d2–d4, 8k, masked truncation, 100 steps; eval n.s.
- [x] (ch4) Profile a training step (59% generation); vLLM memory share 0.55
- [x] (ch3) g2: unmasked truncation, 4 prompts/step, 100 steps; eval n.s., ~18% shorter
- [x] (ch3) Resume support (`--resume`, full checkpoints); g2 paused and resumed twice
- [x] (ch3) g2 extended to 200 steps; eval n.s.; group check (74% mixed)
- [x] (docs) Split progress log into `notes/`, add lessons.md, todo.md, dashboard
