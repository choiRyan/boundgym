# boundgym todo

Format (the dashboard parses it): sections `## Now`, `## Next`, `## Later`, `## Done`; one task per line as
`- [ ] (chN) text` or `- [x] (chN) text`. Move items between sections as they progress; keep Done as the record.

## Now
- [ ] (ch2) Generator check: `layout="free"` + `mirror()` added (frozen sets unchanged); diagnostic eval of base on `chapter2/levels_mirror` (paired) and `levels_free`, queued after coords (~3.5 h): is the goal misread about counting along the row, the last column, or stopping one short?
- [ ] (ch4) Coords confirm on `levels_rep/` (paired vs `chapter3/results_rep/base`), running

## Next
- [ ] (ch3) GRPO g5 = g4 config on the coords prompt (if the rep confirm holds): does RL add to the prompt fix, now that what's left is mostly timing? Paired vs coords base
- [ ] (ch4) Closed-loop eval (plan ahead, then time it live): model writes a route plan once (kept in context), then each tick gets position, t and which cells are active now / next tick, and answers one move (go or W). Same levels, paired vs open-loop base. Tests how much of the gap is tracking state over many moves (the heuristic says ~+30 pts possible at d5). Turns ×15 per level: use short/no-think turns

## Later
- [ ] (ch2) Bound-style pattern levels (opt-in generator family): hazards as phase groups with 1-tick active windows and spatial offsets: checkerboard "abab" (period 2), sweeps/waves (column or row k fires at t%P==k), diagonals; sections with different rhythms joined by safe cells (phase changes = waits there). Compiles to existing Hazards (one letter per phase group), so solver/verifier/render work unchanged. Questions: does the model find the rule (abab: enter on the beat, never W inside; parity invariant, checked: 0 hazard deaths in 5,000 random no-W walks) instead of tick-by-tick simulation? Does g4 transfer? Swap/pass-through moves are legal
- [ ] (ch4) Procedure prompt screen: spell out the wait-at-the-edge rule (shortest path; before each step check the cell at the new t; wait if active; detour if no gap) — low prior given the split result (strategy isn't the bottleneck), but cheap (~1.75 h)
- [ ] (ch3) Execution warm start: SFT on solver/heuristic traces written as explicit per-tick reasoning (cell read, t, hazard test), then GRPO; tests whether teaching "execution" beats RL alone
- [ ] (ch4) Step-time levers: FP8 KV cache (TRL patch), Liger fused loss for micro-batch > 1; rent an H100 / 2-GPU server mode only for long confirm runs
- [ ] (ch3) Shaped reward run (`--shaped`) if the strict reward stays flat
- [ ] (ch5) Look inside the model: linear probes for position and tick t during the model's reasoning (where does tracking break?)
- [ ] (ch5) Moonshot: weight edit (direction removal / steering) for the one-tick-early hazard timing error, then the 32k paired eval
- [ ] (ch6) Publish: README with `docs/media` GIFs (don't upload media anywhere before this)

## Done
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
