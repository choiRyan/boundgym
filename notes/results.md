# Results

All measured numbers, newest chapter last. Each table says its protocol (samples, budget, levels).

All: Qwen3 family, 50 frozen levels per set, 1 sample, temperature 0.6. Rescored with fixed parser.

## Model size (think, 32k budget): the ch 1 "before" curve

| set | 1.7B | 4B | 14B-AWQ |
|---|---|---|---|
| d1 | 68% (6.8k tok) | 90% (6.1k) | 94% (4.7k) |
| d2 | 34% (9.4k) | 78% (7.5k) | 80% (6.4k) |
| d3 | 14% (13.6k) | 44% (10.6k) | 68% (8.5k) |
| d5 | 2% (16.7k) | 22% (12.5k) | 36% (10.2k) |
| d8 | 0% (23.7k) | 4%* (15.1k) | 10% (14.2k) |

Failure mix (think, 32k):
- 1.7B: truncation grows with difficulty (2% → 58% at d8) plus real format misses (8–24%, mostly answer in a code block without `<moves>`).
- 4B / 14B: ~0 truncation or format issues below d8. Failures are hazard deaths (4B 42%, 14B 32% at d5; ~50% at d8 for both) and illegal moves.

\* 4/50 at d8 were 600 s client timeouts (fixed since: `--timeout`). True d8 may be 1–2 pts higher.

## Thinking mode and budget (Qwen3-4B)

| set | no-think, 8k | think, 8k | think, 32k |
|---|---|---|---|
| d1 | 14% (1.5k tok) | 88% (5.8k) | 90% (6.1k) |
| d2 | 6% (1.5k) | 62% (6.8k) | 78% (7.5k) |
| d3 | 2% (1.7k) | 18% (7.7k) | 44% (10.6k) |
| d5 | 0% (2.0k) | 4% (8.1k) | 22% (12.5k) |
| d8 | 0% (1.5k) | 0% (8.2k) | 4% (15.1k) |

Think-8k truncation: 6% d1, 30% d2, 60% d3, 84% d5, 100% d8. No-think also 0% at d4, d6, d7.

## Prompt format: modulo rule vs per-step timeline (Qwen3-4B, think 32k), ch 2

| set | modulo | timeline | paired flips (timeline-only / modulo-only) |
|---|---|---|---|
| d1 | 90% (6.1k tok) | 92% (5.8k) | 4 / 3 |
| d2 | 78% (7.5k) | 84% (7.4k) | 7 / 4 |
| d3 | 44% (10.6k) | 54% (9.7k) | 14 / 9 |
| d5 | 22% (12.5k) | 20% (15.0k) | 7 / 8 |
| d8 | 4% (15.1k) | 4% (19.4k) | 2 / 2 |

Pooled over all sets: 34 vs 26 flips, sign test p ≈ 0.37, so **not significant**.
At d5/d8 timeline costs more tokens and truncates more (10% / 18%). At d8, hazard deaths drop (25 → 14),
but illegal moves (13 → 18) and truncation take their place.

## Ch 3 GRPO smoke test (2026-11-08)

Qwen3-4B + LoRA r=32 (all linear), lr 1e-5, DAPO loss, beta 0, truncated completions masked, 2 prompts x 8
generations per step, d2–d4 training seeds, 8k budget, sampling temp 0.6 / top_p 0.95 / top_k 20 (same as eval).

| step | reward | groups with no signal | cut off at 8k | mean length | step time |
|---|---|---|---|---|---|
| 1 | 0.31 | 0% | 62% | 7.6k | 4.5 min |
| 2 | 0.13 | 50% | 38% | 7.4k | 4.6 min |
| 3 | 0.31 | 50% | 50% | 7.4k | 4.4 min |

Peak GPU 25.6 / 32 GB (vLLM at 0.45, sleep mode). About 435 tokens/s end to end, so 100 steps ≈ 8 h.
About half the rollout compute goes to cut-off completions that get masked: the main ch 4 target.

## Ch 3 run g1: training curve (2026-11-08/09)

Same config as the smoke test, 100 steps, 7.4 h (266 s/step). 10-step windows:

| steps | reward | groups with no signal | cut off at 8k | entropy |
|---|---|---|---|---|
| 1–10 | 0.32 | 40% | 59% | 0.074 |
| 11–20 | 0.23 | 50% | 71% | 0.051 |
| 21–30 | 0.20 | 65% | 74% | 0.051 |
| 31–40 | 0.24 | 40% | 58% | 0.079 |
| 41–50 | 0.23 | 40% | 67% | 0.060 |
| 51–60 | 0.23 | 40% | 58% | 0.075 |
| 61–70 | 0.19 | 35% | 61% | 0.070 |
| 71–80 | 0.42 | 25% | 41% | 0.108 |
| 81–90 | 0.37 | 20% | 51% | 0.086 |
| 91–100 | 0.24 | 25% | 66% | 0.062 |

No clear trend. With 2 prompts/step, the windowed reward mostly reflects which levels were drawn.
Truncation stays ~60%, so most rollout compute is masked out. Only the paired eval decides whether g1 helped.

## Ch 3 run g1: paired eval (d3 + d5, 50 levels x 4 samples, 32k)

| set | base | g1 ckpt-100 | diff | 95% CI (paired bootstrap) | pass@4 base → g1 | tokens base → g1 |
|---|---|---|---|---|---|---|
| d3 | 42% | 48% | +6% | [−2%, +15%] | 80% → 86% | 10.9k → 10.4k |
| d5 | 18% | 20% | +2% | [−5%, +8%] | 44% → 62% | 14.3k → 13.8k |

**Not significant.** The direction is positive and successful completions are ~8% shorter, but both CIs include 0.
The base model's 4-sample numbers (42% / 18%) agree with the earlier single-sample run (44% / 22%), so the protocol is consistent.
The d5 pass@4 jump (44 → 62%) is suggestive but has no paired test, so don't lean on it.

## Ch 3 run g2: unmasked truncation, 4 prompts/step (2026-11-09 to 11)

Config: like g1 (d2–d4, 8k, strict 0/1 reward, LR 1e-5, LoRA r=32), but vLLM 0.55, 4 prompts × 8 per step, and
**cut-off completions kept in the loss as reward 0** (`--no-mask-truncated`). Peak GPU 31.0 GB at vLLM 0.55, near
the limit, so do not raise it. ~6.8–7 min/step. Trained to step 100, then extended to 200 by resuming.

**Interruptions (resume support added for this):** paused at step 25 (2026-11-09 18:32, GPU lent out). That
checkpoint was model-only (the old default), so resuming restarted Adam's moments and the 5-step warmup; data order
and step count carried over. One aborted resume (19:00–19:07, before step 26 finished, nothing lost). Resumed
~23:00, confirmed at 26/100. The step-100 checkpoint was a full save, so extending to 200
(`--max-steps 200 --resume checkpoint-100`, from 2026-11-10 21:47) was exact; confirmed at 101/200.
tqdm's ETA right after a resume is wrong because it averages over the skipped steps.

Training curve, 20-step windows (reward / clipped ratio / mean length / zero-variance groups):

| steps | reward | clipped | mean len | zero-std |
|---|---|---|---|---|
| 1–20 | 0.32 | 0.56 | 7438 | 0.29 |
| 21–40 | 0.29 | 0.55 | 7492 | 0.30 |
| 41–60 | 0.36 | 0.45 | 7240 | 0.29 |
| 61–80 | 0.30 | 0.47 | 7278 | 0.24 |
| 81–100 | 0.32 | 0.45 | 7084 | 0.26 |
| 101–120 | 0.37 | 0.40 | 7044 | 0.29 |
| 121–140 | 0.33 | 0.42 | 7118 | 0.28 |
| 141–160 | 0.37 | 0.42 | 7027 | 0.24 |
| 161–180 | 0.38 | 0.38 | 6855 | 0.21 |
| 181–200 | 0.38 | 0.32 | 6683 | 0.25 |

Training reward rises ~0.32 → ~0.37 over steps 101–200 while clipping falls ~0.56 → 0.32. g1 had 38% zero-std
groups and 0.27 mean reward; g2 (1–100) had 28% and 0.32.

## Ch 3 run g2: paired evals (d3 + d5, 50 levels × 4 samples, 32k)

| set | base | g1@100 | g2@100 | g2@200 | g2@100 − base | g2@200 − base | g2@200 − g2@100 |
|---|---|---|---|---|---|---|---|
| d3 | 42% | 48% | 42% | 38% | +0 [−10, +10] | −4 [−13, +4] | −4 [−14, +6] |
| d5 | 18% | 20% | 21% | 18% | +2 [−4, +10] | −1 [−9, +8] | −3 [−10, +4] |

**Checkpoint vs checkpoint (computed 2026-11-11 by the dashboard's pairwise table):** g2@200 − g1@100 on d3 =
**−10 [−19, −2]**, the only comparison so far whose CI excludes 0. g2@100 − g1@100: d3 −6 [−16, +3], d5 +1 [−6, +9].
g2@200 − g1@100 d5: −2 [−10, +6]. With 12 comparisons in play, one borderline hit is expected by chance, so this is
a lead (g2's brevity pressure may cost some d3 accuracy) rather than an established result. Re-test with more levels if it matters.

Mean tokens (d3 / d5): base 10933 / 14270, g1 10412 / 13844, g2@100 8839 / 11902, g2@200 8744 / 11322.
pass@4 base → g2@100 → g2@200: d3 78 → 78 → 84%, d5 56 → 56 → 46% (mixed, noise-level). g2@100 vs g1:
d3 −6 [−16, +3], d5 +1 [−6, +8]. Evals took ~1.3 h instead of ~3 h because completions are shorter.

**Reading:** the training-reward rise came from fewer 8k cut-offs (a truncated completion always scores 0), not
from better solving. At 32k the base model rarely truncates anyway, so the gain shows up only as ~20% fewer tokens.

**Group check** (`runs/g2-…/completions/*.parquet`, 800 groups of 8): 74% mixed (these give signal), 23% all-fail,
3% all-pass; about the same in steps 1–100 and 101–200. A lack of learning signal is not the bottleneck, and filtering
to "sometimes solved" levels could recover at most ~25% of groups.

## Ch 3 run g3: LR 5e-5, stopped at step 50 (2026-11-11/12)

Config: g2 with LR 5e-5 (was 1e-5). 8k budget, 4 levels × 8 tries per step, cut-offs scored 0, from base.
Started 2026-11-11 20:57, ~7 min/step, stopped 2026-11-12 03:10 after checkpoint-50 (full, resumable) by the
step-50 rule fixed beforehand (stop if solved-of-finished over steps 31–50 is > 0.05 below steps 1–20).

| steps | reward | cut off | solved of finished | mean length | entropy |
|---|---|---|---|---|---|
| 1–10 | 0.31 | 64% | 0.86 | 7656 | 0.171 |
| 11–20 | 0.19 | 72% | 0.68 | 7863 | 0.196 |
| 21–30 | 0.09 | 87% | 0.69 | 8088 | 0.211 |
| 31–40 | 0.06 | 92% | 0.69 | 8112 | 0.215 |
| 41–50 | 0.06 | 89% | 0.57 | 8131 | 0.222 |

**Correction (2026-11-12 11:45): the rule was confounded by level order.** All runs train on the *same levels
in the same order* (`ds.shuffle(seed=0)` and trainer seed 0; verified by hashing prompts: g2 = g3 = g4 at every
step), and the mix varies (steps 21–27: 18% d2 vs 38% in 1–10). Level-matched against g2 (LR 1e-5, near base
early on), g3's solved-of-finished barely moved: +0.06 (steps 1–20) → −0.04 (31–50). What *is* real is the
collapse: on the same levels, g3's reward was 0.30 below g2's over steps 31–50 (cut off 90% vs 46%). So stopping
g3 was right, but for the collapse, not for the rule's metric.

| steps | g2 reward / cut / solved-of-finished | g3 | g4 (16k) |
|---|---|---|---|
| 1–10 | 0.34 / 58% / 0.81 | 0.31 / 64% / 0.86 | 0.55 / 12% / 0.63 |
| 11–20 | 0.29 / 54% / 0.64 | 0.19 / 72% / 0.68 | 0.45 / 16% / 0.54 |
| 21–27 | 0.20 / 63% / 0.54 | 0.08 / 87% / 0.62 | 0.37 / 17% / 0.44 |
| 31–40 | 0.36 / 48% / 0.69 | 0.06 / 92% / 0.69 | |
| 41–50 | 0.35 / 45% / 0.64 | 0.06 / 89% / 0.57 | |

Original rule reading: solved-of-finished 0.78 (1–20) vs 0.62 (31–50) → stop. Reward collapsed rather than drifting, so
by the rule g4 uses LR 1e-5. Reading: at 5e-5 the policy moved toward longer, higher-entropy output, which at an
8k cap means more cut-offs and less reward. Not evaluated at 32k (a collapsed policy; checkpoint-50 is kept if
needed).

## Ch 3 run g4: 16k budget (started 2026-11-12 03:10)

Config: g2 (LR 1e-5, 4 levels × 8 tries, cut-offs scored 0, from base) with `--max-completion 16384`.
Steps 1–2: reward 0.59 / 0.72, cut off 12.5% / 9.4%, mean length 9669 / 8641, step time 1022 / 971 s.
Peak GPU memory 28.0 GB (g3 at 8k: 29.6 GB), so a 16k training pass fits.
Paused 2026-11-12 11:34 at step 27 (GPU lent out); resume from full checkpoint-25. Its fall over steps 1–27
(solved-of-finished 0.63 → 0.54 → 0.44) tracks g2's on the same levels (0.81 → 0.64 → 0.54): level order, not
evidence against g4. Resumed 2026-11-13 00:45 from checkpoint-25 (first logged step 26, verified); paused again
10:56 at step 59 (GPU lent out). checkpoint-50 is the latest; steps 51–59 will be redone.

Step-50 check, level-matched against g2 (same levels at every step; g2 is 8k, so only the *change* in the gap
means anything):

| steps | g2 reward / cut / solved-of-finished | g4 | g4 − g2 (solved-of-finished) |
|---|---|---|---|
| 1–10 | 0.34 / 58% / 0.81 | 0.55 / 12% / 0.63 | −0.18 |
| 11–20 | 0.29 / 54% / 0.64 | 0.45 / 16% / 0.54 | −0.10 |
| 21–30 | 0.22 / 62% / 0.59 | 0.44 / 11% / 0.50 | −0.09 |
| 31–40 | 0.36 / 48% / 0.69 | 0.56 / 13% / 0.64 | −0.05 |
| 41–50 | 0.35 / 45% / 0.64 | 0.53 / 13% / 0.61 | −0.03 |
| 51–59 | 0.34 / 47% / 0.65 | 0.55 / 12% / 0.62 | −0.03 |

Gap −0.14 (steps 1–20) → −0.04 (31–50): g4 gains ~0.10 on g2 on the same levels, about twice the noise of a
20-step difference. Its cut-off share is flat at 11–16%, so g4's finished pool isn't shifting much. First run with
a training-side sign of better solving rather than finishing more. Caveats: g2 is a moving, different-budget
reference; the 32k eval of checkpoint-50 is the real check. Decision: continue g4.

Resumed 2026-11-13 19:37 from checkpoint-50 (first step 51, verified; peak GPU 29.2 GB). **Finished 2026-11-14
~09:45**, 100/100 steps, ~14.3 h of training in total. A `CUDA Error: invalid argument at cumem_allocator.cpp`
appears at process exit (vLLM sleep-mode allocator teardown), after `final/` was saved: harmless.

Whole run, 20-step windows, level-matched vs g2 (reward / cut off / solved-of-finished / mean tokens):

| steps | g2 (8k) | g4 (16k) | gap (solved-of-finished) |
|---|---|---|---|
| 1–20 | 0.32 / 56% / 0.72 / 7438 | 0.50 / 14% / 0.58 / 9998 | −0.14 |
| 21–40 | 0.29 / 55% / 0.65 / 7492 | 0.50 / 12% / 0.57 / 9801 | −0.08 |
| 41–60 | 0.36 / 45% / 0.65 / 7240 | 0.52 / 15% / 0.61 / 9766 | −0.04 |
| 61–80 | 0.30 / 47% / 0.57 / 7278 | 0.57 / 12% / 0.65 / 9597 | +0.08 |
| 81–100 | 0.32 / 45% / 0.58 / 7084 | 0.58 / 11% / 0.65 / 9530 | +0.08 |

The gap swung +0.22 over the run. g4's reward rose 0.50 → 0.58 with the cut-off share flat (14% → 11%) and
length down only ~5%: unlike g2, the gain is in solving, not finishing.

## Ch 3 run g4: paired eval (d3 + d5, 50 levels × 4 samples, 32k, 2026-11-14 09:56–11:33)

| vs | d3 | d5 |
|---|---|---|
| base (42% / 18%) | **54%, +12 [+4, +20]** | **30%, +12 [+4, +20]** |
| g1@100 | +6 [−2, +13] | +10 [+2, +19] |
| g2@100 | +12 [+4, +20] | +10 [+1, +18] |
| g2@200 | +16 [+7, +25] | +12 [+3, +22] |

Mean tokens 10,506 (d3) / 13,166 (d5) vs base 10,933 / 14,270: 4–8% shorter, so not a brevity effect.
pass@4: 88% / 66%. **First checkpoint significantly better than base, on both sets**, including d5, which is
harder than anything it trained on (d2–d4). Both lower bounds are +4 and the two sets agree, so this survives the
multiple-comparisons caveat that applied to the earlier lone d3 hit; still, a replication on fresh held-out
levels would make it solid.

Where the gain came from (`chapter5/failure_taxonomy.py`, counts out of 200):

| set | outcome | base | g4@100 |
|---|---|---|---|
| d3 | goal | 83 | 107 |
| d3 | illegal move (wall) | 31 | 15 |
| d3 | hazard death | 49 | 41 |
| d3 | stopped short | 35 | 35 |
| d5 | goal | 37 | 61 |
| d5 | illegal move (wall) | 53 | 43 |
| d5 | hazard death | 61 | 57 |
| d5 | stopped short | 39 | 32 |

Mostly fewer wall bumps (position tracking), then fewer hazard deaths. The one-tick-early timing lean remains
(d3: off at t−1 in 95% of hazard deaths vs 80% chance), so it's still an open target (scratchpad / ch 5).
(Also: at 16k, solved-of-finished is lower than at 8k on the same levels, the selection
effect: harder attempts now finish.)

## Ch 5 (early): what kind of mistakes? (failure taxonomy, 2026-11-12)

Script: `chapter5/failure_taxonomy.py` over the saved 32k evals (50 levels × 4 samples per set). Purpose: decide
whether a weight edit (direction removal / steering, cf. "weight-space programming") has a single systematic
error to target. Base Qwen3-4B:

| set | goal | hazard death | illegal move | stopped short | cut off |
|---|---|---|---|---|---|
| d3 | 42% | 24% | 16% | 18% | 1% |
| d5 | 18% | 30% | 26% | 20% | 5% |

- **Illegal moves are ~95% walking into a wall, mid-plan** (only 3–6% within the first 3 moves for base). So the
  model loses track of where it is while executing its own plan, rather than misreading the start. (A check
  "would the row/col-swapped move have been legal" gave 80–93%, but walls are sparse, so that has no useful
  chance baseline; not evidence of axis confusion.)
- **Hazard deaths lean toward one-tick-early timing.** The hazard was off one tick before the death in 77–93% of
  deaths vs 63–81% expected by chance for those hazards, higher than chance in all 8 sets (base d5: 82% vs 70%;
  base d3: 82% vs 78%). Read as a partial off-by-one (checking the hazard at the pre-move time, or miscounting
  ticks), explaining very roughly 20–40% of hazard deaths. 40–70 deaths per set, so each figure is ±~6 pts, and
  the sets share levels, so the 8 are not independent.
- Training (g1, g2) didn't change the outcome mix much. One shift: among hazard deaths, base had never waited
  in 72–76%, g2@200 in only 41–49%. So training taught it to use W more, but not when to.

Verdict: **no single dominant error.** Failures split across hazard timing, position tracking and plans that stop
short. The timing off-by-one is the only candidate with a specific mechanism; a weight edit aimed at it could at
best fix part of ~25–35% of attempts. Position tracking is the "missing ability" case where the weight-space post
itself reports no gain.

## Ch 3 run g4: replication on fresh levels (2026-11-14 11:59–15:35)

`chapter3/eval_rep.sh` on `levels_rep/` (50 new d3 and d5 levels, seeds 2,000,000+, generated after g4 was
chosen; never used for training, selection or any earlier eval). Same protocol: 4 samples, 32k, paired.

| set | base | g4@100 | diff [95% CI] | pass@4 base → g4 | mean tokens base → g4 |
|---|---|---|---|---|---|
| d3 | 40% | 53% | **+14 [+3, +24]** | 80% → 88% | 11,969 → 10,783 |
| d5 | 23% | 29% | +6 [−2, +14] n.s. | 58% → 70% | 13,228 → 13,323 |

Pooled with the original sets (100 levels per difficulty, all paired by level):
**d3 +12.8 [+6.2, +19.2], d5 +9.0 [+3.2, +14.5].**

Reading: d3 replicates almost exactly (+12 → +14). The d5 gain is smaller on fresh levels (+12 → +6), so the
original +12 was partly luck; the pooled +9 is the better estimate, and it still excludes 0. Base scored about the
same on the fresh sets (40% / 23% vs 42% / 18%), so the new levels are comparable.

## Ch 4: per-tick scratchpad screen, base 4B, no training (started 2026-11-17)

Prompt variant `scratchpad` (`boundgym/render.py`): the modulo prompt plus a required per-tick trace, one line per
move, `t=<new t> <move> (<row>,<col>) <cell>: <explicit hazard test at the new t>`, and a final `<trace>` block
before `<moves>`. Targets the timing off-by-one and the position-tracking errors from the taxonomy above.
Protocol = the ch 3 base eval, so it pairs with `chapter3/results/base`: original `levels/` d3 + d5, 50 levels × 4
samples, 32k, temp 0.6, think on. vLLM at util 0.80 (desktop in use); KV cache 120k tokens, same as at 0.85.
Output `chapter4/results/scratchpad/`.

**Decision rule (set before the full run):** promote to "GRPO with the scratchpad" if the paired 95% CI vs base
excludes 0 on d3 or d5 (positive), and the cut-off rate stays within 5 pts of base (d3 1%, d5 5%). A significantly
negative result drops the idea. Anything else is n.s.: report it, don't train on it.

Smoke (5 d3 levels × 1, not part of the result): 2/5 solved, 0 cut off, 0 bad format, mean 6.5k tokens (base d3
10.9k). 5/5 wrote a final `<trace>`. Traces already show map-reading errors (wrong hazard letter at a cell, goal
one column off), so trace accuracy against `simulate()` is a useful second readout.

**Result (full run 21:42–23:26, 1 h 44 min): n.s., so no GRPO with the scratchpad** (rule above).

| set | base | scratchpad | diff [95% CI] | pass@4 | cut off | mean tokens base → scratchpad |
|---|---|---|---|---|---|---|
| d3 | 42% | 42% | +1 [−8, +9] | 82% | 2% | 10,933 → 10,223 |
| d5 | 18% | 14% | −4 [−11, +2] | 36% | 4% | 14,270 → 14,011 |

The format was followed (0 bad format, 399/400 final traces). Only 38–50% of attempts wrote trace lines while
thinking (mean ~8 lines when they did), so mostly the trace was written after planning, as a summary.

**Trace check** (`chapter4/trace_check.py`: first line where the final trace disagrees with the real simulation):

| first divergence | d3 | d5 | reading |
|---|---|---|---|
| consistent | 75 | 23 | (71 / 22 of these solved) |
| no divergence, but trace length ≠ moves | 6 | 6 | |
| map cell misread (right position, wrong character) | 60 | 67 | see below |
| walked into a wall, not flagged | 23 | 23 | |
| move / t / pos (bookkeeping) | 31 | 71 | t: 10 / 25, pos: 9 / 23 |
| hazard verdict wrong at the right cell and tick | 2 | 1 | the modulo test itself is rarely wrong |

Only the first divergence is counted, so later columns are conditional on the earlier checks passing. **The timing
off-by-one is still there:** every `t` divergence (10 / 25) is the trace starting at t=0 for the first move (written
t = real t − 1 throughout), i.e. checking hazards at the pre-move time; 13 of the 25 on d5 died on a hazard. The
taxonomy on the scratchpad runs agrees: hazard deaths off at t−1 in 93% (d3, chance 77%) and 80% (d5, chance 64%),
as enriched as base (82% vs 78%, 82% vs 70%).

Map misreads: **G written one column left of the real goal** in 31 / 33 cases (d3 / d5; offset (0, −1) in 30 / 29,
(0, −2) in 0 / 4), which almost always ends in stopping short. The rest: a hazard written on a '.' cell (14 / 22) or '.'
written on a hazard cell (13 / 11), the source of most hazard deaths with a misread.

**The "stopped short" category is a goal-column misread, in every model.** The goal is in the last column of every
level (all 100), the start in column 0. Ending positions of stopped-short attempts (final position − goal):

| run | d3 | d5 |
|---|---|---|
| base | (0, −1) in 35 / 35 | (0, −1) 30, (0, −2) 4 of 39 |
| scratchpad | (0, −1) in 33 / 37 | (0, −1) 30, (0, −2) 7 of 46 |

Counterfactual: appending one `R` to the stopped-short attempts. Base d3 42% → 58% (+33 attempts), d5 18% → 32% (+27).
Scratchpad 42 → 56%, 14 → 28%. **g4 still has it**: stopped short 35 / 32, one-R-fixable 28 / 25 of 200, so
GRPO didn't fix it (g4's gain came from walls and hazards). Ceiling ~+14–16 pts if the misread were fixed and nothing else changed (a counterfactual, not a measured gain; compare g4's measured +12).

## Ch 3 run g5: g4 config on the coords prompt (pre-registered 2026-11-19)

One change from g4: `--prompt coords` (the training prompts gain the (row, col) cell list). Same seeds and level
order (d2–d4, 2,000 per difficulty, seed 0+), 4 levels × 8 tries, 16k, LR 1e-5, LoRA r 32, vLLM 0.55, cut-offs
scored 0, 100 steps, full checkpoints every 25 (resumable). ~14 h of training; the GPU is fully used (g4 peaked at
28–29 GB). Queued after the closed-loop / pattern evals.

Signal check before the run (from the coords evals, 16k counterfactual): chance a group of 8 is mixed ≈ 65% (d3),
76% (d5) vs base 69% / 39%. d3 groups start to saturate (14 of 50 levels solved 4/4), d2 more so; d4 should sit
between. If g5 is n.s., the first follow-up is d3–d5 training levels, not more steps.

**Decision rule:** eval checkpoint-100 with `PROMPT=coords chapter3/eval_ckpt.sh` (d3 + d5, 50 × 4, 32k), paired
against `chapter4/results/coords`. Promote if the 95% CI excludes 0 (positive) on d3 or d5 → confirm on
`levels_rep/` vs `chapter4/results_rep/coords`. Mechanism readout: hazard deaths and their t−1 enrichment (the
error coords leaves). Also report g5 vs g4 + coords would be the obvious extra; it isn't needed for the decision.

Started 2026-11-19 14:46 (`chapter3/queue_g5.sh`, after the eval queue); peak so far 27.9 GB. Step 1 (15:05,
~18 min/step; same levels as g4's step 1): reward 0.84 (g4 0.59), clipped 6% (g4 12.5%), **half the groups all
one result (`frac_reward_zero_std` 0.5; g4 0.0)**. The saturation predicted above: on d2–d4 the coords prompt
already solves most groups, so the effective batch is about halved. Kept as pre-registered (one step is noise); it
strengthens the case for d3–d5 levels in the follow-up. Watch `frac_reward_zero_std` over steps 1–25.

**Paused at step 8 (user needed the GPU), 2026-11-19 ~17:20.** No checkpoint yet (first at step 25), so the 8 steps
(~2.5 h) are lost; restart from scratch: `chapter3/queue_g5.sh ""`, then re-launch `chapter4/queue_after_g5.sh <pid>`.
Step time is 15–20 min (mean ~18): generation+scoring 7–11 min, logprobs ~4, loss ~2. **100 steps ≈ 30 h, not the
~14 h estimated before** (that figure was wrong). Before restarting, consider: `--save-steps 5` so a pause costs
<2 h; fewer steps (50 ≈ 15 h) with the decision rule unchanged; or the d3–d5 levels now, since half the groups were
saturated at step 1 anyway.

## Ch 3 run g6: g5 on d3–d5 levels, 50 steps (pre-registered 2026-11-19)

Replaces g5 (stopped at step 8 with no checkpoint; the user agreed to all three changes). Changes from g5:
`--difficulties 3,4,5` (g5 step 1 had half the groups saturated on d2–d4), `--max-steps 50` (~15 h at ~18
min/step; the LR is constant after a 5-step warmup, so this only shortens the run), `--save-steps 5` (a pause costs
< 2 h; 10 × 768 MB). Everything else as g5: coords prompt, training seeds 0+ (eval sets are 1M+ / 2M+, so no overlap
even though d5 is now trained on), 4 levels × 8 tries, 16k, LR 1e-5, LoRA r 32, cut-offs scored 0.

Expected: steps somewhat slower than g5 (d5 completions are longer, more get cut off); `frac_reward_zero_std` well
below g5's 0.5 (coords d5 groups were ~76% mixed in the 16k counterfactual).

**Decision rule** (same as g5, on checkpoint-50): `PROMPT=coords chapter3/eval_ckpt.sh` on d3 + d5, 50 × 4, 32k,
paired against `chapter4/results/coords`. Promote if the 95% CI excludes 0 (positive) on d3 or d5 → confirm on
`levels_rep/` vs `chapter4/results_rep/coords`. Mechanism readout: hazard deaths and their t−1 enrichment. A d5 gain
with d3 flat is still a promote (d5 is trained on now, but on different seeds).

Then, same script: the abab probe (base coords, base coords_timeline, g6) and the coords_timeline screen on d3/d5,
both as pre-registered earlier.

Started 2026-11-19 18:48 (`chapter3/run_g6.sh`); peak 28.2 GB. Step 1 (19:11, ~23 min including startup): reward
0.59, clipped 16% (g5 6%), mean length 11.7k, **`frac_reward_zero_std` 0.25 (g5 0.5)**: twice the share of groups
that give signal, as intended, at the cost of more cut-offs (the d5 completions run long).
Steps 1–10 (checkpoint-10 at 22:17; **20.7 min/step → training ends ~12:05 on 11-20**, evals ~3 h after): reward
0.62 → 0.38 (5-step means), cut-offs 15% → 28%, mean length 10.8k → 12.4k. Not a stop signal: g4 did the same
(steps 1–5 / 6–10 / 11–15: reward 0.59 / 0.51 / 0.41, cut-offs 9 / 15 / 23%) and recovered by steps 16–20 (0.49, 9%),
and g5 started the same way (0.82 → 0.67, 6 → 23%). Each step is only 4 levels, so it's noisy. Watch: if cut-offs
are still ≥ 25% over steps 16–25, length growth (not learning) is eating the reward; note it for the readout.
Checkpoint-25 (03:24), 5-step means of reward / cut-offs / zero-std share: 1–5 0.62 / 15% / 0.20; 6–10 0.38 / 28% /
0.25; 11–15 0.43 / 31% / 0.10; 16–20 0.55 / 17% / 0.10; 21–25 0.53 / 24% / 0.10. Cut-offs over 16–25 average 20.5%,
under the 25% watch line: the g4-like dip and recovery. Groups with signal hold at ~90% (g5 step 1: 50%).

Training ended 11:50 (50 steps, 20.7 min/step). **Result (checkpoint-50 vs `chapter4/results/coords`, paired, 50 × 4):
d3 73 → 74% (+2 [−5, +8]), d5 46 → 39% (−7 [−14, +1]). Not promoted** (neither CI excludes 0 on the positive side).
Failure mix on d5 (coords → g6, of 200): hazard 65 → 51, illegal move 27 → 45, cut off 6 → 15, stopped short 10 → 11;
mean tokens 13.2k → 15.2k. d3 is unchanged in every category. So training moved d5 deaths from hazards to walls /
off-map and made answers longer, a reshuffle, not a gain. With g1–g4 (modulo prompt) all n.s. or worse, 50 steps of
GRPO at this scale doesn't beat a better prompt: five runs, no promote.

**Why d5 illegal moves rose (27 → 45; `chapter5/failure_taxonomy.py` + a per-plan count):** spread over 27 of 50
levels, not a few bad ones. g6 waits less and sidesteps more: per plan, W 0.76 → 0.44, U+D 5.44 → 6.09 (d3: W 0.43 →
0.32, U+D 4.63 → 4.82). New kinds of illegal move: 10 off the grid (coords: 0), half of them R from column 9, the goal
column, on the wrong row (overshooting G's column), the rest off the top/bottom edge; 18% start from a hazard cell
(coords 7%), i.e. dodging out of a hazard into a wall. Reading: training taught "dodge instead of wait", which cuts
hazard deaths (65 → 51) but the dodges aren't checked against walls and edges. A binary reward can't separate the two.

The user then asked to pause after training; the g6 eval finished (13:48) and the rest of the script (abab probe,
coords_timeline screen) did not run. `chapter3/run_g6.sh` now skips finished parts: re-running it does only those.

## Ch 3 run g7: g6 + hazard-only shaped reward (pre-registered 2026-11-20)

Why: g6's d5 failures moved from hazards to walls / off-grid, with fewer waits (likely mechanism, from an n.s. run:
"dodge instead of wait"). The strict reward scores a wall hit, a hazard death and a near miss all 0.

**Reward chosen offline** (`chapter3/shaping_replay.py` on g6's 1,600 training rollouts, no GPU). Candidates, and
mean partial credit by ending (hazard / illegal / stopped short), groups with signal, corr(reward, waits) within
hazard deaths:
- binary: 0 / 0 / 0; 82%; n/a
- (a) existing `--shaped`, 0.2 × progress for any failure: 0.084 / 0.085 / 0.179; 90%; +0.09. **Rejected:** pays wall
  hits like hazard deaths and stopping short most, i.e. rewards g6's failure.
- (b) `hazard_progress`, 0.2 × progress for hazard deaths only: 0.084 / 0 / 0; 90%; +0.09. **Chosen.**
- (c) 0.2 × min(1, ticks survived / optimal) for hazard deaths only: 0.116 / 0 / 0; 90%; 0.00. Also passes; (b) pays
  for moving toward G rather than for surviving, and reuses the existing progress measure.
Neither adds much signal (82 → 90% of groups): the change is the ranking among failures (walls below hazard deaths).
Note 23% of g6's rollouts are unparsed (cut off at 16k) and get 0 under every variant.

**Run:** `chapter3/run_g7.sh` = g6 exactly (coords, d3–d5, seeds 0+, same data order, 50 steps, save every 5) plus
`--shaping hazard_progress`. ~17 h + ~1 h eval.

**Decision rules:**
1. Promote (as before): checkpoint-50 vs `chapter4/results/coords`, paired 50 × 4 on d3 + d5; CI excludes 0 → confirm
   on `levels_rep/`.
2. **Mechanism (primary readout), g7 vs g6 on the same eval:** d5 illegal moves (g6 45/200, coords 27) and waits per
   d5 plan (g6 0.44, coords 0.76). Mechanism confirmed if d5 illegal ≤ 30/200 **and** hazard deaths ≤ 60 (g6 51,
   coords 65). Illegal ≥ 40 → shaping didn't change behaviour.
3. **Kill rule at checkpoint-25:** `chapter3/rollout_mix.py chapter3/runs/g7-... 16-25`. g6 over steps 16–25:
   illegal/parsed 0.086, W/plan 0.37. Stop the run (save ~8 h) if illegal/parsed ≥ 0.086 **and** W/plan ≤ 0.37:
   neither mechanism moved. (Same levels in the same order as g6, so the comparison is paired by level.)

Started 2026-11-20 19:54. **Paused at checkpoint-5 (21:34) at the user's request** (GPU needed). Steps 1–5: reward
0.49 / 0.56 / 0.78 / 0.67 / 0.54 (includes partial credit, so not directly comparable to g6), cut-offs 9–25%,
zero-std groups 0–25%. Resume: `chapter3/run_g7.sh --resume latest > chapter3/g7.log 2>&1 &` (from step 5; the
kill check at checkpoint-25 needs re-arming: `chapter3/rollout_mix.py chapter3/runs/g7-... 16-25`).

**Dropped 2026-12-24 (user decision), don't resume.** Not by the kill rule above: the run never reached checkpoint-25.
Reason: the importance-weighting problem in "Compute audit" below. No conclusion about `hazard_progress` shaping.

## Ch 4: map-reading screen, explicit coordinates, base 4B, no training (started 2026-11-19)

Prompt variant `coords` (`boundgym/render.py`): the modulo prompt, unchanged, plus one block after the map listing
S, G, the walls and each hazard letter's cells as `(row,col)`, built from the `Level` (not from the map text). One
variable only: no scratchpad, no spaced grid. Targets the goal-at-col−1 misread and hazards placed on the wrong
cell (trace check above). Map widths are 7 (d3) and 9 (d5), so the `c % 10` column header never wraps; that's not
the cause. Same protocol as the scratchpad screen (pairs with `chapter3/results/base`), vLLM util 0.80.
Output `chapter4/results/coords/`. Mechanism readout: `chapter5/failure_taxonomy.py` "stopped short" line
(end − goal offsets and the one-R counterfactual; base: (0, −1) in 35 / 35 d3, 30 / 39 d5; one R solves 33 / 27).

**Decision rule (set before the full run):**
- Primary: the paired 95% CI vs base excludes 0 (positive) on d3 or d5, and the cut-off rate stays within 5 pts of
  base. "Promote" = confirm on `levels_rep/` (d3 + d5, same protocol vs `chapter3/results_rep/base`), and if that
  holds, make `coords` the prompt for the next GRPO run.
- Mechanism: (0, −1) stop-shorts should fall well below base (35 / 30). If the solve rate rises but they don't fall,
  the gain came from somewhere else; report it that way. If they fall but solves don't rise, the misread was
  fixed but those attempts fail elsewhere (also a result).
- Significantly negative: drop. Otherwise n.s.: report, then screen the spaced grid next.

Smoke (5 d3 levels × 1, not part of the result): 5/5 solved, 0 bad format, mean 7.1k tokens (scratchpad smoke 2/5,
base d3 mean 10.9k). Too small to read. Full run started 2026-11-19 02:50.

**Result (full run 02:51–04:19, 1 h 28 min): significant on both sets, promoted** (rule above → confirm on
`levels_rep/`, running).

| set | base | coords | diff [95% CI] | pass@4 | cut off | mean tokens base → coords |
|---|---|---|---|---|---|---|
| d3 | 42% | **73%** | **+32 [+23, +40]** | 98% | 0% | 10,933 → 9,901 |
| d5 | 18% | **46%** | **+28 [+18, +36]** | 86% | 3% | 14,270 → 13,160 |

For scale: g4 (100 GRPO steps) +12 / +12; 14B-AWQ 68% / 36%. One prompt block lifts the 4B above the 14B.
Levels never solved in 4 tries: d3 10 → 1, d5 28 → 7. Per level: d3 35 better / 5 worse, d5 32 / 4.

Where the gain comes from (outcome counts of 200, base → coords):

| outcome | d3 | d5 |
|---|---|---|
| solved | 83 → 146 | 37 → 92 |
| stopped short | 35 → **7** | 39 → **10** |
| walked into a wall | 31 → 17 | 53 → 27 |
| hazard death | 49 → 30 | 61 → 65 |
| cut off | 2 → 0 | 10 → 6 |

Mechanism check passed: (0, −1) stop-shorts 35 → 5 (d3), 30 → 6 (d5). The gain is about twice the stop-short
ceiling (+14–16) because wall collisions also halve: the coordinate list fixes map reading in general, not
only the goal column. Hazard timing doesn't improve: hazard deaths stay enriched for "off at t−1" (83% vs 71%
chance d3, 77% vs 66% d5), and d5 hazard deaths don't fall (attempts that used to stop short or hit a wall now get
further and some die on a hazard). Timing is now the largest remaining error.

**Replication on fresh levels (`levels_rep/`, 04:20–05:54), paired vs `chapter3/results_rep/base`: holds.**

| set | base | coords | diff [95% CI] | pass@4 | stop-shorts base → coords |
|---|---|---|---|---|---|
| rep d3 | 40% | 64% | **+24 [+13, +36]** | 88% | 35 → 8 |
| rep d5 | 23% | 53% | **+30 [+20, +40]** | 92% | 40 → 15 |

Across both sets: +24 to +32 pts on d3, +28 to +30 on d5. **Coords becomes the reference prompt from here on**
(older results stay on modulo, which remains the baseline they pair with).

## Ch 2 generator check: layout diagnostics, base 4B (pre-registered 2026-11-19)

Every frozen level has S in column 0 and G in the last column (by design: `generate.py` "start on the left edge,
goal on the right edge"). The generator now has an opt-in `layout="free"` (S and G anywhere, Manhattan distance
≥ W − 1, walls/hazards may use the edge columns); the default path is unchanged (all frozen sets regenerate
byte-identically, tested). Two diagnostic sets, base model, the original modulo prompt, same protocol as ch 3 base
(50 levels × 4, 32k, temp 0.6, think):
- `chapter2/levels_mirror/` d3 + d5: the same 50 levels as `levels/`, mirrored left-right (S in the last column,
  G in column 0). Same optimal lengths and schedules, so it **pairs by level with `chapter3/results/base`**.
- `chapter2/levels_free/` d3 + d5: 50 new levels each, layout free, seeds 3,000,000+ (optimal 10.1 / 12.9 moves vs
  10.9 / 13.9 for lr; G in the last column in 7 / 15 of 50). Not paired; compare rates and error shapes.

Readout: solve rate (mirror: paired diff vs base), and the stop-short offsets (end − goal) with the one-extra-move
counterfactual (`failure_taxonomy.py --levels <set>`). (That counterfactual now tries any direction, not just R;
base unchanged at 33 / 27, scratchpad d3 28 → 29.)

**What would tell the hypotheses apart (written before the runs):**
- *Counting along a dense row from the left* (G's column is miscounted because the runs of `...` before it are
  multi-cell tokens): in the mirror, G is the first cell after the row label, so goal stop-shorts should mostly
  disappear. The misread may move to S (now last in its row): look for illegal first moves and odd starts.
- *Stopping one move short in general* (a planning/length error, not reading): mirror stop-shorts stay at a
  similar rate, now at (0, +1) (one short, towards the start).
- *Edge/last-column specific*: free-layout stop-shorts (G mostly not in the last column) would drop; if they stay
  at ~15% of attempts with a one-cell offset towards S, the edge isn't the cause.
These are diagnostics; nothing gets promoted. Output `chapter2/results/{mirror,free}/`.

**Results (mirror 05:54–07:58, free 07:58–09:43):**

| set | solve | paired vs base | stopped short (base) | end − goal | illegal moves (base) |
|---|---|---|---|---|---|
| mirror d3 | 42% | +0 [−9, +9] | 17 (35) | (0, +1) 4, rest scattered | 44 (31) |
| mirror d5 | 26% | +7 [−0, +15] | 9 (39) | (0, +1) 4, rest scattered | 66 (53) |
| free d3 | 56% | (unpaired; base lr 42%) | 11 | (0, −1) 3, mixed | 38 |
| free d5 | 24% | (unpaired; base lr 18%) | 13 | **(0, −1) 10** | 57 |

Reading against the hypotheses written beforehand:
- **"Stopping one move short in general": rejected.** In the mirror, stop-shorts fall by half (d3) to three
  quarters (d5), and only 4 per set end one cell short towards the start.
- **"Counting along a dense row from the left": supported.** With G as the first cell after the row label, the
  goal misread mostly goes away. As predicted, the misread moves to the start, now last in its row:
  first-move-off-the-map / illegal first move 0 / 0 in base vs 1 / 2 (d3) and 5 / 7 (d5) in the mirror. Wall
  collisions rise (d5 off-grid 20% of illegal moves vs 2% in base), so the mirror isn't easier overall: net n.s.
- **"Edge / last column specific": not supported.** In free layouts (G in the last column in only 7 / 15 of 50
  levels), the stop-shorts that remain on d5 still end one column left of G (10 of 13). The offset is about
  reading position from the left, not about the edge.
Consistent with the coords result: an explicit coordinate list removes the counting step entirely.

## Ch 4: closed-loop eval, plan then play turn by turn (pre-registered 2026-11-19)

`chapter4/closed_loop.py`. Turn 0: the coords prompt plus "plan your whole route now as <moves>"; thinking on,
32k. Then one turn per tick: the model is told t and its (row, col) and answers `<move>X</move>`, thinking off,
256 tokens; earlier turns stay in context. Two information levels:
- `pos`: tick and position only. The model still has to work out hazards itself, but no longer tracks state
  over the whole route.
- `local`: also what each of the 5 moves would land on and whether that cell is active at t+1, i.e. what a
  human sees on screen. That leaves only "follow the plan, wait if blocked, re-route if needed".
Each attempt's plan is also scored open-loop (`plan_success`), so closed vs plan is paired **within the same
sample**; the plan alone should match the coords open-loop result (73 / 46%) as a sanity check.

Expectations, written down before the runs: if state tracking over many moves is a large share of what's left,
`pos` > plan clearly. `local` should approach the wait-at-edge heuristic (72 / 77%) or beat it: the model has
the plan, so it can detour, which the heuristic can't. If `local` ≈ plan, the model doesn't use the feedback.
Diagnostic only: this changes the task (the open-loop benchmark stays the reference).

Smoke 1 (3 d3 levels per mode, not a result): the harness works, but 2 of 6 episodes had a correct plan and then
drifted off it turn by turn (plan `U U R U W R…`, played `U R U R L…`). With thinking off, the model loses its
place in its own plan. **Design change before any full run:** each turn now shows the "scratch paper" (the plan,
the moves played so far and the planned next move; `--no-notes` turns it off). That's the human setup too:
you plan on paper, then execute it while watching.

Smoke 2 (with notes, 5 d3 levels per mode): play followed the plan exactly in 10 / 10 episodes (pos 5/5 solved,
local 4/5). The one failure is the interesting case: the plan's `W` landed on a hazard at t=7. The local
message said that cell was ACTIVE, and the model waited anyway. The full runs measure how often the
feedback changes a move. Queued after the layout runs (`chapter4/queue_closed_bound.sh`: closed local, closed pos,
then base + coords prompt on `chapter2/levels_bound`).

**Results (local 09:43–11:05, pos 11:05–12:37): closed-loop play doesn't help; the model executes its plan and
mostly ignores the feedback.**

| run | d3 closed | d3 plan (same samples) | d5 closed | d5 plan |
|---|---|---|---|---|
| local (told what each move lands on) | 61% | 66% | 41% | 40% |
| pos (tick + position only) | 65% | 66% | 37% | 36% |
| coords open-loop (reference) | 73% | | 46% | |

`chapter4/closed_check.py` (local): when the planned next move was deadly and the message said so ("ACTIVE at
t=…" / wall), the model **played it anyway in 73 / 97 (d3) and 102 / 137 (d5) cases**; it deviated and survived
24 / 34 times. It also deviated from safe planned moves 30 / 35 times. Net: 7 / 13 bad plans rescued, 18 / 10
good plans broken. With position only it's a pure plan follower (1 deviation per set).

Paired vs coords open-loop: closed local d3 −12 [−22, −2], d5 −5 [−14, +4]. The plans alone are also a bit
worse than plain coords: −6 / −6 (local run, n.s.), −7 [−15, −0] / −10 [−18, −2] (pos run). The "plan, then play
turn by turn" instruction costs a few points by itself.

Reading: with thinking off on the turns, the 4B treats its plan as fixed and doesn't act on "the next cell is
active". So the human trick (plan ahead, then time it live) needs per-turn reasoning the model doesn't do
by default. Thinking-on turns would test that, at ~1k+ tokens × ~15 turns per level. Logged as a later idea; it
doesn't change the open-loop benchmark.

## Ch 4: rollout speed, solve rate vs token budget (counterfactual from saved evals, 2026-11-19)

`chapter4/budget_curve.py`: an attempt that finished within B tokens ends the same way under a cap of B; longer
ones would be cut off (reward 0). **Validated** against the real think-8k run (ch 1, separate samples): counterfactual
8k from think32k vs real 8k: d1 86 / 88%, d2 60 / 62%, d3 18 / 18%, d5 4 / 4%, d8 0 / 0%.

ch 3 base and g4, 50 levels × 4 (mixed = share of levels whose 4 samples are neither all solved nor all failed,
the levels that give GRPO a gradient):

| set, model | cap | solve | mean tokens | solves / M tokens | mixed levels |
|---|---|---|---|---|---|
| d3 base | 8k | 16.5% | 7.8k | 21 | 42% |
| | 12k | 36.5% | 9.7k | 38 | 72% |
| | 16k | 40.0% | 10.5k | 38 | 74% |
| | 32k | 41.5% | 10.9k | 38 | 76% |
| d5 base | 8k | 5.5% | 8.1k | 7 | 16% |
| | 12k | 12.5% | 11.0k | 11 | 34% |
| | 16k | 15.5% | 12.8k | 12 | 42% |
| | 32k | 18.5% | 14.3k | 13 | 44% |
| d3 g4 | 8k / 12k / 16k / 32k | 26.5 / 45.0 / 53.5 / 53.5% | 7.6 / 9.3 / 10.0 / 10.5k | 35 / 48 / 53 / 51 | 60 / 74 / 76 / 76% |
| d5 g4 | 8k / 12k / 16k / 32k | 4.0 / 24.0 / 28.5 / 30.5% | 8.1 / 10.7 / 12.1 / 13.2k | 5 / 22 / 24 / 23 | 14 / 56 / 60 / 62% |

Cost model check (g4's own 100 training steps, 32 completions/step): vLLM generation time vs total tokens per step,
r = 0.98 (fit ≈ 2.4 s per 1k tokens); vs the longest completion only r = 0.51 (92% of steps contain a clipped 16k
completion anyway). So mean tokens is the right cost unit for generation here, not the batch tail.

Reading:
- **Capping below the current 16k buys little.** 12k saves ~7% of generation tokens (d3 base 10.5k → 9.7k) and
  loses solves (40 → 36.5%). Below 12k the GRPO signal collapses: at 8k only 42% of d3 levels (16% of d5) are
  mixed vs 74% at 16k. **That is the budget part of why g1/g2 (8k) didn't move and g4 (16k) did** (consistent
  with g2's group check, 74% mixed during training on d2–d4).
- Efficiency (solves per token) is flat from 12k to 32k for base: tokens spent past 12k are mostly on attempts that
  finish anyway, not on long failures. Most solved attempts come in at 8–12k.
- g4 solves nothing beyond 16k (its training cap); its gain is solves per token (d3 38 → 51/M), not fewer tokens.
- So the rollout lever is throughput (tokens/s: FP8 KV cache, concurrency), not the budget. Shorter thinking
  would have to come from training (a length penalty), which is a different experiment.

## Ch 2: bound-style pattern levels (built 2026-11-19; eval pending)

`boundgym/patterns.py`, `generate_bound(d, seed)` (own scale 1..6): sections of fully covered hazard fields, each
in one rhythm: abab checkerboard (period 2), a wave sweeping right or left one column per tick, or a diagonal
wave, with a gap when the period exceeds the width. Every cell is active for exactly one tick per period. Sections
are separated by one safe column (to wait in and change beat); S in column 0, G in the last column. Same
(period, phase) = one letter, so the solver, verifier and prompts are unchanged. Frozen set
`chapter2/levels_bound/` d3 (11×6-ish, 2 sections, ~4 letters, optimal 10.4) and d5 (~17×7, 3 sections, ~7.5
letters, optimal 16.4), seeds 4,000,000+.

| set | oracle | naive | wait+run | wait-at-edge |
|---|---|---|---|---|
| bound d3 | 100% | 0% | 32% | **100%** |
| bound d5 | 100% | 0% | 6% | **100%** |

With one-tick active windows a 2-cell look-ahead always finds a safe step or a safe wait, so the heuristic solves
every level (the solver needs < 1 wait per level on average). These levels don't test planning depth. They test
whether the model can read a rhythm (e.g. abab: enter on the beat, never wait inside; a wait between two
opposite-phase abab sections is a beat change, as in d3 seed 0). Harder variants (longer active windows, sections
without a safe column between them) are left for later.

**Eval: base 4B + coords prompt (12:37–14:46), 50 levels × 4, 32k:**

| set | solve | pass@4 | hazard | stopped short | cut off | wait-at-edge |
|---|---|---|---|---|---|---|
| bound d3 | 62% | 92% | 30% | 7% | 1% | 100% |
| bound d5 | 20% | 48% | 56% | 16% | 7% | 100% |

Hazard deaths by the pattern of the section they happen in (deaths / sections of that kind in the set):

| pattern | d3 | d5 |
|---|---|---|
| abab (period 2) | 33 / 35 | 55 / 49 |
| diagonal wave | 13 / 26 | 25 / 39 |
| wave moving left (towards you) | 11 / 18 | 26 / 40 |
| wave moving right (ride behind it) | 2 / 21 | 5 / 22 |

**abab, the easiest rule for a human, kills most.** Its deaths are almost all on entry (28 / 33, 44 / 55: first
cell of the field), almost never after waiting inside (0). So the model doesn't break the "never wait inside" rule.
It steps in on the wrong beat. With period 2, the known timing off-by-one (checking the hazard at the pre-move t)
is fatal every time, so **abab entry is a clean probe for that one error** (a target for ch 5 probes / steering).
Riding behind a rightward wave is nearly free (2 / 21).

## Ch 5 prep: abab timing probe set (built 2026-11-19)

`chapter5/levels_abab/d2.jsonl`: 60 single-section abab levels (4–5 × 6, `generate_bound(2, seed, kinds=("abab",),
naive_must_die=False)`, seeds 5,000,000+). Optimal plans need 0 waits (34 levels) or exactly 1 (26), so no fixed
habit solves it, and **shifting the optimal plan by one tick dies on 60 / 60**. The only thing it measures is
whether the model enters on the right beat. That's the t−1 off-by-one in isolation, the error that survives coords
(bound eval: abab deaths are on entry). Use: a cheap eval for timing fixes (a prompt or g5), and the
contrastive set for ch 5 probes/steering (right-beat vs wrong-beat entries on the same levels).

## Ch 4: timing-aid screen, coords + schedule (pre-registered 2026-11-19; runs after g5)

Prompt `coords_timeline`: the coords prompt plus a per-step schedule (which hazard letters are active at each
t = 1..max_moves, "t = moves made so far, i.e. after your move"); modulo lines kept, so it only adds. The ch 2
timeline screen was n.s. on the dense-map prompt, when map misreads dominated. With coords, timing is the
main error. Protocol = coords (d3 + d5, 50 × 4, 32k), paired vs `chapter4/results/coords`, plus the abab probe set
(60 × 4) vs coords on it. Rule: promote if the paired CI excludes 0 on d3 or d5 → levels_rep confirm. Mechanism:
hazard deaths and their t−1 enrichment fall; abab-probe solve rate rises.

**Result (2026-11-20, run after g6): n.s. on solve rate, but the timing mechanism moved.**
- Solve: d3 73 → 71% (−2 [−10, +6]), d5 46 → 46% (−1 [−10, +10]); tokens +6% (d3) / +12% (d5). Not promoted.
- **Hazard timing fixed:** hazard deaths d3 30 → 26, d5 65 → 48; the t−1 enrichment is gone (hazard off at t−1 among
  deaths: d3 83% vs chance 71% → 77% vs 77%; d5 77% vs 66% → 65% vs 66%). The off-by-one error the coords prompt
  left is what the schedule removes.
- **Paid for elsewhere:** illegal moves d3 17 → 25, d5 27 → 36; d5 cut-offs 6 → 17 (longer prompt, longer answers).
  Net zero, the same reshuffle as g6 (hazard deaths down, wall hits up). Two independent interventions now show it:
  fixing one error type frees attempts that then fail on walls / the budget.
- **abab probe (60 × 4): at ceiling, not informative.** Base coords 92%, coords_timeline 95% (+3 [−2, +8]), g6 91%
  (−0 [−5, +4]). By level type (base coords / timeline / g6): no wait needed 98 / 99 / 96%, one wait needed 84 / 88 / 85%.
  The probe is one d2 abab section; the d3/d5 bound levels (multi-section) are where abab killed most attempts, so a
  harder probe is needed for timing work.

## Ch 4 (early): where a g1 training step goes (profile, 2026-11-09)

g1 config (vLLM 0.45, 2 prompts x 8, 8k budget), 3 steps, ~255 s/step:

| phase | time | share |
|---|---|---|
| vLLM generation (16 x ~7.4k tokens) | ~150 s | ~59% |
| backward + optimizer + vLLM sleep/wake (not timed by TRL; remainder) | ~66 s | ~26% |
| log-prob pass for importance sampling | ~19 s | ~8% |
| loss forward passes | ~19 s | ~7% |
| weight sync, reward | <1 s | 0% |

vLLM at 0.45 = 7.56 GB weights + 6.06 GB KV = **44k tokens of KV, max ~4.8 concurrent sequences** at 9.2k.
So generation runs in waves of ~5 at ~790 tok/s. GPU util reads 97% but the work is memory-bound decoding.

Second profile, vLLM 0.60 + 4 prompts/step (32 completions): KV 75k tokens (~8 at once), generation
~1,065 tok/s (+35%), ~446 s/step = **~14 s/completion vs ~16 (−12%)**, but **peak GPU 31.4 / 31.4 GB**, no headroom.
Conclusion: more vLLM memory is a modest gain capped by the card. The bigger waste is that 50–65% of rollouts
hit 8k and g1 masked them, so most generation taught nothing.

## Ch 4 (early): where a g4 step goes (16k budget, profile over 59 steps, 2026-11-13)

~990 s/step. vLLM generation 449 s (~45%); per-token logprob passes 216 s; loss/backward 109 s (+ remaining
`_prepare_inputs` overhead). So at 16k the training side (32 micro-batches of up to 17k tokens, batch size 1,
gradient checkpointing) is ~40% of the step, not a footnote: the "59% generation" figure was g1 at 8k.
Levers on that side: fused/chunked loss (Liger) to allow micro-batches > 1. On the generation side: FP8 KV cache
(needs a TRL patch; sleep mode is already on, peak 28 of 31.8 GB leaves little room to raise the vLLM share).

## Non-LLM baselines (frozen sets)

oracle 100% everywhere; naive 63% d1, 0% after; wait+run 57% d1, 22% d2, 18% d3, 5% d5, 2% d8; random 0%.

**Wait-at-the-edge (human-style heuristic, added 2026-11-19, `solve.wait_at_edge_moves`):** follow a walls-only
shortest path; step onto the next cell only if it's safe on arrival and a next step from it is safe one tick
later; otherwise wait (or sidestep if standing still is unsafe). No search, no deliberate detours.

| set | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | rep d3 | rep d5 |
|---|---|---|---|---|---|---|---|---|---|---|
| wait-at-edge | 97% | 92% | 72% | 74% | 77% | 63% | 64% | 64% | 78% | 86% |

For scale (32k, think): 4B base 42 / 18% (d3 / d5), g4 54 / 30%, 14B-AWQ 68 / 36%. **A no-search heuristic beats
every model we ran, by a wide margin at d5+.** When it solves a level it's optimal (median moves / optimal = 1.00).
Its failures are stalls, not the move limit (lifting the limit ×3 adds ≤ 4 pts): bars that fire on every tick you
could reach them, which need a detour (e.g. a 2-cell period-2 bar active on odd t: crossing it at full speed
always lands on the second cell at an odd t). Variants (scratch): looking 2–5 cells ahead instead of 2 is the same
or worse (more waiting); no sidestep −4 to −22 pts.

LLM solve rate split by whether the heuristic solves the level (first 50 levels, ch 3 protocol):

| run | d3: heuristic solves (38 lv) | d3: needs detour (12 lv) | d5: heuristic solves (38) | d5: needs detour (12) |
|---|---|---|---|---|
| 4B base | 41% | 44% | 20% | 12% |
| 4B g4 | 54% | 52% | 28% | 38% |
| 4B scratchpad | 41% | 44% | 15% | 12% |
| 14B-AWQ (1 sample) | 71% | 58% | 32% | 50% |

**The models don't find the detour levels harder** (small n on that side: 12 levels). What separates LLM wins from
losses isn't the planning depth the level needs. With the map-misread and tick off-by-one results, this points to
execution (reading the grid, counting ticks) as the bottleneck, not strategy.

## Ch 3 run g8: g6 with per-token importance weighting (pre-registered 2026-12-24)

g6 exactly (coords, d3–d5, same levels in the same order, 50 steps, LR 1e-5, 16k) with one change to the algorithm:
`--is-mode token_truncate` instead of `sequence_mask` ("Compute audit" below). It also runs the speed changes (trimmed
padding, zero-advantage skip), which change gradients only by bf16 rounding. Binary reward, no shaping (g7 dropped).
Runs from the `g8-baseline` branch / `boundgym-g8` worktree: `chapter3/run_g8.sh`.

**Rules, fixed before launch:**
1. **Weighting check, step 1:** mean `importance_sampling_ratio` within 0.9–1.1 (g6 median 0.006). Otherwise stop.
2. **Collapse stop at steps 20 and 30** (automatic, `chapter3/collapse_check.py`, 10-step means vs g6 on the same
   levels): stop if reward is ≥ 0.15 lower, or ≥ 0.10 lower with entropy ≥ 0.02 higher. This catches g3 vs g2 at both.
   If it fires, the follow-up is a lower LR, not more steps.
3. **Promote** as for g6: checkpoint-50 vs `chapter4/results/coords`, paired, d3 + d5, 50 × 4, 32k; the 95% CI excludes 0
   on the positive side on either set → confirm on `levels_rep/`.
4. n.s. → the weighting alone wasn't what held GRPO back at this scale; no extension beyond 50 steps to chase it.

The scripts were run on `main` + PRs #1–#5; `run_g8.sh` needs those PRs' flags, so it won't run on `main` until they merge.

**Result (2026-12-25): n.s., not promoted, not extended (rule 4).** Trained 2026-12-24 21:17 → 12-25 06:13, evals done 07:46.
Paired vs `chapter4/results/coords`, 50 levels × 4, 32k:

| Set | coords | g8 checkpoint-50 | diff [95% CI] | cut off | hazard | illegal | mean tokens (coords → g8) |
|---|---|---|---|---|---|---|---|
| d3 | 73% | 74% | +1 [−8, +9] | 0% | 15% | 9% | 9,901 → 9,843 |
| d5 | 46% | 44% | −3 [−10, +6] | 5% | 28% | 18% | 13,160 → 13,078 |

- Rule 1 passed: step-1 mean weight 1.00. Over the run: mean 1.00, max ~2.9 (cap 3); g6 median 0.006.
- Rule 2 passed. Steps 11–20: reward 0.553 vs g6 0.491, entropy 0.155 vs 0.151. Steps 21–30: 0.534 vs 0.541, 0.159 vs 0.153.
- Mean gradient norm 0.035 vs g6 0.0016 (~20×). Adam largely normalises gradient scale, so this isn't a 20× larger update.
- Training reward over the last 10 steps: 0.61 vs g6 0.57 on the same levels, cut-offs 13% vs 19%. It didn't carry over to the
  32k eval. 4 levels per step, one run each, so not evidence of a gain.
- **Reading:** correct weighting wasn't enough in 50 steps. The CIs still allow effects up to about ±9 points, so this rules
  out a large gain, not a small one. PR #2 stands as a correctness fix, not a proven win.
- **Speed (same prompt and levels as g6):** 636 vs 1,188 s/step (−46%), 8.9 vs 17.0 h for 50 steps. Completions were also ~6%
  shorter, so not all of it is the code. 240 of 1,600 micro-batches skipped (zero advantage).
- A `cumem_allocator` CUDA error is logged at trainer shutdown, after the final save; exit 0, checkpoint evaluated fine.

## Compute audit (2026-12-24)

Sources: g1–g7 metrics/profiles, vLLM logs, notes. Fixes are PRs #1–#5 (`compute-wins/*`), not merged yet.

- **Padding (PR #1):** every micro-batch ran at the batch's longest completion (g4: mean 9.7k, width 16.1k). g4's step-1
  completions replayed: loss + backward 95 s trimmed vs ~570 s padded (extrapolated from 4 rows). Gradients equally
  close to fp32 (cos 0.986 / 0.958 trimmed, 0.984 / 0.962 padded). Est. ~450 of g4's 1,017 s/step.
- **Importance weighting (PR #2):** TRL's default `sequence_mask` gave a median mean-weight of 0.010 (g4) / 0.006 (g6);
  the top completion of 32 carried ~68% / 66% of the step's weight. g7 has the same setting. Effect on solve rate untested.
- **Lost to pauses (PR #3):** g4 3.1 h of 31.4 h, g5 ~2.5 h.
- **Serving screen, no win** (base 4B, coords, d5, 10 levels × 4, 32k, one run each): bf16 768 s; `fp8_per_token_head`
  KV 767 s (cache 132k → 250k tokens, but only the slower Triton backend supports it); n-gram speculation 810 s; plain
  `fp8` KV fails to start (FlashInfer doesn't detect the card).
- CPU and RAM were not bottlenecks: tests, dataset build (8 s) and reward scoring are negligible.
