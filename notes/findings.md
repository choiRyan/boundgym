# Findings

What the results mean, and the implications drawn from them.

- **The 8k budget was the main thing holding back the first run.** At think-8k, truncation was 60% at d3 and
  100% at d8. Median *successful* completion for 4B: ~9k tok (d3), ~10k (d5), ~17k (d8).
- **With budget removed, failures are real timing errors.** Hazard deaths dominate at d5+ for both 4B and
  14B. Scale helps (14B: 68% at d3 vs 44%) but doesn't fix timing at d8 (10%).
- **Bigger is also cheaper per answer.** 14B uses fewer tokens than 4B at every difficulty and solves more.
  1.7B uses the most and still runs out of budget. Relevant to ch 4: tokens spent mostly reflect struggling, not care.
- **Thinking is essential.** No-think fails at map reading (walls / off-map ~50%) and can't time hazards.
- **1.7B has a format problem on top of the skill gap.** It often gives the right kind of answer outside the
  tags. If 1.7B is a ch 3 candidate, expect early GRPO signal to be mostly format learning.
- **Spelling out the schedule barely helps (ch 2).** The timeline prompt gives +2 / +6 / +10 pts at d1–d3, but
  that's within noise (p ≈ 0.37), and nothing changes at d5/d8. Reading the modulo rule isn't the bottleneck.
  Planning a route against the schedule is. Keep the modulo prompt as the reference.
- **Single-sample evals are noisy.** At d3, 23 of 50 levels flipped between the two runs, in both directions.
  Per-set differences under ~10 pts at n=50 and 1 sample shouldn't be trusted. For ch 3 before/after
  comparisons, use `--samples 4` or more, or more levels, and a paired test.
- Even the 4B clearly beats wait-then-run (78% vs 22% at d2), so it's really reasoning about timing.

- **GRPO at a 16k budget improves solving (g4, 2026-11-14), and it replicates.** Checkpoint-100 vs base at 32k,
  pooled over the original and a fresh set (100 levels per difficulty): **d3 +12.8 [+6.2, +19.2], d5 +9.0
  [+3.2, +14.5]**. On the fresh levels alone (the only unbiased test: the originals are where g4 was selected) d3
  replicated (+14 [+3, +24]) and d5 shrank (+6 [−2, +14], n.s.). Framing: a clear gain at training-level
  difficulty, a likely but smaller transfer to harder levels. Write-up: [chapter3/WRITEUP.md](../chapter3/WRITEUP.md). Same setup as g2 except the budget, so
  the 8k budget was the blocker (hypothesis b): at 8k ~55% of attempts were cut off and the reward paid for
  finishing; at 16k ~12% were, and the reward paid for solving. Gains came mainly from fewer wall bumps, then fewer
  hazard deaths; d5 (never trained on) improved as much as d3.
- **GRPO at an 8k budget teaches brevity, not planning (g1, g2@100, g2@200).** No checkpoint is significantly
  better than base at 32k. Unmasking truncation cuts tokens ~20% at equal accuracy. Training reward is a
  misleading progress signal while the clipped ratio is falling.
  Possible cost: g2@200 is 10 pts below g1 on d3 (CI [−19, −2]), borderline given the number of comparisons.
  The trend g1 48% → g2@100 42% → g2@200 38% on d3 is consistent with brevity pressure hurting accuracy.
  Training-side view of the same thing: reward = (1 − cut off) × solved-of-finished. In g2 the second factor fell
  0.72 → 0.56 (20-step windows) while reward rose 0.32 → 0.38, so all of the gain was finishing more often.
  For a run that learns planning, solved-of-finished should rise *relative to a reference on the same levels*
  (all runs share the level order; a run's own early steps are not a valid baseline). That is the success criterion for g3 onward,
  with the 32k eval as the selection-free check.
- **A higher LoRA LR (5e-5) destabilizes rather than teaches (g3).** On the same levels as g2, reward 0.30 lower
  over steps 31–50 as output got longer and higher-entropy (cut off 90% vs 46%). So the 8k runs weren't simply under-powered by LR 1e-5; the
  budget (hypothesis b) is now the lead, tested by g4 at 16k.

- **The model's failures have no single dominant cause (ch 5 taxonomy, 2026-11-12).** Base d5: 30% hazard deaths,
  26% walking into walls mid-plan (lost track of position), 20% plans that stop short. Hazard deaths lean
  one-tick-early (off at t−1 in 82% vs 70% by chance), a partial off-by-one. Implication for weight editing:
  there's one narrow target (timing), not a removable obstacle like the looping in the weight-space post.
  *Update 2026-11-17:* the "stop short" share turned out to be one cause, the goal read one column left (below).

## Implications for ch 3 (GRPO)
- **4B looks like the right target:** clean format, d3–d5 in the useful band (44% / 22%), and 14B shows the
  headroom (68% / 36%) is reachable.
- 10k+ token completions make rollouts expensive; an 8k cap would mostly reward thinking faster, not timing better.
- Cheaper lever to try first: prompt format (per-step hazard timeline instead of the modulo rule).
- The reward depends on `parse_moves`. The stray-tag bug (see [issues.md](issues.md)) would have punished correct answers during
  training, which is a reason to keep the parser covered by tests.

- **"Plans that stop short" are a map-reading error, not planning (ch 4 scratchpad screen, 2026-11-17).** The goal is
  always in the last column; the model reads it as one column further left (ceiling, not a measured gain). 35/35 base d3 stop-shorts end at
  (goal row, goal col − 1); one extra `R` would lift base from 42 → 58% (d3) and 18 → 32% (d5). g4 still makes the
  error (28 / 25 one-R-fixable attempts). Likely cause: counting characters in a dense row like `SCCB...G`
  (tokenized runs of dots); a hypothesis until a coordinates / spaced-grid prompt tests it. The per-tick trace shows the same thing directly (G written at col − 1 in 30+ traces
  per set), plus hazards placed on the wrong cell.
- **Tokenization check (2026-11-19, Qwen3 tokenizer, CPU only):** in the dense map one token often covers several
  cells: e.g. ` 3 SCCB...G` → `Ġ3`… `ĠSCC`, `B`, `...`, `G`; runs like `......` and `AAA` are single tokens. On all
  50 / 50 goal rows (d3 and d5 eval levels) the row has fewer tokens than cells; G shares a token with its left
  neighbour (`.G`, `AG`…) in 19 / 50 (d3) and 10 / 50 (d5). So to find a column the model has to know how many
  cells each token stands for. That supports the counting hypothesis but doesn't prove it. The `spaced` prompt (one
  cell per token: `Ġ.`, `Ġ#`, `ĠE`) tests it directly.
- **The scratchpad itself doesn't help** (d3 +1 [−8, +9], d5 −4 [−11, +2]). Its traces split the errors: the
  modulo test is rarely wrong when tick and cell are right (2 / 1), but the tick count still is. 10 / 25 traces
  start at t=0 for the first move (the pre-move-time off-by-one, now seen directly), and hazard deaths stay
  enriched for off-at-t−1 as in base. The largest single error is reading the grid (which character is at which
  (row, col)), consistent with the ch 2 result that spelling out the schedule barely helps.


## Rollout budget (ch 4, 2026-11-19)
- **The 8k budget starved GRPO of signal**: counterfactually only 42% of d3 levels (16% of d5) have mixed groups at
  8k vs 74% at 16k (base model, 4 samples). This explains g1/g2 (8k: only shorter outputs) vs g4 (16k: first gain)
  better than "8k rewards thinking faster" alone. Cuts below 16k save few tokens (12k: −7%) because generation
  cost is total tokens (r = 0.98 per step), and most of those go into attempts that finish by 12k anyway.
  Speed has to come from throughput or trained-in brevity, not a lower cap. (results.md, "rollout speed")

## A human-style heuristic beats the LLMs (2026-11-19)
- "Follow the shortest path, wait at the edge of a hazard until it's safe on arrival" (no search, no detours)
  solves 72% d3 / 77% d5 / 64% d8, vs 4B base 42 / 18%, g4 54 / 30%, 14B-AWQ 68 / 36%. Its only failure is
  levels that need a detour (no timed gap on the shortest route).
- LLM success is about the same on those detour levels as on levels the heuristic handles (base d3 44 vs 41%),
  so the LLM isn't failing for lack of strategy. A model that reliably did "read the cell, count the tick, wait
  if needed" would roughly double base 4B at d5. Same conclusion as the goal-misread result: execution, not
  planning.
- Not a fair comparison as an "upper bound": the heuristic gets exact cell lookups and exact t for free. That is
  exactly the part the LLM gets wrong.

## Bound-map patterns aren't in the generator (2026-11-19, from a user note)
- Real "bound" maps are built from rhythm patterns: groups of cells active for one tick with a time offset per
  group (abab checkerboards, sweeps). Ours are random bars with random period/duty, so none of these appear.
  The data model already supports them (a Hazard is any cell set), so this is a generator gap, not an env gap.
- abab checkerboard (period 2, A on (r+c) odd at even t, B the opposite): every move flips both the cell colour
  and the tick parity, so after entering on the beat **any path with no W inside the field is safe** and any
  single W there is fatal; waits outside come in pairs. Checked on an 8×6 field: 0 hazard deaths in 5,000 random
  no-W walks, 1,181 with W. A rule a human spots at once; the open question is whether an LLM uses it instead of
  simulating tick by tick. Pass-through "swap" moves are legal (only the landing cell at the new t is checked).

## Map reading was the main bottleneck (ch 4 coords screen, 2026-11-19)
- Adding an explicit (row, col) list of S, G, walls and hazard cells after the map: **d3 42 → 73% (+32 [+23, +40]),
  d5 18 → 46% (+28 [+18, +36])**, base 4B, no training. That's 2.5× g4's GRPO gain, and above the 14B (68 / 36%).
- It fixes more than the goal column: wall collisions halve too. What's left is mostly hazard timing (the t−1
  off-by-one), which coords doesn't touch.
- Consequence for ch 3: GRPO on the dense-map prompt spent most of its signal on map reading. The next GRPO run
  should start from the coords prompt (pending the levels_rep confirmation) so the reward can go after timing.
- Consistent with the tokenizer check (multi-cell tokens in dense rows) and the wait-at-edge split (LLMs fail on
  execution, not strategy).
- **Layout diagnostics (2026-11-19) pin the goal misread on counting from the left of a dense row**: mirrored
  maps (G first in its row) mostly lose it, and it moves to S (now last in its row); free layouts keep the
  (0, −1) offset where G is. Not a general "stop one short" error, and not about the edge. The coords prompt
  (+24 / +30 on fresh levels, confirmed) removes the counting step.

## Closed loop and rhythm levels (2026-11-19)
- **Plan-then-play doesn't help a 4B with thinking-off turns**: closed-loop ≈ its own plan (local 61 / 41% vs
  plan 66 / 40%). Told the next planned cell is ACTIVE, it plays it anyway ~75% of the time; its deviations break
  about as many good plans as they rescue. The human trick needs per-turn reasoning the model doesn't do unprompted.
- **Rhythm levels: abab is the hardest pattern for the model and the easiest for a human.** Deaths are on entry
  (wrong beat), not from waiting inside. Period 2 turns the t−1 off-by-one into certain death, so abab entry is
  a clean probe for the timing error. A wave you ride from behind is nearly free.

## GRPO doesn't add to the coords prompt (ch 3 g6, 2026-11-20)

g6 trained the 4B for 50 steps on the coords prompt with d3–d5 levels (chosen so ~90% of groups gave signal, vs 50% on
d2–d4). Against the coords prompt untrained: d3 +2 [−5, +8], d5 −7 [−14, +1]. On d5 the failures shifted from hazards
(65 → 51) to illegal moves (27 → 45) and cut-offs (6 → 15). The prompt change gave +30 points; 50 steps of GRPO
gave nothing measurable on top. The binary reward can't tell a wall hit from a hazard death or a near miss, which is
the case for the shaped-reward run. The extra illegal moves likely come from
dodging instead of waiting (a mechanism read off an n.s. run; g7 tests it) (waits per d5 plan 0.76 → 0.44, sidesteps 5.44 → 6.09), with dodges into walls and off the edge.

## Fixing one error type moves failures to another (ch 4 timing aid + ch 3 g6, 2026-11-20)

The per-step schedule (`coords_timeline`) removed the off-by-one hazard-timing error (no t−1 enrichment left; hazard
deaths d5 65 → 48) but solve rate didn't move (d5 46 → 46%): illegal moves rose 27 → 36 and cut-offs 6 → 17. g6's
training did the same from the other side (hazard deaths down, wall hits up). The failures look like a shared
budget of attention/accuracy over a long route: removing one error source doesn't raise the solve rate unless the
others are handled too. Implication: the next intervention should target illegal moves (wall/edge checks) together
with timing, or give the model a way to check a full route (a simulate tool / closed loop with thinking).
The abab probe (one d2 section) is at ceiling (92%) and can't measure timing fixes; needs multi-section levels.
