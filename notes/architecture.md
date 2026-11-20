# Architecture

Layout, module dependencies, data flow, the system view (training + eval), the research workflow and key contracts.

## Directory layout (as it stands)

Restructured 2026-11-08: the shared package, levels, scripts and tests now sit at the project root.
Each `chapterN/` holds only that chapter's README and results.

```
boundgym/                    project root (run everything from here)
├── progress.md              hub: chapter table, current status, index of notes/
├── todo.md                  task list (Now / Next / Later / Done), read by the dashboard
├── notes/                   results, findings, issues, lessons (project-independent), changes, architecture, environment
├── pyproject.toml           package "boundgym", no core deps; [gym]/[dev] extras add gymnasium+numpy
├── .venv/                   kit env (Python 3.14): pip install -e ".[dev]"
├── .vllm-venv/              GPU env (Python 3.12): vLLM 0.33, torch 2.14, TRL 1.17, PEFT 0.21, boundgym (editable)
├── boundgym/                the core package (shared by all chapters)
│   ├── level.py             Level/Hazard data model, time model, JSON round-trip
│   ├── solve.py             static BFS, naive path, exact BFS solver over (cell, t mod cycle), wait_at_edge heuristic
│   ├── verify.py            simulate(), parse_moves(), reward(shaping=none|progress|hazard_progress)
│   ├── generate.py          generate(difficulty, seed, layout=lr|free): procedural levels with guarantees; mirror()
│   ├── patterns.py          generate_bound(): StarCraft-bound-style rhythm fields (abab, sweeps, diagonals), ch 2
│   ├── render.py            SYSTEM_PROMPT + PROMPTS: modulo, timeline, scratchpad, coords (reference since ch 4),
│   │                        spaced, coords_timeline
│   ├── viz.py               animated GIF renderer: trace(), render_frames(), side_by_side(), save_gif()
│   ├── env.py               Gymnasium BoundGridEnv (grid + hazard look-ahead planes)
│   └── trl_hooks.py         make_records(prompt=...) + boundgym_reward*() for TRL GRPOTrainer
├── scripts/
│   ├── serve.sh             swap the vLLM server to a model, block until it serves that model id
│   ├── eval_openai.py       eval any OpenAI-compatible server (--prompt, --no-think, --timeout, --out)
│   ├── rescore.py           re-score saved results with the current verifier
│   ├── make_demo.py         demo GIFs/MP4s → docs/media/ (real levels + real model attempts)
│   ├── dashboard.py         local status page (stdlib) → http://127.0.0.1:8765; --background/--status/--stop/--restart
│   ├── baselines.py         oracle / naive / wait+run / random
│   └── make_levels.py       freeze eval sets → levels/
├── levels/d1..d8.jsonl      frozen eval sets, 100 levels each, seeds 1M+ (paths default relative to scripts/)
├── levels_rep/              second frozen set (seeds 2M+): confirms a promoted result on fresh levels
├── tests/test_core.py       44 tests
├── docs/dashboard.md        how to run the dashboard (start/stop/restart, sources)
├── docs/media/              timing.gif, failure_modes.gif (+ .mp4), modes/<outcome>.gif
├── docs/figures/            README figures (make_readme_figures.py) + dashboard.png
├── chapter1/
│   ├── README.md            original kit README (commands assume the old layout, see note at its top)
│   └── results/             root = think 8k, nothink/, think32k/ (1.7B, 4B, 14B-AWQ)
├── chapter2/
│   ├── levels_free/ levels_mirror/ levels_bound/   layout-diagnostic and rhythm-pattern level sets
│   ├── eval_layout.sh       layout diagnostics (mirror / free S-G placement)
│   └── results/             think32k_timeline/ (4B, timeline prompt), layout runs
├── chapter3/
│   ├── WRITEUP.md           one-page chapter 3 story (question, 8k vs 16k, results, lessons)
│   ├── train_grpo.py        GRPO (TRL, LoRA, colocated vLLM); --resume, --profile; writes runs/<run>/metrics.jsonl
│   ├── eval_ckpt.sh         serve base + LoRA checkpoint, paired eval → results/<run>_<ckpt>/
│   ├── compare.py           paired bootstrap CI between two result dirs
│   ├── run_gN.sh            one script per run: train (checkpoints every 5) → eval → follow-up evals; skips finished parts
│   ├── shaping_replay.py    score candidate rewards on a run's saved rollouts (no GPU)
│   ├── rollout_mix.py       endings / waits in saved rollouts by step range (kill-rule check)
│   ├── runs/<run>/          args.json, checkpoint-N/, profile.jsonl, metrics.jsonl, completions/, resumes.jsonl
│   └── results/             base/, <run>_checkpoint-N/ (d3, d5; 50 levels x 4 samples, 32k)
├── chapter4/
│   ├── budget_curve.py      counterfactual token-budget truncation: solve rate, tokens, mixed-group share per budget
│   ├── trace_check.py       checks the model's written position/tick traces against the simulator
│   ├── closed_loop.py       plan turn, then one move per turn with feedback (--info pos|local, scratch-paper notes)
│   ├── closed_check.py      closed-loop readout: deadly planned moves followed vs deviated
│   ├── results/             coords/ (the reference), closed_*/, scratchpad/, coords_timeline/
│   └── results_rep/         coords on levels_rep
└── chapter5/
    ├── failure_taxonomy.py  outcome mix, hazard t−1 enrichment, illegal-move and stopped-short diagnostics (--levels)
    ├── levels_abab/         abab timing probe (60 levels, balanced 0 / 1 waits needed)
    └── results/             abab_* probe runs
```

## Module dependencies

```
level  ◄── solve  ◄── verify          (verify imports solve.static_distances for progress)
  ▲          ▲          ▲
  │          └── generate ──┘          (generator calls the solver and verifier to enforce guarantees)
  └── render
generate, render, verify  ──►  trl_hooks   (ch 3)
generate, level, render   ──►  env         (PPO comparison)
```

The core is pure standard-library Python. Only `env.py` needs gymnasium/numpy.

## Data flow: one level, end to end

```
(difficulty, seed) ─► generate ─► Level ─────────────────────────────┐
                        │  uses solve(): solvable? optimal length?   │
                        │  sets max_moves = opt + max(3, opt/3)      │
                        ▼                                            │
                  render_prompt(Level) + SYSTEM_PROMPT               │
                        ▼                                            │
              LLM (vLLM / TRL policy)                                │
                        ▼                                            │
              completion text ─► parse_moves (last <moves> block)    │
                        ▼                                            ▼
                     simulate(Level, moves) ─► Result(success, reason, progress)
                        ├─► eval_openai.py: per-set table + results/*.jsonl
                        └─► reward(): 1.0 / 0.0 (or 0.2·progress if shaped)  → GRPO
```

## System view: what runs where (one RTX 5090, 32 GB)

Training and evaluation take turns on the single GPU; a `run_gN.sh` script chains them. Everything a decision rests
on is a file: frozen level sets in, result jsonl (Git LFS) out, and the notes record what was decided.

```mermaid
flowchart TB
  subgraph core["boundgym package (pure Python)"]
    GEN["generate / patterns<br/>levels with guarantees"]
    SOLVE["solve<br/>exact BFS, heuristics"]
    REND["render<br/>PROMPTS: modulo, coords, ..."]
    VER["verify<br/>parse_moves, simulate, reward"]
  end

  subgraph data["frozen data (git)"]
    LV["levels/ d1–d8 (seeds 1M+)<br/>levels_rep/ (2M+)<br/>chapter2, chapter5 probe sets"]
  end

  subgraph train["training: chapter3/train_grpo.py (.vllm-venv)"]
    REC["trl_hooks.make_records<br/>training seeds 0+"]
    TRL["TRL GRPOTrainer<br/>Qwen3-4B + LoRA r32"]
    VR["colocated vLLM<br/>8 rollouts × 4 levels per step, 16k cap"]
    RW["boundgym_reward<br/>strict or shaped"]
    CK[("runs/RUN/<br/>checkpoint-N, metrics.jsonl,<br/>profile.jsonl, completions/")]
  end

  subgraph ev["evaluation (.venv client + vLLM server)"]
    SRV["vllm serve Qwen3-4B<br/>+ LoRA module = checkpoint"]
    EO["scripts/eval_openai.py<br/>50 levels × 4 tries, 32k, temp 0.6"]
    CL["chapter4/closed_loop.py<br/>plan, then move by move"]
    RES[("results/TAG/d3, d5 .jsonl<br/>Git LFS")]
  end

  subgraph an["analysis (CPU only)"]
    CMP["chapter3/compare.py<br/>paired bootstrap 95% CI"]
    TAX["chapter5/failure_taxonomy.py<br/>why attempts fail"]
    BUD["chapter4/budget_curve.py<br/>token-budget counterfactual"]
    REP["shaping_replay.py, rollout_mix.py<br/>replay saved rollouts"]
    BASE["scripts/baselines.py<br/>oracle, naive, wait_at_edge"]
  end

  NOTES["notes/results.md, findings.md, todo.md, progress.md<br/>+ local git commits"]

  GEN --> REC
  GEN --> LV
  SOLVE --> GEN
  REND --> REC
  REND --> EO
  REND --> CL
  REC --> TRL
  TRL <--> VR
  VR --> RW
  VER --> RW
  RW --> TRL
  TRL --> CK
  CK -->|"LoRA adapter"| SRV
  LV --> EO
  LV --> CL
  EO <-->|"HTTP, OpenAI API"| SRV
  CL <--> SRV
  VER --> EO
  VER --> CL
  EO --> RES
  CL --> RES
  RES --> CMP
  RES --> TAX
  RES --> BUD
  CK -->|"completions/"| REP
  LV --> BASE
  CMP --> NOTES
  TAX --> NOTES
  BUD --> NOTES
  REP --> NOTES
  BASE --> NOTES
```

- The **same prompt function and the same scorer** (`render`, `verify.simulate`) serve training rewards and eval,
  so a training gain is measured on exactly the task it was trained on.
- Training uses seeds 0+; eval sets are frozen files from seeds 1M+ and 2M+, so they never overlap.
- The eval server and the trainer can't share the GPU: `run_gN.sh` stops one before starting the other.

## Research workflow: one experiment

How each idea goes from hypothesis to a recorded decision. The pre-registration step comes first so the decision
can't be fitted to the result; the cheap checks come before the GPU so a dead idea costs minutes, not a day.

```mermaid
flowchart TD
  H["Hypothesis<br/>from the last failure taxonomy or a null result"] --> PR
  PR["Pre-register in notes/results.md<br/>what changes, decision rule, mechanism readout, kill rule"] --> OFF
  OFF{"Cheap offline check possible?<br/>replay saved rollouts, baselines,<br/>budget counterfactual"}
  OFF -->|"fails"| DROP["Drop or redesign<br/>(logged as a finding)"]
  OFF -->|"passes / n.a."| KIND
  KIND{"Needs training?"}
  KIND -->|"no: prompt / protocol screen"| EV
  KIND -->|"yes"| TR["run_gN.sh: GRPO training<br/>checkpoint every 5 steps (pausable)"]
  TR --> MON{"Monitor at checkpoints<br/>reward, cut-offs, zero-std groups;<br/>kill rule at step 25"}
  MON -->|"kill rule hit"| DROP
  MON -->|"ok"| EV
  EV["Eval: 50 levels × 4 tries on d3 + d5, 32k<br/>paired against the reference (coords prompt, untrained)"] --> CMP
  CMP{"95% CI excludes 0<br/>(positive) on d3 or d5?"}
  CMP -->|"yes"| CONF["Confirm on levels_rep/<br/>(fresh levels)"]
  CONF -->|"holds"| PROMO["Promote: new reference"]
  CONF -->|"doesn't"| NS
  CMP -->|"no"| NS["Not significant"]
  PROMO --> TAX
  NS --> TAX
  TAX["Failure taxonomy + mechanism readout<br/>what moved, what didn't"] --> LOG
  DROP --> LOG
  LOG["Write up: results.md, findings.md,<br/>todo.md, progress.md; commit"] --> H
```

Typical costs: a prompt screen is ~1–2 h of eval; a GRPO run is ~15–17 h for 50 steps (~20 min/step) plus ~1 h of
eval; offline replays and taxonomy are seconds to minutes on the CPU.

## Three consumers of the same core

| Consumer | Entry | Input to policy | Score |
|---|---|---|---|
| LLM eval (ch 1–2, 4) | `scripts/eval_openai.py` | `render_prompt` text over HTTP | `simulate` → table |
| LLM RL (ch 3) | `trl_hooks.make_records` + `boundgym_reward` | same prompt text | `reward()` |
| Tiny PPO baseline | `env.BoundGridEnv` | (C,H,W) tensor, step by step | ±1 per episode |

Eval and GRPO use **the same prompt and the same scorer**, so ch 3 gains show up directly on the ch 1 curve.
PPO sees a different observation (step-by-step, with look-ahead), so compare it on solve rate only.

## Key contracts (changing any of these changes every downstream number)

- **Time model:** a move increases t by 1. You die if the new cell's hazard is active at the new t. Hazard state depends only on t % period.
- **Answer format:** last `<moves>…</moves>` block. Only `UDLRW` and separators are allowed inside it.
- **Seed ranges:** training `0..`, frozen eval `1,000,000+`, `baselines.py` on-the-fly `2,000,000+`. These must never overlap.
- **Level JSON schema** (`Level.to_dict`): frozen eval sets depend on it and on the generator being deterministic.
  Any change to `generate.py` changes the levels you get for a given seed, so the frozen `levels/` files are the reference, not the seeds.
- **Prompt text** (`render.py`): eval results are only comparable under the same prompt. A prompt variant (ch 2)
  should be a new function or flag, not an edit to `render_prompt`.

## Chapter status

| Ch | Built | Status |
|---|---|---|
| 1 | baselines across model size, thinking, budget | done |
| 2 | prompt variants, layout diagnostics (mirror / free), rhythm-pattern levels (`patterns.py`) | done |
| 3 | GRPO pipeline (`train_grpo.py`, `run_gN.sh`, paired eval, resume, profiling); runs g1–g7 | g1–g6 n.s.; g7 (shaped reward) running |
| 4 | coords prompt (the reference), budget curve, closed loop, trace check, timing-aid screen | done except timing-aid readout |
| 5 | failure taxonomy, abab probe set | activation probes not started |
| 6 | write-up, figures, published eval sets | by hand (user) |
| — | PPO run (CleanRL `ppo.py` + `BoundGridEnv`) | not started |

~~Open structural question: package under `chapter1/`.~~ Resolved 2026-11-08: moved to the root (see layout).
New chapter-specific scripts go in `chapterN/`. Anything reused across chapters goes in `scripts/` or the package.
