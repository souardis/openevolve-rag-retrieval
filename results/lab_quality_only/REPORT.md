# Lab A (quality-only fitness): two 200-iteration runs

Both runs use the same evaluator, fitness (`combined_score = nDCG@10`), data (SciFact **train**, 809 queries) and evolution settings. Only the second model and `max_tokens` differ.

| | Run 1 (`run1_haiku_deepseek/`) | **Run 2 (`run2_haiku_sonnet/`)** |
|---|---|---|
| Date, duration | 2026-11-26, 1 h 17 min | 2026-11-30, 1 h 05 min |
| Models (weight) | Haiku 5.5 (0.85) + DeepSeek V4 Pro (0.15) | Haiku 5.5 (0.85) + Sonnet 5.5 (0.15) |
| `max_tokens` | 4096 | 8192 |
| Iterations that produced a program | 175 / 200 | **199 / 200** |
| Programs by model | 166 Haiku, **0 DeepSeek**, 9 unknown | 171 Haiku, **23 Sonnet**, 5 unknown |
| Best nDCG@10 (as reported by the run) | 0.6928 (iteration 170) | **0.6999** (iteration 150, Sonnet) |
| Best, re-scored under fixed hash seeds | 0.6928 (doesn't depend on the seed) | 0.6982 mean, 0.6965 – 0.6995 over 8 seeds |
| Recall@10 of the best | 0.8060 | 0.8043 |
| Latency of the best (baseline ~9.7 ms) | 24.8 ms (2.6x slower) | 21.7 ms (2.2x slower) |
| Iteration 1 / first ≥0.69 | 0.6800 / iteration 87 | 0.6863 / iteration 7 |
| Tokens, cost | 1.91M (DeepSeek's 25 failures included) | 1.96M, ~$0.90 at list prices |

**Run 2 is the reference Lab A result.** Run 1 was effectively Haiku-only: all 25 of DeepSeek's responses ran out of tokens on hidden reasoning, and none produced a usable program. Lab B runs with run 2's LLM section, so Lab B vs. run 2 isolates the effect of the fitness function.

## What changed between the runs, and what didn't

- **Fixed:** the ensemble now works as designed. Sonnet wrote 23 programs (11.6% of them, for a 15% weight), including the winner, and the only failures were 1 diff that didn't apply and 1 crash. Nothing ran out of tokens.
- **Better, but within the noise:** run 2's winner beats run 1's by +0.005 (mean over seeds) to +0.007 (single number), and both runs got there through the same kind of changes (tokenizer + stemming + title weighting + bigram signal + query feedback). One run per setup can't separate "Sonnet helped" from "this run was luckier". The seed spread of a single program is already 0.003.
- **Unchanged:** almost all the gain comes in the first ~10 iterations, latency gets 2–2.6x worse when nothing rewards it, and no candidate tried to read the labels or cheat the evaluator.

## New issue found in run 2: some programs score differently every time you run them

Run 2's winner breaks ties in its query expansion by `set` iteration order, which depends on Python's random per-process hash seed. Its nDCG@10 moves by up to 0.003 between runs. The search keeps the highest number it sees, so the reported 0.6999 is a lucky draw. Phase 3 must therefore score every program under several fixed `PYTHONHASHSEED` values and report the mean and range. Details are in `run2_haiku_sonnet/REPORT.md`.

## Files

Each run folder holds `REPORT.md` (full write-up), `iterations.csv`, `summary.json`, `progress.png`, `best_program.py` and `best_program_info.json`, all made by `scripts/summarize_run.py`. The raw OpenEvolve output is gitignored: run 1 is in `openevolve_task/lab_quality_only/run1_haiku_deepseek/openevolve_output/`, run 2 in `openevolve_task/lab_quality_only/run2_haiku_sonnet/openevolve_output/` (moved there after the run, so a new run starts with an empty `openevolve_output/`).
