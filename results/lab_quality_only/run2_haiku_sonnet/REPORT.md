# Lab A (quality-only fitness): run 2, Haiku 5.5 + Sonnet 5.5

**Run:** 2026-11-30, 12:23 → 13:28 (1 h 05 min), on a MacBook Air plugged in, under `caffeinate -i`, nothing else running.
**Fitness:** `combined_score = nDCG@10` on BEIR SciFact **train** (809 queries). Latency is measured and reported, not rewarded. The evaluator is unchanged since run 1.
**Setup:** branch `lab-a-rerun-max-tokens` @ `8ed1f42`. The ensemble is Haiku 5.5 (0.85) + **Sonnet 5.5 (0.15)**, temperature 1.0, `max_tokens` **8192**, 3 islands, diff-based evolution. Lab B's config uses the same LLM section, so **this is the run Lab B is compared against.**

All numbers are on the **train** split. The test split stays untouched until Phase 3.

## Headline

| | nDCG@10 | Recall@10 | Latency (ms/query) |
|---|---|---|---|
| Baseline (`initial_program.py`, measured in this run) | 0.5899 | 0.7201 | 9.9 |
| **Run 2 best** (iteration 150, generation 7, written by Sonnet) | **0.6999** | **0.8043** | **21.7** |
| Same program, re-scored under 8 hash seeds (see "Problems found") | 0.6965 – 0.6995 (mean 0.6982) | 0.8015 – 0.8085 | ~21.8 |
| Change vs. baseline (run's own number) | +0.1100 (+18.6%) | +0.0842 | 2.2x slower |

![progress](progress.png)

## What the numbers say

1. **Again, the first iteration did most of the work.** Iteration 1 scored 0.6863 (+0.096), and Sonnet's iteration 7 reached 0.6916. The remaining 193 iterations added +0.008. Each of the 8 new bests over the run added +0.0001 to +0.0028.
2. **The search was even more stable than run 1.** 199 of 200 iterations produced a program, and 186 of those 199 scored ≥0.68. There was 1 diff that didn't apply (iteration 28) and 1 program that crashed (iteration 27, Sonnet: used `Counter` without importing it, so it scored 0). No response hit `max_tokens`: the longest was 3,513 tokens of the 8,192 allowed.
3. **This time both models actually took part.** Every checkpoint records the model behind each program.

   | Model | Programs | Median nDCG@10 | Share ≥0.69 | New bests | Median completion tokens |
   |---|---|---|---|---|---|
   | Haiku 5.5 | 171 | 0.6918 | 65% | 6 of 8 | ~1,570 |
   | Sonnet 5.5 | 23 | 0.6931 | 74% | 2 of 8 (incl. the final one) | ~970 |
   | Unknown (pruned before any checkpoint) | 5 | | | | |

   23 of 199 is 11.6%, in line with the 15% weight (expected 30 ± 5). Sonnet's programs are slightly better on average, but 23 programs is too few to call that difference real.
4. **Latency got worse again, because nothing rewards it.** Candidates fall into two groups: ~7 ms (cleaner tokenizer, nothing extra) and 14–23 ms (extra passes per query). From iteration ~125 on, almost everything is in the slow group, and the winner is 2.2x slower than the baseline.

## What evolution discovered

Still BM25 at its core, but this run turned its extra signals into **separate BM25 indexes** rather than run 1's hand-made overlap features:

| Change | Kind |
|---|---|
| Tokenizer: every non-alphanumeric character becomes a space; ~45 stopwords | tokenization |
| Suffix stemming: `-ies → -y`, `-s` (not `-ss`), `-ing`, `-ed`, trailing `-e` | tokenization |
| Title repeated twice before the abstract | field weighting |
| BM25 `k1=1.2, b=0.6` (run 1 found 0.9 / 0.4; defaults 1.5 / 0.75) | parameter tuning |
| **Bigram BM25 index**: a second BM25 over adjacent word pairs, `+0.2 ×` its score | new feature |
| **Title-only BM25 index**: `+0.1 ×` its score | new feature |
| **Query expansion (pseudo-relevance feedback)**: the 5 most frequent new terms shared by ≥2 of the top-3 first-pass documents are scored with BM25 and added at `+0.3 ×` | new feature |

Three BM25 passes plus a fourth for expansion, all over the 5,183 documents per query, explain the 21.7 ms. There is no file access and nothing reads the relevance labels. The code is clean (68 lines).

## Problems found

### The winner's score depends on Python's hash seed (±0.0015)
- The query expansion step ranks candidate terms with `sorted(counts.items(), key=-count)`. Ties keep the order of a Python `set`, and that order changes with `PYTHONHASHSEED`, which Python picks at random in every new process. So among equally frequent terms, which 5 make the cut is effectively random.
- **Measured:** under seeds 0–7 the same file scores 0.6992, 0.6995, 0.6989, 0.6973, 0.6974, 0.6965, 0.6990 and 0.6979 (mean 0.6982). The 0.6999 reported in the run is above all eight. The search keeps the highest score it ever saw, so it naturally favours a lucky draw (the "winner's curse").
- **Consequences:**
  - The last ~0.002 of improvement in this run is within noise. The 11 later Haiku programs that tie at exactly 0.6999 are copies of the winner with no-op edits, evaluated in the same worker process.
  - Phase 3 should score every winner under several fixed seeds and report the mean and range, not a single number.
  - Lab B's evaluator has the same exposure. Its speed term is already noisy, so nothing needs to change before the Lab B run, but its report should repeat this check.

### Smaller notes
- **The program that crashed** (iteration 27) scored 0 and is plotted with the failed iterations. Its error message reached the next prompt, and nothing else came of it.

## Cost

200 LLM calls, **1.96M tokens** (1.64M prompt, 0.32M completion). The prompt grows from 1.6k to 10.8k tokens. At list prices (Haiku 5.5 $0.10 / $0.50, Sonnet 5.5 $2 / $10 per MTok) that's **about $0.90**: Haiku $0.28, Sonnet $0.62. Sonnet made 12% of the calls but accounts for ~70% of the cost. Check the Anthropic console for the billed amount.

## Reproduce

```bash
# the run (branch lab-a-rerun-max-tokens @ 8ed1f42, ~1 h 05 min, real API calls)
caffeinate -i uv run --env-file .env openevolve-run openevolve_task/initial_program.py \
  openevolve_task/lab_quality_only/evaluator.py \
  --config openevolve_task/lab_quality_only/config.yaml \
  --output openevolve_task/lab_quality_only/openevolve_output --iterations 200

# this folder (no API calls)
uv run python scripts/summarize_run.py openevolve_task/lab_quality_only/run2_haiku_sonnet/openevolve_output \
  results/lab_quality_only/run2_haiku_sonnet --title "Lab A run 2 (Haiku 5.5 + Sonnet 5.5): 200 iterations, scifact train"

# re-score the winner under a fixed hash seed
PYTHONHASHSEED=0 uv run python openevolve_task/lab_quality_only/evaluator.py \
  results/lab_quality_only/run2_haiku_sonnet/best_program.py
```

The raw OpenEvolve output (log and checkpoints) is gitignored and stays on this laptop. It was written to `openevolve_task/lab_quality_only/openevolve_output/` and then moved to `openevolve_task/lab_quality_only/run2_haiku_sonnet/openevolve_output/`.
