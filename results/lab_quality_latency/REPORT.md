# Lab B (quality + latency fitness): results of the 200-iteration run

**Run:** 2026-11-30, 13:51 → 14:30 (39 min), on a MacBook Air plugged in, under `caffeinate -i`, nothing else running.
**Fitness:** `combined_score = nDCG@10 + 0.05 × clip(log2(9.71 ms / latency), -3, 3) / 3` on BEIR SciFact **train** (809 queries). Latency is the median of 3 timed `retrieve()` calls, each on a fresh import of the program. The speed term reaches its maximum (+0.05) at 8x faster than the baseline, i.e. ≤1.21 ms per query.
**Setup:** `openevolve_task/lab_quality_latency/{evaluator.py,config.yaml}` at `cc81a5f`. The LLM section is identical to **Lab A run 2**: Haiku 5.5 (0.85) + Sonnet 5.5 (0.15), temperature 1.0, `max_tokens` 8192, 3 islands, diff-based evolution. Lab A run 2 is the comparison point, so the only difference between the two runs is the fitness function.

All numbers are on the **train** split. The test split stays untouched until Phase 3.

## Headline

All rows below were re-measured with Lab B's evaluator, back to back, with `PYTHONHASHSEED=0`:

| | nDCG@10 | Recall@10 | Latency (ms/query) | Lab B `combined_score` |
|---|---|---|---|---|
| Baseline (`initial_program.py`) | 0.5899 | 0.7201 | 10.3 | 0.5885 |
| Lab A run 2 best (quality only) | 0.6992 | 0.8085 | 23.6 | 0.6779 |
| **Lab B best** (iteration 102, generation 6, Haiku) | **0.6960** | **0.7994** | **0.72** | **0.7460** |
| Lab B vs. baseline | +0.1061 (+18.0%) | +0.0793 | **14x faster** | |
| Lab B vs. Lab A run 2 | −0.0032 (−0.0022 vs. Lab A's seed mean of 0.6982) | −0.0091 | **33x faster** | |

Lab B's winner is **deterministic**: under seeds 0–5 it scores exactly 0.6960, at 0.71–0.73 ms. Lab A run 2's winner varies by ±0.0015 (see `results/lab_quality_only/run2_haiku_sonnet/REPORT.md`).

![progress](progress.png)

## What the numbers say

1. **Rewarding speed cost almost no quality.** Lab B keeps 97% of Lab A's gain over the baseline (+0.106 vs. +0.108 nDCG@10, using Lab A's seed mean) at 1/33 of the latency. Lab A's extra features (a bigram index, a title index, query expansion) buy about +0.002 nDCG@10 for a 33x slowdown.
2. **Sonnet made the jump.** At iteration 7 a Sonnet program replaced `rank_bm25`'s score-every-document loop with an inverted index (only the documents that contain a query word get scored). Latency went from 6 ms to 0.49 ms, and `combined_score` from 0.7015 to 0.7351. Everything after that was quality tuning on top of the fast design. The 10 new bests came from Haiku 6 times and Sonnet 4 times. Sonnet wrote 25 of the 200 programs (12.5%).
3. **The speed bonus maxed out early, and after that it acted as a speed limit.** From iteration 7 on, 174 of 200 candidates ran under 1.21 ms and got the full +0.05. From then on, Lab B effectively maximized nDCG@10 under a "stay below ~1.2 ms" rule. That's why the run's fastest program (0.40 ms) isn't the winner: further speed earned nothing. A design that keeps paying for speed is possible, but that's a choice about what we want, not a bug. A cap is what keeps speed from ever outweighing 0.05 nDCG@10.
4. **The best quality seen in the run (0.6976 at 1.4 ms, iteration 165) lost** to 0.6960 at 0.71 ms. At 1.4 ms it was just outside the cap, and that cost it 0.0035 of speed bonus. This is the fitness function working as designed.
5. **The search was clean.** 200 of 200 iterations produced a program, none crashed or was rejected, and no response hit `max_tokens` (the longest was 3,924 tokens).

## What evolution discovered

The winner (`best_program.py`, 99 lines) drops `rank_bm25` and **reimplements BM25 by hand**:

| Change | Kind |
|---|---|
| **Inverted index**: for each word, the list of documents containing it and how many times. Built once per `retrieve()` call | speed |
| **numpy scoring**: each query term adds its precomputed BM25 weights only to the documents that contain it. Term weights are cached across queries | speed |
| **`argpartition` top-100** instead of sorting all 5,183 scores | speed |
| Same idf formula as `rank_bm25` (Okapi, with the 0.1 × mean-idf floor for negative values) | faithfulness |
| Regex tokenizer `[^\W_]+`, 28 stopwords, suffix stemming (`-ies → -y`, `-s`, `-ing`, `-ed` but not `-eed`, trailing `-e`) | tokenization |
| Title repeated **3x** before the abstract (Lab A: 2x) | field weighting |
| BM25 `k1=1.2, b=0.6` (the same values Lab A run 2 found independently) | parameter tuning |

There are no bigrams, no title index and no query expansion. Each of those would need a second pass per query, and the speed term made that unattractive. The program imports `re`, `math`, `collections` and `numpy` inside the function, does no file access, and reads nothing from the relevance labels. The `cache` dict is local to the `retrieve()` call. It can't carry results across the 3 timed repeats, because the evaluator re-imports the program for each one.

**Measured latency includes building the index**, since it all happens inside `retrieve()`. The same is true for every candidate and the baseline, so the comparison is fair. In a real system the index would be built once, and only query time would count.

## Problems found

- **The in-run baseline measured 10.75 ms**, against the 9.71 ms constant (`BASELINE_LATENCY_MS`). That gave the baseline a −0.0024 speed penalty in this run. It's the same timing noise seen in the smoke tests (9.1–10.7 ms), it applies to the baseline row only, and it doesn't affect any decision.
- **The speed bonus maxed out** (point 3 above). It's not a bug, but it means "how much faster can it get" was not explored after iteration 7.

## Cost

200 LLM calls, **2.36M tokens** (2.02M prompt, 0.34M completion). The prompt grows from 1.7k to 10.9k tokens. At list prices (Haiku 5.5 $0.10 / $0.50, Sonnet 5.5 $2 / $10 per MTok) that's **about $1.26**: Haiku $0.32, Sonnet $0.94. Check the Anthropic console for the billed amount.

## Reproduce

```bash
# the run (branch lab-a-rerun-max-tokens @ cc81a5f, ~40 min, real API calls)
caffeinate -i uv run --env-file .env openevolve-run openevolve_task/initial_program.py \
  openevolve_task/lab_quality_latency/evaluator.py \
  --config openevolve_task/lab_quality_latency/config.yaml \
  --output openevolve_task/lab_quality_latency/openevolve_output --iterations 200

# this folder (no API calls)
uv run python scripts/summarize_run.py openevolve_task/lab_quality_latency/run1/openevolve_output \
  results/lab_quality_latency --title "Lab B (quality + latency): 200 iterations, scifact train"

# re-score the winner (and the Lab A run 2 winner under Lab B's fitness)
PYTHONHASHSEED=0 uv run python openevolve_task/lab_quality_latency/evaluator.py results/lab_quality_latency/best_program.py
PYTHONHASHSEED=0 uv run python openevolve_task/lab_quality_latency/evaluator.py results/lab_quality_only/run2_haiku_sonnet/best_program.py
```

The raw OpenEvolve output (log and checkpoints) is gitignored. It was moved after the run to `openevolve_task/lab_quality_latency/run1/openevolve_output/`.
