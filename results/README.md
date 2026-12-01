# Results so far (2026-11-30)

The starting point for the write-up: everything measured up to now, in one place. Each lab folder has the full report.

## Final numbers (held-out test split, Phase 3, 2026-12-01)

See `phase3/REPORT.md` for method, seed ranges and significance tests.

| | Test nDCG@10 | Test ms/query |
|---|---|---|
| Starting program | 0.560 | 10.1 |
| **Standard BM25 (stock `bm25s`, not evolved)** | **0.679** | 1.3 |
| Lab A run 2 best | 0.693 (±0.002 across seeds) | 24.4 |
| Lab B best | 0.683 | 1.7 |
| *Published: BEIR BM25 / BM25 + reranker / bge-large embeddings* | *0.665 / 0.688 / 0.746* | |

**The honest story:**
- Evolution's +0.12 over the starting program holds on unseen data.
- But a properly configured off-the-shelf BM25 gets most of that too. The starting program was weak (no punctuation stripping, no stemming), and evolution fixed exactly that in iteration 1.
- On top of standard BM25, Lab A added +0.014 (not statistically solid on 300 queries), and Lab B ≈ 0.
- Rewarding speed made the search rebuild the algorithm: 14x faster than Lab A, at the standard-BM25 quality level.
- No sign of overfitting: the evolved programs lose less from train to test than standard BM25 does.

The rest of this page was written before Phase 3, from **train-split** numbers. The findings below still hold. Read "the gain" as "the gain over a weak starting program".

## The experiment in one paragraph

OpenEvolve evolves a Python `retrieve(corpus, queries)` function, starting from plain `rank_bm25` (nDCG@10 0.590), on BEIR SciFact. In each of 200 iterations an LLM (Haiku 5.5 85% / Sonnet 5.5 15%, chosen at random) proposes a diff, and an evaluator scores the result. Two labs differ **only in the fitness function**:
- **Lab A:** `nDCG@10`
- **Lab B:** `nDCG@10 + 0.05 × speed term`. The speed term is log2 of the speed-up over the baseline, capped at ±8x, and maps to ±0.05.

## Train-split numbers (re-measured back to back with Lab B's evaluator)

| | nDCG@10 | Recall@10 | ms/query | What it is |
|---|---|---|---|---|
| Baseline | 0.5899 | 0.7201 | 10.3 | `rank_bm25`, `.split()` tokenizer |
| Lab A best (run 2) | 0.6992 (0.6982 mean over 8 seeds) | 0.8085 | 23.6 | BM25 + stemming + title ×2 + bigram index + title index + query expansion |
| **Lab B best** | **0.6960** (deterministic) | 0.7994 | **0.72** | Hand-written BM25 with an inverted index and numpy, stemming, title ×3 |

**Story:** both labs find the same quality gain (+0.11 nDCG@10, +18%), most of it in the **first 1–10 iterations**. When latency isn't rewarded, evolution adds slow features worth ~+0.002 and the program gets 2–2.6x slower. When it is rewarded, evolution rewrites the algorithm (an inverted index) and the program gets 14x faster than the baseline, which makes it **33x faster than Lab A's winner for −0.002 nDCG@10**.

## Findings worth writing about

1. **The first mutation does most of the work.** In all three runs, iteration 1 reaches ≥0.68, and ≥0.69 arrives by iteration 7–8 (run 1: 87). The other ~190 iterations add +0.01 at most. That's a sign SciFact + BM25 is a shallow search space for this method, or that the LLM already "knows" the standard tricks (tokenization, stemming, field weighting, k1/b).
2. **The fitness function shapes the algorithm, not just the parameters.** Lab A piles on features. Lab B replaces the data structure. The same models with the same prompt (plus one sentence on speed) produced structurally different programs.
3. **The stronger model contributed the leaps, the cheap model the volume.** Sonnet (~12% of calls) wrote Lab B's inverted index (the single biggest jump, iteration 7) and Lab A run 2's winner. Haiku wrote most of the incremental bests. The sample is small (23–25 Sonnet programs per run).
4. **A capped bonus becomes a constraint.** Lab B hit the 8x speed cap at iteration 7, and 174 of 200 candidates got the full bonus. After that it behaves like "maximize nDCG@10 subject to ≤1.2 ms". That's a design choice to write about honestly.
5. **Reward hacking is real, even at this scale.** Things the evaluator had to block, found while building it:
   - reading the relevance labels from disk (scored 1.0)
   - dropping hard queries (0.59 → 0.99)
   - corrupting the shared data in place (later candidates' scores fell to 0.335)
   - caching results across timing repeats (Lab B)

   No real-run candidate tried any of these, but the guards are cheap and were each motivated by a measured exploit.
6. **The evaluation is noisy, and the search exploits that noise ("winner's curse").** Lab A run 2's winner breaks ties by Python `set` order, so its score depends on `PYTHONHASHSEED` (0.6965–0.6995). OpenEvolve keeps the best number it ever saw, which favours lucky draws. Single-run timings vary ±5–10% (the baseline measured 9.1–10.7 ms).
7. **Model plumbing matters.**
   - DeepSeek V4 Pro's hidden reasoning used up `max_tokens` on every real prompt: 25 of 25 calls produced nothing, which made Lab A run 1 Haiku-only. It was replaced with Sonnet 5.5.
   - Haiku and Sonnet 5.5 reject temperature ≠ 1.0.

## Runs

| Run | Models | Iterations OK | Best (train) | Time | ~Cost |
|---|---|---|---|---|---|
| Lab A run 1 (`lab_quality_only/run1_haiku_deepseek/`) | Haiku + DeepSeek V4 Pro (failed) | 175/200 | 0.6928 @ 24.8 ms | 1 h 17 | not computed |
| Lab A run 2 (`lab_quality_only/run2_haiku_sonnet/`) | Haiku + Sonnet | 199/200 | 0.6999* @ 21.7 ms | 1 h 05 | $0.90 |
| Lab B (`lab_quality_latency/`) | Haiku + Sonnet | 200/200 | 0.6960 @ 0.71 ms | 39 min | $1.26 |

\* As reported by the run. The mean over hash seeds is 0.6982. Costs are estimated from token counts at list prices; the Anthropic console has the billed amounts.

## Done since: Phase 3 and the industry context
- Phase 3 is done (`phase3/`).
- Published SciFact numbers were checked against the BEIR paper (Table 2) and the model cards.
- Biggest new idea from it: **start evolution from standard BM25** (0.679 test) instead of the naive baseline, so the search has to find something beyond textbook fixes.

## Ideas for more experiments

- **Repeat each lab 2–3 times.** With one run per lab, differences of ~0.005 can't be told apart from luck. Each run costs ~$1 and ~1 h.
- **Lab B without a cap**, or with a 32x cap: does evolution keep making it faster once speed is rewarded all the way down?
- **A harder starting point or dataset** (e.g. BEIR NFCorpus or FiQA), where BM25 tricks run out sooner, to see whether evolution finds anything non-standard.
- **A model ablation:** Haiku-only vs. Haiku + Sonnet vs. Sonnet-only at a fixed budget.
- **Recall@100 fitness** (a first-stage retriever for a reranker), which is closer to how RAG systems are built.

## Where the raw data is

The OpenEvolve output (logs, every checkpoint, every prompt and response) is gitignored, ~130 MB. It's in this worktree under `openevolve_task/<lab>/run*/openevolve_output/`, with a backup copy in `~/code-evolve-lab-runs/`. Everything in `results/` was regenerated from it with `scripts/summarize_run.py`.
