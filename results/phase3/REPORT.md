# Phase 3: final comparison on the held-out SciFact test split

**Run:** 2026-12-01, on a MacBook Air plugged in, under `caffeinate -i`. No API calls.
**What:**
- Five programs, scored on **train** (809 queries, the split evolution saw) and **test** (300 queries, never seen by any run), each under `PYTHONHASHSEED` 0–4.
- Every (program, split, seed) runs in a fresh process.
- Latency is measured exactly as in Lab B's evaluator (median of 3 `retrieve()` calls), with all programs interleaved back to back.
- Code: `phase3/evaluate_all.py`, `phase3/significance.py`, and the reference program `phase3/standard_bm25.py`.

**The programs:**
- `baseline`: the starting program (`rank_bm25`, `.split()` tokenizer).
- `standard_bm25`: **new reference, not evolved.** Off-the-shelf Lucene-style BM25 (`bm25s`, k1 1.2, b 0.75, English stopwords, Snowball stemmer). It's what you'd get by "just using a search library properly".
- `lab_a_run1`, `lab_a_run2`: Lab A's winners (quality-only fitness).
- `lab_b`: Lab B's winner (quality + latency fitness).

## Results

| Program | Train nDCG@10 | **Test nDCG@10** | Test Recall@10 | Test Recall@100 | Test ms/query |
|---|---|---|---|---|---|
| baseline | 0.5899 | **0.5597** | 0.6862 | 0.7929 | 10.1 |
| standard BM25 (reference) | 0.6960 | **0.6791** | 0.8078 | 0.9127 | **1.28** |
| Lab A run 1 | 0.6928 | **0.6791** | 0.8061 | 0.8920 | 26.0 |
| **Lab A run 2** | 0.6985 | **0.6932** (0.6913 – 0.6957 across seeds) | 0.8172 | 0.9180 | 24.4 |
| Lab B | 0.6960 | **0.6832** | 0.8166 | 0.9053 | 1.72 |

Only Lab A run 2 depends on the seed; every other program scores identically under all 5. Latency is the median over seeds. It includes building the index inside `retrieve()`, so it compares across programs **within** a split, not between splits: the test split has fewer queries to spread the index cost over.

![quality vs latency](quality_vs_latency.png)

The dotted lines are published SciFact test numbers for context. They weren't run here:
- BEIR paper, Table 2 (arXiv 2104.08663): BM25 (Anserini, k1 0.9, b 0.4) 0.665, and BM25 + cross-encoder reranker 0.688
- BAAI/bge-large-en-v1.5, from its Hugging Face card (MTEB SciFact): 0.746. An embedding model, i.e. a different class of method.

### Are the differences real? (paired bootstrap over the 300 test queries, `significance.json`)

| Comparison | nDCG@10 difference | 95% interval | Queries better / worse |
|---|---|---|---|
| Lab B − baseline | **+0.124** | [+0.093, +0.155] | 92 / 24 |
| Lab A run 2 − standard BM25 | +0.016 | [−0.004, +0.037] | 51 / 36 |
| Lab B − standard BM25 | +0.004 | [−0.014, +0.022] | 38 / 40 |
| Lab A run 1 − standard BM25 | +0.000 | [−0.019, +0.019] | 38 / 39 |
| Lab A run 2 − Lab B | +0.012 | [+0.000, +0.025] | 41 / 20 |

`lab_a_run2` uses seed 0 here (0.6955, the top of its range). With its seed mean (0.6932), its lead over standard BM25 is +0.014.

## What this means

1. **Evolution's big gain is real and it holds on unseen data:** +0.12 to +0.13 nDCG@10 over the starting program on test, with no doubt about it.
2. **But that gain is mostly "rediscovering standard BM25 done properly".** A stock Lucene-style BM25 with a stemmer scores **0.696 on train, the same as Lab B's winner, and 0.679 on test**. The starting program was weak because its `.split()` tokenizer keeps punctuation ("brain," ≠ "brain") and has no stemming. Evolution's first mutation fixed exactly that, which is why iteration 1 delivered most of the gain in every run.
3. **Beyond standard BM25, evolution added a small, uncertain gain.**
   - Lab A run 2 is +0.014 to +0.016 on test. It's 94% likely to be positive but not statistically solid on 300 queries.
   - Lab B and Lab A run 1 are indistinguishable from standard BM25.
   - Lab A run 2 sits at the level of the BEIR paper's BM25 + neural reranker (0.688), without any neural model, but that's a comparison across different BM25 setups.
4. **No sign of overfitting to the train split.** Every program loses some quality from train to test, and the evolved ones lose *less* than standard BM25:
   - baseline −0.030
   - standard BM25 −0.017
   - Lab A run 1 −0.014
   - Lab B −0.013
   - Lab A run 2 −0.005

   The test split is simply harder.
5. **The Lab A vs. Lab B trade-off survives, and is slightly bigger on test.** Lab B is 14x faster than Lab A run 2 (1.7 vs. 24.4 ms) for −0.010 to −0.012 nDCG@10, borderline significant. On train the gap was −0.002.
6. **Lab B's speed is good, not exceptional.** The `bm25s` library is about 25% faster still (1.28 vs. 1.72 ms on test, 0.52 vs. 0.70 on train), because it stores the index as a sparse matrix and scores whole batches of queries at once. Lab B independently found the same core idea, an inverted index with vectorized scoring.

## Honest one-line summary

> LLM-driven evolution turned a naive BM25 into one as good as a properly configured search library within a single iteration. With 200 iterations and a quality-only fitness, it added a small, not yet statistically solid gain on top (+0.014 nDCG@10 on held-out data, ≈ BM25 + a neural reranker). Rewarding speed made it rebuild the algorithm around an inverted index: 14x faster, at about the standard-BM25 quality level.

## Reproduce

```bash
caffeinate -i uv run python phase3/evaluate_all.py        # ~25 min; writes raw.csv, summary.{json,md}, the figure
PYTHONHASHSEED=0 uv run python phase3/significance.py     # ~2 min; writes significance.json
uv run python phase3/evaluate_all.py --replot             # redraw the figure only
```
