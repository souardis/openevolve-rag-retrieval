"""
Are the test-split differences real? Paired bootstrap over the 300 test queries.

For each pair of programs, resample queries with replacement 10,000 times and
report the mean nDCG@10 difference with a 95% interval and the share of
resamples where the first program wins. PYTHONHASHSEED is fixed so the
seed-dependent program (lab_a_run2) gives one reproducible ranking; see
summary.json for its spread across seeds.

Run: PYTHONHASHSEED=0 uv run python phase3/significance.py
Writes results/phase3/significance.json.
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytrec_eval

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "openevolve_task" / "lab_quality_only"))
import evaluator as ev  # noqa: E402
from beir import util  # noqa: E402
from beir.datasets.data_loader import GenericDataLoader  # noqa: E402

PROGRAMS = {
    "baseline": "openevolve_task/initial_program.py",
    "standard_bm25": "phase3/standard_bm25.py",
    "lab_a_run1": "results/lab_quality_only/run1_haiku_deepseek/best_program.py",
    "lab_a_run2": "results/lab_quality_only/run2_haiku_sonnet/best_program.py",
    "lab_b": "results/lab_quality_latency/best_program.py",
}
PAIRS = [("lab_a_run2", "standard_bm25"), ("lab_b", "standard_bm25"), ("lab_a_run1", "standard_bm25"),
         ("lab_a_run2", "lab_b"), ("lab_b", "baseline")]

data_path = util.download_and_unzip(ev.DATASET_URL, str(ev.DATA_DIR))
corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")
qids = sorted(queries)
per_query = {}
for name, path in PROGRAMS.items():
    run = ev.normalize_results(ev.load_program(str(REPO / path)).retrieve(copy.deepcopy(corpus), copy.deepcopy(queries)), queries)
    scores = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"}).evaluate(run)
    per_query[name] = np.array([scores.get(q, {}).get("ndcg_cut_10", 0.0) for q in qids])
    print(f"{name:14} nDCG@10 {per_query[name].mean():.4f}")

rng = np.random.default_rng(0)
idx = rng.integers(0, len(qids), size=(10_000, len(qids)))
out = {}
for a, b in PAIRS:
    d = per_query[a] - per_query[b]
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out[f"{a} - {b}"] = {"mean_diff": float(d.mean()), "ci95": [float(lo), float(hi)],
                          "p_first_better": float((boots > 0).mean()),
                          "queries_better": int((d > 0).sum()), "queries_worse": int((d < 0).sum())}
    print(f"{a:11} - {b:14} {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
          f"P(>0) {(boots > 0).mean():.3f}  better/worse on {(d > 0).sum()}/{(d < 0).sum()} queries")
(REPO / "results" / "phase3" / "significance.json").write_text(json.dumps(out, indent=2) + "\n")
