"""
Phase 3: the final comparison on the untouched SciFact TEST split.

Scores every program on both splits (train = what evolution saw, test = held
out) under several fixed PYTHONHASHSEED values. Each (program, split, seed)
runs in a fresh subprocess, because the hash seed is fixed at interpreter
start and some evolved programs break ties by set order. Latency is measured
exactly as Lab B's evaluator does: median of 3 timed retrieve() calls, each on
a fresh import of the program and fresh copies of the data. All programs run
interleaved, back to back, on the same machine, so their latencies compare.

Run (no API calls, ~15-20 min, keep the laptop plugged in and idle):
    uv run python phase3/evaluate_all.py
Writes results/phase3/{raw.csv,summary.json,summary.md,quality_vs_latency.png}.
"""

import argparse
import copy
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "phase3"
PROGRAMS = {  # name -> (path, is_evolved): evolved programs also go through the source check
    "baseline": ("openevolve_task/initial_program.py", False),
    "standard_bm25": ("phase3/standard_bm25.py", False),
    "lab_a_run1": ("results/lab_quality_only/run1_haiku_deepseek/best_program.py", True),
    "lab_a_run2": ("results/lab_quality_only/run2_haiku_sonnet/best_program.py", True),
    "lab_b": ("results/lab_quality_latency/best_program.py", True),
}
SPLITS = ["train", "test"]
SEEDS = [0, 1, 2, 3, 4]
TIMING_REPEATS = 3


def worker(program: str, split: str, evolved: bool) -> None:
    """Score one program on one split in this process; print one JSON line."""
    sys.path.insert(0, str(REPO / "openevolve_task" / "lab_quality_only"))
    import evaluator as ev  # shared helpers: data URL, source check, import, validation
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader
    from beir.retrieval.evaluation import EvaluateRetrieval

    path = str(REPO / program)
    if evolved and (msg := ev.check_source(path)):
        raise SystemExit(msg)
    data_path = util.download_and_unzip(ev.DATASET_URL, str(ev.DATA_DIR))
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split=split)

    timings, results = [], None
    for _ in range(TIMING_REPEATS):
        c, q = copy.deepcopy(corpus), copy.deepcopy(queries)
        module = ev.load_program(path)
        start = time.perf_counter()
        out = module.retrieve(c, q)
        timings.append(time.perf_counter() - start)
        results = results if results is not None else out
    results = ev.normalize_results(results, queries)
    ndcg, _m, recall, _p = EvaluateRetrieval.evaluate(qrels, results, k_values=[10, 100])
    print(json.dumps({
        "ndcg_at_10": ndcg["NDCG@10"], "recall_at_10": recall["Recall@10"],
        "recall_at_100": recall["Recall@100"],
        "latency_ms_per_query": statistics.median(timings) / len(queries) * 1000,
        "n_queries": len(queries),
    }))


def run_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:  # interleave programs within each seed: same machine state for all
        for split in SPLITS:
            for name, (path, evolved) in PROGRAMS.items():
                env = {**os.environ, "PYTHONHASHSEED": str(seed)}
                cmd = [sys.executable, __file__, "--worker", path, split] + (["--evolved"] if evolved else [])
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=REPO)
                if proc.returncode != 0:
                    raise SystemExit(f"{name} {split} seed {seed} failed:\n{proc.stderr[-2000:]}")
                m = json.loads(proc.stdout.strip().splitlines()[-1])
                rows.append({"program": name, "split": split, "seed": seed, **m})
                print(f"seed {seed} {split:5} {name:14} nDCG@10 {m['ndcg_at_10']:.4f} "
                      f"R@10 {m['recall_at_10']:.4f} {m['latency_ms_per_query']:.2f} ms", flush=True)
    with open(OUT / "raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)


def summarize(rows) -> None:
    summary = {}
    for name in PROGRAMS:
        for split in SPLITS:
            xs = [r for r in rows if r["program"] == name and r["split"] == split]
            s = {}
            for k in ["ndcg_at_10", "recall_at_10", "recall_at_100", "latency_ms_per_query"]:
                v = [r[k] for r in xs]
                s[k] = {"mean": statistics.mean(v), "min": min(v), "max": max(v), "median": statistics.median(v)}
            summary.setdefault(name, {})[split] = s
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = ["| Program | Train nDCG@10 | **Test nDCG@10** | Test Recall@10 | Test Recall@100 | Test ms/query |",
             "|---|---|---|---|---|---|"]
    for name in PROGRAMS:
        tr, te = summary[name]["train"], summary[name]["test"]
        spread = te["ndcg_at_10"]["max"] - te["ndcg_at_10"]["min"]
        lines.append(
            f"| {name} | {tr['ndcg_at_10']['mean']:.4f} | **{te['ndcg_at_10']['mean']:.4f}**"
            + (f" (±{spread / 2:.4f})" if spread > 1e-9 else "")
            + f" | {te['recall_at_10']['mean']:.4f} | {te['recall_at_100']['mean']:.4f}"
            f" | {te['latency_ms_per_query']['median']:.2f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    plot(summary)


def plot(summary) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, colour in zip(PROGRAMS, ["#888888", "#4c78a8", "#f58518", "#e45756", "#54a24b"]):
        te = summary[name]["test"]
        x, y = te["latency_ms_per_query"]["median"], te["ndcg_at_10"]["mean"]
        ax.errorbar(x, y, yerr=[[y - te["ndcg_at_10"]["min"]], [te["ndcg_at_10"]["max"] - y]],
                    fmt="o", ms=9, color=colour, capsize=4)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(8, -4), fontsize=9)
    # Published SciFact test nDCG@10, for context (not run here): BEIR paper Table 2
    # (arXiv 2104.08663) and the models' Hugging Face cards (MTEB SciFact).
    for y, label in [(0.665, "BEIR paper: BM25 (Anserini) 0.665"),
                     (0.688, "BEIR paper: BM25 + cross-encoder reranker 0.688"),
                     (0.746, "bge-large-en-v1.5 embeddings 0.746")]:
        ax.axhline(y, color="gray", ls=":", lw=1)
        ax.annotate(label, (0.02, y), xycoords=("axes fraction", "data"), xytext=(0, 3),
                    textcoords="offset points", fontsize=7.5, color="dimgray")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([1, 2, 5, 10, 20, 30])
    ax.set_xlabel("latency, ms per query (log scale; lower is better)")
    ax.set_ylabel("nDCG@10 on SciFact test (higher is better)")
    ax.set_title("SciFact test split: quality vs. latency (mean over 5 hash seeds)")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "quality_vs_latency.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, metavar=("PROGRAM", "SPLIT"))
    ap.add_argument("--evolved", action="store_true")
    ap.add_argument("--replot", action="store_true", help="redraw the figure from summary.json")
    args = ap.parse_args()
    if args.replot:
        plot(json.loads((OUT / "summary.json").read_text()))
    elif args.worker:
        worker(*args.worker, args.evolved)
    else:
        run_all()
