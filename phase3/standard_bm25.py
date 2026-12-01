"""
Reference row for Phase 3: "standard" BM25 the way search engines ship it,
not evolved and not tuned on SciFact.

bm25s with method="lucene" reproduces Lucene/Elasticsearch BM25 scoring;
k1=1.2, b=0.75 are Lucene's defaults. English stopwords + Snowball stemmer,
title and abstract concatenated into one field. BEIR's published SciFact BM25
baseline uses Elasticsearch with separate title/text fields, so expect a
number close to it, not identical.
"""

import bm25s
import Stemmer


def retrieve(corpus: dict, queries: dict) -> dict:
    doc_ids = list(corpus.keys())
    stemmer = Stemmer.Stemmer("english")
    texts = [corpus[d]["title"] + " " + corpus[d]["text"] for d in doc_ids]
    retriever = bm25s.BM25(method="lucene", k1=1.2, b=0.75)
    retriever.index(bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False),
                    show_progress=False)

    qids = list(queries.keys())
    q_tokens = bm25s.tokenize([queries[q] for q in qids], stopwords="en", stemmer=stemmer,
                              show_progress=False)
    idx, scores = retriever.retrieve(q_tokens, k=min(100, len(doc_ids)), show_progress=False)
    results = {}
    for row, qid in enumerate(qids):
        results[qid] = {doc_ids[i]: float(s) for i, s in zip(idx[row], scores[row])}
    return results
