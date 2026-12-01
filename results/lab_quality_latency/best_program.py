from rank_bm25 import BM25Okapi


# EVOLVE-BLOCK-START
def retrieve(corpus: dict, queries: dict) -> dict:
    doc_ids = list(corpus.keys())
    stop = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
            "were", "with", "this", "these", "than", "which", "has", "have"}

    import re
    import math
    from collections import Counter
    import numpy as np

    tok_re = re.compile(r"[^\W_]+")

    def tokenize(s):
        out = []
        for t in tok_re.findall(s.lower()):
            if t in stop:
                continue
            # "studies" -> "study"
            if len(t) > 4 and t.endswith("ies"):
                t = t[:-3] + "y"
            # light plural stripping, keep "class", "across"
            elif len(t) > 3 and t[-1] == "s" and t[-2] != "s":
                t = t[:-1]
            # "treated" -> "treat", "increasing" -> "increas"; avoid "need"/"proceed"
            elif len(t) > 4 and t.endswith("ing"):
                t = t[:-3]
            elif len(t) > 4 and t.endswith("ed") and not t.endswith("eed"):
                t = t[:-2]
            # trailing silent 'e': "increase" -> "increas", matching "increasing"
            if len(t) > 4 and t.endswith("e"):
                t = t[:-1]
            out.append(t)
        return out

    k1, b = 1.2, 0.6
    n_docs = len(doc_ids)
    dl = np.zeros(n_docs, dtype=np.float64)
    post = {}
    for i, doc_id in enumerate(doc_ids):
        d = corpus[doc_id]
        toks = tokenize((d["title"] + " ") * 3 + d["text"])
        dl[i] = len(toks)
        for t, c in Counter(toks).items():
            p = post.get(t)
            if p is None:
                p = post[t] = ([], [])
            p[0].append(i)
            p[1].append(c)

    avgdl = dl.mean() if n_docs else 1.0
    norm = k1 * (1.0 - b + b * dl / avgdl)

    # Okapi idf with epsilon floor for negative values (as in rank_bm25)
    idf = {}
    neg = []
    total = 0.0
    for t, p in post.items():
        n = len(p[0])
        v = math.log(n_docs - n + 0.5) - math.log(n + 0.5)
        idf[t] = v
        total += v
        if v < 0:
            neg.append(t)
    floor = 0.1 * (total / max(len(idf), 1))
    for t in neg:
        idf[t] = floor

    cache = {}

    def term_weights(t):
        w = cache.get(t)
        if w is None:
            docs = np.asarray(post[t][0], dtype=np.int64)
            tf = np.asarray(post[t][1], dtype=np.float64)
            w = (docs, idf[t] * tf * (k1 + 1.0) / (tf + norm[docs]))
            cache[t] = w
        return w

    results = {}
    k = min(100, n_docs)
    for qid, query_text in queries.items():
        scores = np.zeros(n_docs, dtype=np.float64)
        for t in set(tokenize(query_text)):
            if t in post:
                docs, w = term_weights(t)
                scores[docs] += w
        if k > 0:
            idx = np.argpartition(-scores, k - 1)[:k]
            idx = idx[np.argsort(-scores[idx])]
            results[qid] = {doc_ids[i]: float(scores[i]) for i in idx}
        else:
            results[qid] = {}

    return results
# EVOLVE-BLOCK-END