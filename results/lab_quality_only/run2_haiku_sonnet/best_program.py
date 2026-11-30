from rank_bm25 import BM25Okapi


# EVOLVE-BLOCK-START
def retrieve(corpus: dict, queries: dict) -> dict:
    doc_ids = list(corpus.keys())
    stop = {"a", "an", "the", "of", "in", "on", "and", "or", "to", "for", "with",
            "by", "is", "are", "was", "were", "be", "as", "at", "from", "that",
            "this", "it", "its", "which", "than", "not", "no", "we", "our",
            "these", "those", "has", "have", "had", "been", "also", "can",
            "may", "but", "their", "there", "such", "into", "between"}

    def tok(text):
        clean = "".join(c if c.isalnum() else " " for c in text.lower())
        out = []
        for w in clean.split():
            if w in stop:
                continue
            if len(w) > 4 and w.endswith("ies"):
                w = w[:-3] + "y"
            elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
                w = w[:-1]
            if len(w) > 6 and w.endswith("ing"):
                w = w[:-3]
            elif len(w) > 5 and w.endswith("ed"):
                w = w[:-2]
            if len(w) > 4 and w.endswith("e"):
                w = w[:-1]
            out.append(w)
        return out

    def bigrams(toks):
        return [toks[i] + "_" + toks[i + 1] for i in range(len(toks) - 1)]

    tokenized_corpus = [
        tok(corpus[doc_id]["title"] + " " + corpus[doc_id]["title"] + " " + corpus[doc_id]["text"])
        for doc_id in doc_ids
    ]
    bm25 = BM25Okapi(tokenized_corpus, k1=1.2, b=0.6)
    bm25_bi = BM25Okapi([bigrams(t) or ["_"] for t in tokenized_corpus], k1=1.5, b=0.6)
    bm25_t = BM25Okapi([tok(corpus[d]["title"]) or ["_"] for d in doc_ids], k1=1.5, b=0.6)

    results = {}
    for qid, query_text in queries.items():
        tokenized_query = tok(query_text)
        uq = list(dict.fromkeys(tokenized_query))
        scores = bm25.get_scores(uq)
        bq = list(dict.fromkeys(bigrams(tokenized_query)))
        if bq:
            scores = scores + 0.2 * bm25_bi.get_scores(bq)
        if uq:
            scores = scores + 0.1 * bm25_t.get_scores(uq)
        # Pseudo-relevance feedback: expand the query with terms that recur
        # across the top-3 first-pass documents (idf is applied by BM25).
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
        counts = {}
        for i in top_idx:
            for w in set(tokenized_corpus[i]):
                counts[w] = counts.get(w, 0) + 1
        qset = set(tokenized_query)
        exp = [w for w, c in sorted(counts.items(), key=lambda kv: -kv[1])
               if c >= 2 and w not in qset][:5]
        if exp:
            scores = scores + 0.3 * bm25.get_scores(exp)
        top_docs = sorted(zip(doc_ids, scores), key=lambda pair: pair[1], reverse=True)[:100]
        results[qid] = {doc_id: float(score) for doc_id, score in top_docs}

    return results
# EVOLVE-BLOCK-END