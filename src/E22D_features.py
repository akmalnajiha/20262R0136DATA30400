import re
import numpy as np
from collections import Counter
from bm25_retrieval import BM25Retriever
from preprocess import clean_text, prepare_catalog
from extract_reranker_features import tokenize

NEW_NAMES = [
    "bm25_score","bm25_gap","bm25_zscore",
    "idf_title_coverage","idf_store_coverage",
    "numeric_matches","numeric_coverage","numeric_conflict",
]

for prefix in ["review_word","review_char","review_bm25"]:
    NEW_NAMES += [
        prefix+"_"+s
        for s in ["max","mean","min","std","median"]
    ]

NEW_NAMES += ["rare_title_overlap"]
assert len(NEW_NAMES)==24

def initialize(catalog, catalog_ids, metadata):
    ids,docs = prepare_catalog(catalog)
    assert list(ids)==list(catalog_ids)
    bm = BM25Retriever(k1=1.5,b=.75)
    bm.fit(ids,docs)

    df = Counter()
    for p in metadata.values():
        df.update(p["title_tokens"] | p["store_tokens"])

    n = len(catalog_ids)
    idf = {t:np.log1p((n-f+.5)/(f+.5))
           for t,f in df.items()}
    rare = np.percentile(list(idf.values()),75)
    return bm,idf,rare

def stats(s):
    return np.column_stack([
        s.max(axis=1),
        s.mean(axis=1),
        s.min(axis=1),
        s.std(axis=1),
        np.median(s,axis=1)
    ])

def numeric(tokens):
    return {t for t in tokens if any(c.isdigit() for c in t)}

def weighted_coverage(q,p,idf):
    total = sum(idf.get(t,0) for t in p)
    return sum(idf.get(t,0) for t in q&p)/total if total else 0

def extract_extra(query,query_text,candidates,indices,
                  metadata,word,char,resources):
    bm,idf,rare = resources
    n = len(candidates)
    X = np.zeros((n,24),dtype=np.float32)
    qtokens = set(tokenize(query_text))
    qnums = numeric(qtokens)

    q = bm.vectorizer.transform([query_text])
    q.data = np.log1p(q.data)
    s = (bm.bm25_matrix[indices] @ q.T).toarray().ravel()

    X[:,0] = s
    X[:,1] = s-s.max()
    X[:,2] = (s-s.mean())/s.std() if s.std()>1e-8 else 0

    for i,item in enumerate(candidates):
        p = metadata[item]
        title = p["title_tokens"]
        store = p["store_tokens"]
        pnums = numeric(title)

        X[i,3] = weighted_coverage(qtokens,title,idf)
        X[i,4] = weighted_coverage(qtokens,store,idf)
        X[i,5] = len(qnums&pnums)
        X[i,6] = len(qnums&pnums)/max(1,len(pnums))
        X[i,7] = float(bool(qnums and pnums and not qnums&pnums))
        X[i,23] = sum(idf.get(t,0)>=rare for t in qtokens&title)

    reviews = [clean_text(r.get("text",""))
               for r in query["reviews"]]
    assert len(reviews)==5

    for j,model in enumerate([word,char]):
        q = model.vectorizer.transform(reviews)
        s = (model.product_matrix[indices] @ q.T).toarray()
        start = 8+5*j
        X[:,start:start+5] = stats(s)

    q = bm.vectorizer.transform(reviews)
    q.data = np.log1p(q.data)
    s = (bm.bm25_matrix[indices] @ q.T).toarray()
    X[:,18:23] = stats(s)

    assert np.isfinite(X).all()
    return X
