import json
import time
import joblib
import numpy as np
from tqdm import tqdm
from numpy.lib.format import open_memmap
from threadpoolctl import threadpool_limits
from config import CHECKPOINT_DIR,set_seed
from preprocess import load_datasets,prepare_queries
from extract_reranker_features import prepare_product_metadata
from E22D_features import NEW_NAMES,initialize,extract_extra

set_seed()
start=time.time()
root=CHECKPOINT_DIR
old=root/"test_features"
out=root/"E25_test_features"
out.mkdir(parents=True,exist_ok=True)

meta=json.load(open(old/"metadata.json"))
items=json.load(open(old/"catalog_ids.json"))
X=np.load(old/"features.npy",mmap_mode="r")
indices=np.load(old/"product_indices.npy",mmap_mode="r")
groups=np.load(old/"groups.npy")
offsets=np.r_[0,np.cumsum(groups,dtype=np.int64)]

assert meta["complete"]
assert X.shape==(len(indices),34)
assert offsets[-1]==len(X)

catalog,_,test=load_datasets()
qids,texts=prepare_queries(test)
assert list(qids)==meta["query_ids"]
assert len(qids)==19858

word=joblib.load(root/"reranker_candidates/word_tfidf_index.joblib")
char=joblib.load(root/"reranker_candidates/char_tfidf_index.joblib")

assert list(word.item_ids)==items
assert list(char.item_ids)==items

metadata=prepare_product_metadata(catalog)
resources=initialize(catalog,items,metadata)

names=meta["feature_names"]+NEW_NAMES
trainmeta=json.load(open(root/"E22D_features/train/metadata.json"))
assert names==trainmeta["feature_names"]
assert len(names)==58

print("FEATURE SCHEMA VERIFIED")

import os
limit=int(os.environ.get("E25_LIMIT",len(test)))
assert 0<limit<=len(test)

if limit<len(test):
    out=root/"E25_test_features_smoke"
    out.mkdir(parents=True,exist_ok=True)

marker=out/"metadata.json"
if marker.exists():
    marker.unlink()

n=int(offsets[limit])
Y=open_memmap(out/"features.npy",mode="w+",
              dtype=np.float32,shape=(n,58))

with threadpool_limits(limits=1):
    for i in tqdm(range(limit),desc="Enhanced test features"):
        a,b=offsets[i:i+2]
        idx=indices[a:b]
        candidates=[items[int(j)] for j in idx]

        Y[a:b,:34]=X[a:b]
        Y[a:b,34:]=extract_extra(
            test[i],texts[i],candidates,idx,
            metadata,word,char,resources
        )

        assert np.isfinite(Y[a:b]).all()

        if (i+1)%500==0:
            Y.flush()

Y.flush()

np.save(out/"groups.npy",groups[:limit])
np.save(out/"product_indices.npy",indices[:n])

json.dump(items,open(out/"catalog_ids.json","w"))

meta.update({
    "query_ids":list(qids[:limit]),
    "query_count":limit,
    "candidate_pairs":n,
    "feature_names":names,
    "feature_count":58,
    "smoke_test":limit<len(test),
    "complete":True,
    "runtime_seconds":time.time()-start
})

json.dump(meta,open(marker,"w"),indent=2)

print("Queries:",limit)
print("Feature matrix:",Y.shape)
print("Runtime:",time.time()-start)
print("E25 ENHANCED TEST FEATURES COMPLETED")
