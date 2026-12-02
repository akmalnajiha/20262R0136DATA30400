import json
import numpy as np
from config import CHECKPOINT_DIR

root=CHECKPOINT_DIR
cache=root/"improvement_experiments"

paths=[
    cache/"validation_cache",
    cache/"E18_final_fusion",
    root/"E23_enhanced"
]

caches=[]
for p in paths:
    d=json.load(open(p/"cross_encoder_scored_candidates.json"))
    s=np.load(p/"cross_encoder_scores.npy")
    assert s.shape==(2000,100)
    caches.append((d,s))

for name in ["E24_A","E24_B"]:
    out=root/"E24_evaluation"/name
    base=json.load(open(out/"baseline_rankings.json"))
    scores=np.full((2000,100),np.nan,dtype=np.float32)
    missing=[]

    for d,s in caches:
        assert d["query_ids"]==base["query_ids"]

    for i,row in enumerate(base["predictions"]):
        lookup={}
        for d,s in reversed(caches):
            lookup.update(dict(zip(d["predictions"][i],s[i])))

        for j,item in enumerate(row[:100]):
            if item in lookup:
                scores[i,j]=lookup[item]
            else:
                missing.append({
                    "query_id":base["query_ids"][i],
                    "item_id":item,"row":i,"column":j
                })

    assert np.isnan(scores).sum()==len(missing)
    np.save(out/"partial_ce_scores.npy",scores)

    with open(out/"missing_pairs.json","w") as f:
        json.dump(missing,f)

    print(name)
    print("Reused:",np.isfinite(scores).sum())
    print("Missing:",len(missing))
    print("Reuse percentage:",100*np.isfinite(scores).mean())

print("E24 CACHE PREPARATION COMPLETED")
