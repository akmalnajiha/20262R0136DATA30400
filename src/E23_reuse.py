import json
import numpy as np
from config import CHECKPOINT_DIR

root = CHECKPOINT_DIR/"improvement_experiments"
out = CHECKPOINT_DIR/"E23_enhanced"

base = json.load(open(out/"baseline_rankings.json"))
caches = []

for name in ["validation_cache","E18_final_fusion"]:
    p = root/name
    d = json.load(open(p/"cross_encoder_scored_candidates.json"))
    s = np.load(p/"cross_encoder_scores.npy")
    assert d["query_ids"] == base["query_ids"]
    assert s.shape == (2000,100)
    caches.append((d["predictions"],s))

scores = np.full((2000,100),np.nan,dtype=np.float32)
missing = []

for i,row in enumerate(base["predictions"]):
    lookup = {}
    for predictions,s in reversed(caches):
        lookup.update(dict(zip(predictions[i],s[i])))

    for j,item in enumerate(row[:100]):
        if item in lookup:
            scores[i,j] = lookup[item]
        else:
            missing.append({
                "query_id":base["query_ids"][i],
                "item_id":item,
                "row":i,"column":j
            })

assert np.isnan(scores).sum() == len(missing)
np.save(out/"partial_ce_scores.npy",scores)

with open(out/"missing_pairs.json","w") as f:
    json.dump(missing,f)

print("Reused scores:",np.isfinite(scores).sum())
print("Missing pairs:",len(missing))
print("Reuse percentage:",100*np.isfinite(scores).mean())
print("E23 CACHE READY")
