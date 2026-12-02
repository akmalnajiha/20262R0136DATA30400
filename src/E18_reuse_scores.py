import json
import numpy as np
from config import CHECKPOINT_DIR

base = CHECKPOINT_DIR/"improvement_experiments"
old = base/"validation_cache"
new = CHECKPOINT_DIR/"E17_score_fusion"
out = base/"E18_final_fusion"
out.mkdir(parents=True,exist_ok=True)

a = json.load(open(old/"cross_encoder_scored_candidates.json"))
b = json.load(open(new/"best_predictions.json"))
s = np.load(old/"cross_encoder_scores.npy")

assert a["query_ids"] == b["query_ids"]
assert s.shape == (2000,100)

scores = np.full((2000,100),np.nan,dtype=np.float32)
missing = []

for i,(old_ids,new_ids) in enumerate(zip(a["predictions"],b["predictions"])):
    lookup = dict(zip(old_ids,s[i]))
    for j,item in enumerate(new_ids[:100]):
        if item in lookup:
            scores[i,j] = lookup[item]
        else:
            missing.append({
                "query_id":b["query_ids"][i],
                "item_id":item,
                "row":i,
                "column":j
            })

assert len(missing) == 24012
assert np.isnan(scores).sum() == len(missing)

np.save(out/"partial_ce_scores.npy",scores)

with open(out/"missing_pairs.json","w") as f:
    json.dump(missing,f)

with open(out/"baseline_rankings.json","w") as f:
    json.dump(b,f)

print("Reused scores:",np.isfinite(scores).sum())
print("Missing scores:",len(missing))
print("E18 PARTIAL CACHE READY")
