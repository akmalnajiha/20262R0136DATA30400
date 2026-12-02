import json
import numpy as np
from config import CHECKPOINT_DIR, EXPERIMENT_DIR
from preprocess import load_datasets, prepare_catalog
from train_reranker import load_split
from optimize_score_fusion import normalize_matrix

root = CHECKPOINT_DIR/"improvement_experiments"
out = CHECKPOINT_DIR/"E23_enhanced"
base = json.load(open(out/"baseline_rankings.json"))
ce = np.load(out/"cross_encoder_scores.npy")
truth = json.load(open(root/"validation_cache"/"validation_ground_truth.json"))

assert base["query_ids"] == truth["query_ids"]
assert ce.shape == (2000,100)

catalog, _, _ = load_datasets()
items, _ = prepare_catalog(catalog)
import train_reranker as tr
tr.FEATURE_DIR = CHECKPOINT_DIR/"E22D_features"
data = load_split("validation")
assert data["metadata"]["query_ids"] == base["query_ids"]

raw = np.load(out/"baseline_scores.npy")
aligned = np.zeros_like(ce)

for i,row in enumerate(base["predictions"]):
    a,b = data["offsets"][i:i+2]
    ids = data["product_indices"][a:b]
    lookup = {items[int(j)]:v for j,v in zip(ids,raw[a:b])}
    aligned[i] = [lookup[x] for x in row[:100]]

assert np.isfinite(aligned).all()
np.save(out/"aligned_E23_scores.npy",aligned)
print("E23 score alignment: VERIFIED")

candidates = np.asarray([r[:100] for r in base["predictions"]])
target = np.asarray(truth["item_ids"])
match = candidates == target[:,None]

def evaluate(scores):
    order = np.argsort(-scores,axis=1,kind="stable")
    hits = np.take_along_axis(match,order,axis=1)
    return {f"Recall@{k}":float(hits[:,:k].any(1).mean())
            for k in [1,5,10,20,50,100]}

norm = lambda x: normalize_matrix(x,"minmax")

ce_rank = np.argsort(np.argsort(-ce,axis=1,kind="stable"),
                     axis=1,kind="stable")+1
base_rank = np.arange(1,101)[None,:]

print("E23 baseline:",evaluate(aligned))
assert np.isclose(evaluate(aligned)["Recall@10"],.641)

def fuse(k,rw,sw,mix):
    rank = norm(rw/(k+ce_rank)+(1-rw)/(k+base_rank))
    score = norm(sw*norm(ce)+(1-sw)*norm(aligned))
    return mix*score+(1-mix)*rank

fixed = evaluate(fuse(15,.43,.38,.5))
print("===== E03 FIXED PARAMETERS =====")
print(fixed)

results = []
for k in [5,10,15,20,30]:
    for rw in [.3,.4,.43,.5,.6,.7]:
        for sw in [.2,.3,.38,.4,.5,.6,.7]:
            for mix in [0,.25,.5,.75,1]:
                m = evaluate(fuse(k,rw,sw,mix))
                results.append({
                    "rrf_k":k,"rank_ce_weight":rw,
                    "score_ce_weight":sw,"score_mix":mix,
                    **m
                })

results.sort(key=lambda x:x["Recall@10"],reverse=True)

print("===== TOP 15 CONFIGURATIONS =====")
for r in results[:15]:
    print(r)

best = results[0]
with open(out/"best_configuration.json","w") as f:
    json.dump(best,f,indent=2)

with open(EXPERIMENT_DIR/"E23_fusion_results.json","w") as f:
    json.dump(results,f,indent=2)

print("BEST:",best)
print("E23 OPTIMIZATION COMPLETED")
