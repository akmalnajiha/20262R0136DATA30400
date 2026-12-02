import json
import numpy as np
from config import CHECKPOINT_DIR, EXPERIMENT_DIR
from optimize_score_fusion import normalize_matrix

root = CHECKPOINT_DIR/"improvement_experiments"
old = root/"validation_cache"
e03 = root/"E03_score_fusion"
e18 = root/"E18_final_fusion"
out = root/"E18B_fusion"
out.mkdir(parents=True,exist_ok=True)

base = json.load(open(old/"cross_encoder_scored_candidates.json"))
truth = json.load(open(old/"validation_ground_truth.json"))
ce = np.load(old/"cross_encoder_scores.npy")
lgb = np.load(e03/"aligned_lightgbm_combined.npy")

assert base["query_ids"] == truth["query_ids"]
assert ce.shape == lgb.shape == (2000,100)

norm = lambda x: normalize_matrix(x,"minmax")
rank = np.argsort(np.argsort(-ce,axis=1,kind="stable"),
                  axis=1,kind="stable")+1
br = np.arange(1,101)[None,:]

rf = norm(.43/(15+rank)+.57/(15+br))
sf = norm(.38*norm(ce)+.62*norm(lgb))
original = .5*rf+.5*sf

items = np.asarray(base["predictions"])
target = np.asarray(truth["item_ids"])

def evaluate(s):
    order = np.argsort(-s,axis=1,kind="stable")
    hits = np.take_along_axis(items==target[:,None],order,axis=1)
    return {f"Recall@{k}":float(hits[:,:k].any(1).mean())
            for k in [1,5,10,20,50,100]}

print("Original E03:",evaluate(original))
assert np.isclose(evaluate(original)["Recall@10"],.683)

from preprocess import load_datasets, prepare_catalog
from train_reranker import load_split

catalog,_,_ = load_datasets()
catalog_ids,_ = prepare_catalog(catalog)
data = load_split("validation")

assert data["metadata"]["query_ids"] == base["query_ids"]

raw = np.load(CHECKPOINT_DIR/"E17_score_fusion"/"best_combined_scores.npy")
dense = np.load(CHECKPOINT_DIR/"E17_score_fusion"/"dense_scores.npy")
assert len(raw) == dense.shape[1] == len(data["product_indices"])

aligned = np.zeros_like(ce)
aligned_e14 = np.zeros_like(ce)

for i,row in enumerate(base["predictions"]):
    a,b = data["offsets"][i:i+2]
    ids = data["product_indices"][a:b]
    lookup = {catalog_ids[int(j)]:a+k for k,j in enumerate(ids)}
    pos = [lookup[x] for x in row]
    aligned[i] = raw[pos]
    aligned_e14[i] = dense[2,pos]

assert np.isfinite(aligned).all()
assert np.isfinite(aligned_e14).all()
print("E17 and E14 score alignment: VERIFIED")

results = []
signals = {
    "E17_combined":norm(aligned),
    "E14_similarity":norm(aligned_e14)
}

for name,s in signals.items():
    for w in np.arange(0,.401,.01):
        fused = (1-w)*original+w*s
        results.append({
            "signal":name,
            "weight":round(float(w),2),
            **evaluate(fused)
        })

results.sort(key=lambda x:x["Recall@10"],reverse=True)
for r in results[:15]:
    print(r)

best = results[0]

with open(out/"best_configuration.json","w") as f:
    json.dump(best,f,indent=2)

with open(EXPERIMENT_DIR/"E18B_results.json","w") as f:
    json.dump(results,f,indent=2)

print("BEST:",best)
print("E18B COMPLETED")
