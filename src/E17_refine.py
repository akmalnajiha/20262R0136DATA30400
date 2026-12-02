import json
import numpy as np
from config import CHECKPOINT_DIR, EXPERIMENT_DIR
from preprocess import load_datasets, prepare_catalog, prepare_queries
from split_data import create_validation_split
from train_reranker import load_split, normalize_scores, scores_to_predictions
from evaluate import evaluate_retrieval

catalog, train, _ = load_datasets()
_, val = create_validation_split(train)
items, _ = prepare_catalog(catalog)
query_ids, _ = prepare_queries(val)
truth = [q["item_id"] for q in val]
data = load_split("validation")
assert list(query_ids) == data["metadata"]["query_ids"]
offsets = data["offsets"]

out = CHECKPOINT_DIR/"E17_score_fusion"
lgb = np.load(out/"original_lgb_scores.npy")
S = np.load(out/"dense_scores.npy")
dense = normalize_scores(S[2],offsets)

results = []
best = None
ks = (1,5,10,20,50,100,200)

for w in np.arange(.25,.501,.01):
    scores = (1-w)*lgb+w*dense
    pred = scores_to_predictions(scores,data,items)
    m = evaluate_retrieval(pred,truth,ks=ks)
    r = {"dense_weight":round(float(w),2),**m}
    results.append(r)
    if best is None or r["Recall@10"] > best["Recall@10"]:
        best = r
        np.save(out/"best_combined_scores.npy",scores)
        with open(out/"best_predictions.json","w") as f:
            json.dump({"query_ids":list(query_ids),"predictions":pred},f)

results.sort(key=lambda x:x["Recall@10"],reverse=True)
for r in results[:10]:
    print(r)

with open(out/"best_configuration.json","w") as f:
    json.dump(best,f,indent=2)

with open(EXPERIMENT_DIR/"E17_refined_results.json","w") as f:
    json.dump(results,f,indent=2)

print("BEST:",best)
print("E17 REFINEMENT COMPLETED")
