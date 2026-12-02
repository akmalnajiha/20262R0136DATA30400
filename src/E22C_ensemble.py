import json
import numpy as np
from itertools import combinations
from config import CHECKPOINT_DIR, EXPERIMENT_DIR
from train_reranker import (
    load_split, normalize_scores,
    scores_to_predictions, evaluate_retrieval
)

root = CHECKPOINT_DIR
val = load_split("validation")
offsets = val["offsets"]
items = json.load(open(root/"reranker_features/catalog_ids.json"))
truth = json.load(open(root/"improvement_experiments/validation_cache/validation_ground_truth.json"))
assert val["metadata"]["query_ids"] == truth["query_ids"]

out = root/"E22C_ensemble"
out.mkdir(parents=True,exist_ok=True)

scores = {}
for name in ["A_conservative","B_balanced","C_complex"]:
    s = np.load(root/"lightgbm_reranker"/f"{name}_val_scores.npy")
    scores[name] = normalize_scores(s,offsets)

for name in ["E22_A1","E22_A2","E22_A3",
             "E22_A4","E22_B1","E22_B2"]:
    s = np.load(root/"E22_rankers"/f"{name}_val_scores.npy")
    scores[name] = normalize_scores(s,offsets)

rrf = normalize_scores(val["X"][:,6],offsets)
assert all(len(s)==len(val["y"]) for s in scores.values())
print("Models loaded:",len(scores))

def evaluate(s):
    pred = scores_to_predictions(s,val,items,top_k=200)
    return evaluate_retrieval(
        pred,truth["item_ids"],
        ks=(1,5,10,20,50,100,200)
    )

results = []
best_recall = -1
best_scores = None

def test(names,weights,s):
    global best_recall,best_scores
    for rw in [0,.05,.1,.2]:
        fused = (1-rw)*s+rw*rrf
        m = evaluate(fused)
        r = {"models":names,"weights":weights,
             "rrf_weight":rw,**m}
        results.append(r)
        if m["Recall@10"] > best_recall:
            best_recall = m["Recall@10"]
            best_scores = fused.copy()

from tqdm import tqdm

for name,s in scores.items():
    test([name],[1.0],s)

names = ["A_conservative","B_balanced",
         "E22_A2","E22_A3","E22_A4"]

for a,b in tqdm(list(combinations(names,2))):
    for w in [.25,.5,.75]:
        test([a,b],[w,1-w],
             w*scores[a]+(1-w)*scores[b])

for group in combinations(names,3):
    s = np.mean([scores[n] for n in group],axis=0)
    test(list(group),[1/3]*3,s)

test(names,[.2]*5,
     np.mean([scores[n] for n in names],axis=0))

results.sort(key=lambda r:r["Recall@10"],reverse=True)

for r in results[:15]:
    print(r)

np.save(out/"best_combined_scores.npy",best_scores)

pred = scores_to_predictions(
    best_scores,val,items,top_k=200
)

for path,obj in [
    (out/"best_configuration.json",results[0]),
    (out/"best_predictions.json",{
        "query_ids":truth["query_ids"],
        "predictions":pred}),
    (EXPERIMENT_DIR/"E22C_results.json",results)
]:
    with open(path,"w") as f:
        json.dump(obj,f,indent=2)

print("BEST:",results[0])
print("E22C COMPLETED")
