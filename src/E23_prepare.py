import json
import numpy as np
import train_reranker as tr
from config import CHECKPOINT_DIR
from train_reranker import scores_to_predictions,evaluate_retrieval

root=CHECKPOINT_DIR
tr.FEATURE_DIR=root/"E22D_features"
val=tr.load_split("validation")
items=json.load(open(tr.FEATURE_DIR/"catalog_ids.json"))
truth=json.load(open(root/"improvement_experiments/validation_cache/validation_ground_truth.json"))
assert val["metadata"]["query_ids"]==truth["query_ids"]

out=root/"E23_enhanced"
out.mkdir(parents=True,exist_ok=True)

raw=np.load(root/"E22E_rankers/E22_E2_val_scores.npy")
assert len(raw)==len(val["y"])
assert np.isfinite(raw).all()

pred=scores_to_predictions(raw,val,items,top_k=200)
m=evaluate_retrieval(pred,truth["item_ids"],
                     ks=(1,5,10,20,50,100,200))
print("Enhanced baseline:",m)
assert np.isclose(m["Recall@10"],.641)

with open(out/"baseline_rankings.json","w") as f:
    json.dump({"query_ids":truth["query_ids"],
               "predictions":pred},f)

np.save(out/"baseline_scores.npy",raw)

cache=root/"improvement_experiments/validation_cache"
old=json.load(open(cache/"cross_encoder_scored_candidates.json"))
assert old["query_ids"]==truth["query_ids"]

hits=sum(len(set(a)&set(b[:100]))
         for a,b in zip(old["predictions"],pred))

print("Reusable CE scores:",hits)
print("New CE pairs required:",200000-hits)
print("Reuse percentage:",100*hits/200000)
print("E23 PREPARATION COMPLETED")
