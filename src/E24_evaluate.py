import json
import numpy as np
import lightgbm as lgb
import train_reranker as tr
from config import CHECKPOINT_DIR, EXPERIMENT_DIR
from train_reranker import scores_to_predictions,evaluate_retrieval

root=CHECKPOINT_DIR
truth=json.load(open(root/"improvement_experiments/validation_cache/validation_ground_truth.json"))
model=lgb.Booster(model_file=str(root/"E22E_rankers/E22_E2.txt"))
results=[]

for name,path in [
    ("E23_original",root/"E22D_features"),
    ("E24_A",root/"E24_features_300"),
    ("E24_B",root/"E24_features_500")
]:
    tr.FEATURE_DIR=path
    val=tr.load_split("validation")
    items=json.load(open(path/"catalog_ids.json"))

    assert val["metadata"]["query_ids"]==truth["query_ids"]
    assert val["X"].shape[1]==model.num_feature()==58

    raw=model.predict(val["X"],raw_score=True)
    assert np.isfinite(raw).all()

    pred=scores_to_predictions(raw,val,items,top_k=200)
    m=evaluate_retrieval(pred,truth["item_ids"],
                         ks=(1,5,10,20,50,100,200))
    print(name,m,flush=True)

    if name=="E23_original":
        assert np.isclose(m["Recall@10"],.641)

    out=root/"E24_evaluation"/name
    out.mkdir(parents=True,exist_ok=True)

    np.save(out/"baseline_scores.npy",raw)

    with open(out/"baseline_rankings.json","w") as f:
        json.dump({"query_ids":truth["query_ids"],
                   "predictions":pred},f)

    results.append({"name":name,**m})

with open(EXPERIMENT_DIR/"E24_results.json","w") as f:
    json.dump(results,f,indent=2)

print("E24 EVALUATION COMPLETED")
