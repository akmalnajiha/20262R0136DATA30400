import json
import numpy as np
import lightgbm as lgb
import train_reranker as tr
from config import CHECKPOINT_DIR, EXPERIMENT_DIR
from train_reranker import normalize_scores, scores_to_predictions
from train_reranker import evaluate_retrieval

root = CHECKPOINT_DIR
truth = json.load(open(root/"improvement_experiments/validation_cache/validation_ground_truth.json"))
model = lgb.Booster(model_file=str(
    root/"lightgbm_reranker/A_conservative.txt"
))
original_dir = tr.FEATURE_DIR
results = []

for name,path in [
    ("original",original_dir),
    ("E21_A",root/"E21_features_300"),
    ("E21_B",root/"E21_features_500")
]:
    tr.FEATURE_DIR = path
    data = tr.load_split("validation")
    items = json.load(open(path/"catalog_ids.json"))
    assert data["metadata"]["query_ids"] == truth["query_ids"]
    assert data["X"].shape[1] == model.num_feature()

    raw = model.predict(data["X"])
    assert np.isfinite(raw).all()

    offsets = data["offsets"]
    rrf = data["X"][:,6]

    scores = (
        .9*normalize_scores(raw,offsets)
        + .1*normalize_scores(rrf,offsets)
    )

    pred = scores_to_predictions(
        scores,data,items,top_k=200
    )
    metrics = evaluate_retrieval(
        pred,truth["item_ids"],
        ks=(1,5,10,20,50,100,200)
    )
    print(name,metrics,flush=True)

    if name == "original":
        assert np.isclose(metrics["Recall@10"],.6215)

    out = root/"E21_evaluation"/name
    out.mkdir(parents=True,exist_ok=True)

    np.save(out/"raw_scores.npy",raw)
    np.save(out/"combined_scores.npy",scores)

    with open(out/"predictions.json","w") as f:
        json.dump({
            "query_ids":truth["query_ids"],
            "predictions":pred
        },f)

    results.append({"name":name,**metrics})

with open(EXPERIMENT_DIR/"E21_results.json","w") as f:
    json.dump(results,f,indent=2)

print("E21 EVALUATION COMPLETED")
