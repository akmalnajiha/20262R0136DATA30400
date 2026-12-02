import json
import time
import numpy as np
import lightgbm as lgb
from config import CHECKPOINT_DIR, EXPERIMENT_DIR, set_seed
from train_reranker import (
    load_split, prepare_training_data,
    normalize_scores, scores_to_predictions,
    evaluate_retrieval
)

set_seed()
out = CHECKPOINT_DIR/"E22_rankers"
out.mkdir(parents=True,exist_ok=True)

train = load_split("train")
val = load_split("validation")
X,y,groups = prepare_training_data(train)

items = json.load(open(
    CHECKPOINT_DIR/"reranker_features/catalog_ids.json"
))
truth = json.load(open(
    CHECKPOINT_DIR/"improvement_experiments/validation_cache/validation_ground_truth.json"
))

assert val["metadata"]["query_ids"] == truth["query_ids"]
offsets = val["offsets"]
rrf = normalize_scores(val["X"][:,6],offsets)

print("Training shape:",X.shape)
print("Validation shape:",val["X"].shape)

def recall10(pred,dataset):
    labels = dataset.get_label()
    hits = 0
    for a,b in zip(offsets[:-1],offsets[1:]):
        order = np.argsort(
            -pred[a:b],kind="stable"
        )[:10]
        hits += bool(labels[a:b][order].sum())
    return "recall10",hits/len(val["groups"]),True

def evaluate(scores):
    pred = scores_to_predictions(
        scores,val,items,top_k=200
    )
    return evaluate_retrieval(
        pred,truth["item_ids"],
        ks=(1,5,10,20,50,100,200)
    )

common = {
    "learning_rate":.05,
    "num_leaves":31,
    "min_data_in_leaf":100,
    "num_threads":8,
    "seed":42,
    "deterministic":True,
    "force_col_wise":True,
    "feature_fraction":.9,
    "lambda_l1":.1,
    "lambda_l2":1,
    "max_bin":127,
    "verbosity":-1,
    "metric":"None"
}

configs = {
    "E22_A1":{
        "objective":"lambdarank",
        "lambdarank_truncation_level":10},
    "E22_A2":{
        "objective":"lambdarank",
        "lambdarank_truncation_level":20},
    "E22_A3":{
        "objective":"lambdarank",
        "lambdarank_truncation_level":13,
        "num_leaves":15},
    "E22_A4":{"objective":"rank_xendcg"},
    "E22_B1":{"objective":"binary"},
    "E22_B2":{
        "objective":"binary",
        "scale_pos_weight":50}
}
results = []

for name,extra in configs.items():
    start = time.time()
    params = {**common,**extra}
    ranking = extra["objective"] != "binary"
    print("\n===== "+name+" =====",flush=True)

    dtrain = lgb.Dataset(
        X,label=y,
        group=groups if ranking else None
    )
    dval = lgb.Dataset(
        val["X"],label=val["y"],
        group=val["groups"] if ranking else None,
        reference=dtrain
    )

    model = lgb.train(
        params,dtrain,num_boost_round=500,
        valid_sets=[dval],
        feval=recall10,
        callbacks=[
            lgb.early_stopping(50,first_metric_only=True),
            lgb.log_evaluation(25)
        ]
    )

    model.save_model(str(out/f"{name}.txt"))
    raw = model.predict(val["X"],raw_score=True)
    np.save(out/f"{name}_val_scores.npy",raw)

    normalized = normalize_scores(raw,offsets)
    pure = evaluate(raw)
    blended = evaluate(.9*normalized+.1*rrf)

    result = {
        "name":name,
        "parameters":params,
        "best_iteration":model.best_iteration,
        "pure_metrics":pure,
        "blended_metrics":blended,
        "runtime_seconds":time.time()-start
    }

    results.append(result)
    print(result,flush=True)
    with open(out/"results.json","w") as f:
        json.dump(results,f,indent=2)

results.sort(
    key=lambda r:r["blended_metrics"]["Recall@10"],
    reverse=True
)

print("\n===== E22 FINAL RESULTS =====")
for r in results:
    print(
        r["name"],
        "Pure:",r["pure_metrics"]["Recall@10"],
        "Blended:",r["blended_metrics"]["Recall@10"],
        "Iteration:",r["best_iteration"],
        "Runtime:",round(r["runtime_seconds"],1)
    )

with open(EXPERIMENT_DIR/"E22_results.json","w") as f:
    json.dump(results,f,indent=2)

print("E22 TRAINING COMPLETED")
