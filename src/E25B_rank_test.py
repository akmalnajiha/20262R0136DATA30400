import json
import time
import numpy as np
import lightgbm as lgb
import rerank_test as rt
from config import CHECKPOINT_DIR
from train_reranker import scores_to_predictions

start=time.time()
root=CHECKPOINT_DIR
path=root/"E25B_features"
out=root/"E25B_test_ranking"
out.mkdir(parents=True,exist_ok=True)

meta=json.load(open(path/"metadata.json"))
trainmeta=json.load(open(root/"E22D_features/train/metadata.json"))

assert meta["feature_names"]==trainmeta["feature_names"]
assert meta["feature_count"]==58
assert not meta["smoke_test"]

rt.FEATURE_NAMES=trainmeta["feature_names"]
rt.N_FEATURES=58

data=rt.load_test_features(path)

model=lgb.Booster(
    model_file=str(root/"E22E_rankers/E22_E2.txt")
)

assert model.num_feature()==58

raw=model.predict(data["X"],raw_score=True)
assert len(raw)==len(data["X"])
assert np.isfinite(raw).all()

items=data["catalog_ids"]
qids=data["metadata"]["query_ids"]

pred=scores_to_predictions(raw,data,items,top_k=200)

assert len(pred)==19858
assert all(len(r)==len(set(r))==200 for r in pred)

np.save(out/"baseline_scores.npy",raw)

json.dump(
    {"query_ids":qids,"predictions":pred},
    open(out/"baseline_rankings.json","w")
)

print("LIGHTGBM TEST INFERENCE COMPLETED")

cache=root/"test_reranking"

old=json.load(open(cache/"cross_encoder_scored_candidates.json"))
old_scores=np.load(cache/"cross_encoder_scores.npy")

assert old["query_ids"]==qids
assert old_scores.shape==(len(qids),100)
assert np.isfinite(old_scores).all()


extra=root/"E25_test_ranking"
e23=json.load(open(extra/"cross_encoder_scored_candidates.json"))
e23_scores=np.load(extra/"cross_encoder_scores.npy")

assert e23["query_ids"]==qids
assert e23_scores.shape==old_scores.shape
assert np.isfinite(e23_scores).all()

scores=np.full((len(qids),100),np.nan,dtype=np.float32)
missing=[]

for i,row in enumerate(pred):
    lookup=dict(zip(e23["predictions"][i],e23_scores[i]))
    lookup.update(zip(old["predictions"][i],old_scores[i]))

    for j,item in enumerate(row[:100]):
        if item in lookup:
            scores[i,j]=lookup[item]
        else:
            missing.append({
                "query_id":qids[i],
                "item_id":item,
                "row":i,
                "column":j
            })

assert np.isnan(scores).sum()==len(missing)

np.save(out/"partial_ce_scores.npy",scores)
json.dump(missing,open(out/"missing_pairs.json","w"))

print("Test queries:",len(qids))
print("Total CE pairs:",scores.size)
print("Reused scores:",np.isfinite(scores).sum())
print("Missing pairs:",len(missing))
print("Reuse percentage:",100*np.isfinite(scores).mean())
print("Runtime:",time.time()-start)
print("E25 TEST RANKING PREPARATION COMPLETED")
