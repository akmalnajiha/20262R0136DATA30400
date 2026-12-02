import json
import torch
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

base = CHECKPOINT_DIR / "lightgbm_reranker"
raw = np.load(base/"A_conservative_val_scores.npy")
col = data["metadata"]["feature_names"].index("rrf_score")
rrf = data["X"][:,col]

lgb = .9*normalize_scores(raw,offsets)
lgb += .1*normalize_scores(rrf,offsets)

ks = (1,5,10,20,50,100,200)
pred = scores_to_predictions(lgb,data,items)
m = evaluate_retrieval(pred,truth,ks=ks)
print("Original baseline:",m)
assert abs(m["Recall@10"]-.6215)<1e-8
saved = json.load(open(base/"best_val_predictions.json"))
assert saved["query_ids"] == list(query_ids)
assert saved["predictions"] == pred
print("Original LightGBM: EXACT MATCH")

base = CHECKPOINT_DIR/"neural_fusion"
cache = CHECKPOINT_DIR/"E15_embeddings"

paths = [
    (base/"product_embeddings_v1.pt",base/"val_embeddings_v1.pt"),
    (cache/"E12_products.pt",cache/"E12_queries.pt"),
    (cache/"E14_products.pt",cache/"E14_queries.pt")
]

P,Q = [],[]
for pp,qp in paths:
    p = torch.load(pp,map_location="cpu")
    q = torch.load(qp,map_location="cpu")
    assert list(p["item_ids"]) == list(items)
    assert list(q["query_ids"]) == list(query_ids)
    P.append(p["embeddings"].float().cuda())
    Q.append(q["embeddings"].float().cuda())

print("Embedding alignment VERIFIED")

from tqdm import tqdm

idx = data["product_indices"]
labels = data["y"]
S = np.zeros((3,len(idx)),dtype=np.float32)

with torch.inference_mode():
    for i in tqdm(range(len(query_ids))):
        a,b = offsets[i:i+2]
        ids = torch.as_tensor(idx[a:b],device="cuda",dtype=torch.long)
        assert np.all(np.asarray(items)[idx[a:b]][labels[a:b]==1] == truth[i])
        for j in range(3):
            S[j,a:b] = (P[j][ids] @ Q[j][i]).cpu().numpy()

assert np.isfinite(S).all()
print("Candidate similarity matrix:",S.shape)

configs = {
    "original":[1,0,0],
    "E12":[0,1,0],
    "E14":[0,0,1],
    "E15_A":[.3,0,.7],
    "E15_B":[.2,.3,.5],
    "E15_C":[.5,0,.5]
}

weights = [.05,.10,.15,.20,.25,.30,.40,.50]
results = []

for name,(a,b,c) in configs.items():
    dense = normalize_scores(a*S[0]+b*S[1]+c*S[2],offsets)
    for w in weights:
        scores = (1-w)*lgb+w*dense
        pred = scores_to_predictions(scores,data,items)
        m = evaluate_retrieval(pred,truth,ks=ks)
        results.append({"model":name,"dense_weight":w,**m})

results.sort(key=lambda x:x["Recall@10"],reverse=True)

print("\n===== TOP 15 CONFIGURATIONS =====")
for r in results[:15]:
    print(r)

out = CHECKPOINT_DIR/"E17_score_fusion"
out.mkdir(parents=True,exist_ok=True)
np.save(out/"dense_scores.npy",S)
np.save(out/"original_lgb_scores.npy",lgb)

with open(EXPERIMENT_DIR/"E17_score_fusion_results.json","w") as f:
    json.dump(results,f,indent=2)

print("E17 SCORE FUSION COMPLETED")
