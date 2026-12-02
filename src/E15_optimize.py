import torch
import json
import numpy as np
from config import CHECKPOINT_DIR, EXPERIMENT_DIR, set_seed
from preprocess import load_datasets, prepare_catalog, prepare_queries
from split_data import create_validation_split

set_seed()
base = CHECKPOINT_DIR / "neural_fusion"
cache = CHECKPOINT_DIR / "E15_embeddings"

catalog, train, _ = load_datasets()
_, val = create_validation_split(train)
item_ids, _ = prepare_catalog(catalog)
query_ids, _ = prepare_queries(val)
lookup = {x:i for i,x in enumerate(item_ids)}
truth = torch.tensor([lookup[q["item_id"]] for q in val], device="cuda")

paths = [
    (base/"product_embeddings_v1.pt", base/"val_embeddings_v1.pt"),
    (cache/"E12_products.pt", cache/"E12_queries.pt"),
    (cache/"E14_products.pt", cache/"E14_queries.pt")
]

P, Q = [], []
for pp, qp in paths:
    p = torch.load(pp, map_location="cpu")
    q = torch.load(qp, map_location="cpu")
    assert list(p["item_ids"]) == list(item_ids)
    assert list(q["query_ids"]) == list(query_ids)
    P.append(p["embeddings"].float().cuda())
    Q.append(q["embeddings"].float().cuda())

print("All model embeddings aligned")

weights = [
    ((10-i-j)/10, i/10, j/10)
    for i in range(11)
    for j in range(11-i)
]

ks = [1, 5, 10, 20, 50, 100, 200]
hits = np.zeros((len(weights), len(ks)))
print("Configurations:", len(weights))

from tqdm import tqdm

with torch.inference_mode():
    for start in tqdm(range(0, len(val), 64)):
        end = min(start+64, len(val))
        scores = [q[start:end] @ p.T for p,q in zip(P,Q)]
        for i,(a,b,c) in enumerate(weights):
            s = a*scores[0]+b*scores[1]+c*scores[2]
            idx = s.topk(200, dim=1).indices
            match = idx == truth[start:end,None]
            for j,k in enumerate(ks):
                hits[i,j] += match[:,:k].any(1).sum().item()

results = []
for w,h in zip(weights,hits):
    row = {"weights":list(w)}
    row.update({f"Recall@{k}":float(n/len(val)) for k,n in zip(ks,h)})
    results.append(row)

for r in results:
    if max(r["weights"]) == 1:
        print("SINGLE MODEL:", r)

for k in [10,100,200]:
    print(f"\n===== TOP 10 BY RECALL@{k} =====")
    for r in sorted(results,key=lambda x:x[f"Recall@{k}"],reverse=True)[:10]:
        print(r)

with open(EXPERIMENT_DIR/"E15_ensemble_results.json","w") as f:
    json.dump(results,f,indent=2)
