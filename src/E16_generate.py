import torch
import json
import numpy as np
from config import CHECKPOINT_DIR
from tqdm import tqdm

base = CHECKPOINT_DIR / "neural_fusion"
cache = CHECKPOINT_DIR / "E15_embeddings"
out = CHECKPOINT_DIR / "E16_candidates"
out.mkdir(parents=True, exist_ok=True)

paths = [
    (base/"product_embeddings_v1.pt", base/"val_embeddings_v1.pt"),
    (cache/"E12_products.pt", cache/"E12_queries.pt"),
    (cache/"E14_products.pt", cache/"E14_queries.pt")
]

P, Q = [], []
item_ids, query_ids = None, None

for pp, qp in paths:
    p = torch.load(pp, map_location="cpu")
    q = torch.load(qp, map_location="cpu")
    if item_ids is None:
        item_ids = list(p["item_ids"])
        query_ids = list(q["query_ids"])
    assert list(p["item_ids"]) == item_ids
    assert list(q["query_ids"]) == query_ids
    P.append(p["embeddings"].float().cuda())
    Q.append(q["embeddings"].float().cuda())

items = np.asarray(item_ids)
print("Alignment VERIFIED")

configs = {
    "original": [1,0,0],
    "E12": [0,1,0],
    "E14": [0,0,1],
    "E15_A": [.3,0,.7],
    "E15_B": [.2,.3,.5],
    "E15_C": [.5,0,.5]
}

pred = {name:[] for name in configs}

with torch.inference_mode():
    for start in tqdm(range(0,len(query_ids),64)):
        scores = [q[start:start+64] @ p.T for p,q in zip(P,Q)]
        for name,(a,b,c) in configs.items():
            s = a*scores[0]+b*scores[1]+c*scores[2]
            idx = s.topk(500,dim=1).indices.cpu().numpy()
            pred[name].extend(items[idx].tolist())

for name, rows in pred.items():
    with open(out/f"{name}.json","w") as f:
        json.dump({"query_ids":query_ids,"predictions":rows},f)
    print(name,"SAVED",len(rows),len(rows[0]))

print("E16 CANDIDATE GENERATION COMPLETED")
