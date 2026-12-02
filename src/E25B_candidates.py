import json
import time
import torch
import numpy as np
from tqdm import tqdm
from config import CHECKPOINT_DIR,set_seed

set_seed()
start=time.time()
root=CHECKPOINT_DIR
out=root/"E25B_candidates"
out.mkdir(parents=True,exist_ok=True)

product_paths=[
    root/"neural_fusion/product_embeddings_v1.pt",
    root/"E15_embeddings/E12_products.pt",
    root/"E15_embeddings/E14_products.pt"
]

query_paths=[
    root/"test_candidates/test_embeddings_v1.pt",
    root/"E25B_embeddings/E12_test_queries.pt",
    root/"E25B_embeddings/E14_test_queries.pt"
]

P=[]
Q=[]
items=None
qids=None

for pp,qp in zip(product_paths,query_paths):
    p=torch.load(pp,map_location="cpu")
    q=torch.load(qp,map_location="cpu")

    if items is None:
        items=list(p["item_ids"])
        qids=list(q["query_ids"])

    assert list(p["item_ids"])==items
    assert list(q["query_ids"])==qids

    pe=torch.as_tensor(p["embeddings"]).float()
    qe=torch.as_tensor(q["embeddings"]).float()

    assert pe.shape==(50000,768)
    assert qe.shape==(19858,768)
    assert torch.isfinite(pe).all()
    assert torch.isfinite(qe).all()

    P.append(pe.cuda())
    Q.append(qe.cuda())

print("EMBEDDING ALIGNMENT VERIFIED")

configs={
    "E15_A":(.3,0,.7),
    "E15_B":(.2,.3,.5),
    "E15_C":(.5,0,.5)
}

results={name:[] for name in configs}

with torch.inference_mode():
    for a in tqdm(range(0,len(qids),128),
                  desc="Expanded retrieval"):
        b=min(a+128,len(qids))

        scores=[Q[j][a:b]@P[j].T for j in range(3)]

        for name,w in configs.items():
            fused=sum(w[j]*scores[j] for j in range(3))
            idx=torch.topk(fused,k=300,dim=1).indices
            idx=idx.cpu().numpy()

            results[name].extend([
                [items[int(j)] for j in row]
                for row in idx
            ])

for name,pred in results.items():
    assert len(pred)==len(qids)
    assert all(len(r)==len(set(r))==300 for r in pred)

    json.dump({
        "query_ids":qids,
        "predictions":pred
    },open(out/f"{name}.json","w"))

    print(name,"queries:",len(pred),"top-k: 300")

print("Runtime:",time.time()-start)
print("E25B CANDIDATE GENERATION COMPLETED")
