import json
import numpy as np
from config import CHECKPOINT_DIR
from preprocess import load_datasets, prepare_catalog
from train_reranker import load_split

catalog,_,_ = load_datasets()
items,_ = prepare_catalog(catalog)
data = load_split("validation")
root = CHECKPOINT_DIR/"improvement_experiments"
truth = json.load(open(root/"validation_cache/validation_ground_truth.json"))
assert data["metadata"]["query_ids"] == truth["query_ids"]

original = []
for a,b in zip(data["offsets"][:-1],data["offsets"][1:]):
    original.append(set(items[int(i)] for i in data["product_indices"][a:b]))

targets = truth["item_ids"]
hits = sum(t in r for t,r in zip(targets,original))
assert hits == 1931
print("Original union coverage:",hits/2000)

for name in ["original","E12","E14","E15_A","E15_B","E15_C"]:
    d = json.load(open(CHECKPOINT_DIR/"E16_candidates"/f"{name}.json"))
    assert d["query_ids"] == truth["query_ids"]
    for k in [100,200,300,500]:
        u = [a|set(b[:k]) for a,b in zip(original,d["predictions"])]
        h = sum(t in r for t,r in zip(targets,u))
        size = np.mean([len(r) for r in u])
        print(name,k,"Coverage:",h/2000,
              "Recovered:",h-hits,"Mean size:",round(size,1))

def load_dense(name):
    d=json.load(open(CHECKPOINT_DIR/"E16_candidates"/f"{name}.json"))
    assert d["query_ids"]==truth["query_ids"]
    return d["predictions"]

A=load_dense("E15_A")
B=load_dense("E15_B")
C=load_dense("E15_C")
H=load_dense("E14")

print("\n===== MULTI-MODEL UNION =====")
for k in [200,300,500]:
    for name,models in [
        ("A+C",[A,C]),
        ("C+E14",[C,H]),
        ("A+B+C",[A,B,C]),
        ("A+B+C+E14",[A,B,C,H])
    ]:
        u=[r.union(*(set(m[i][:k]) for m in models))
           for i,r in enumerate(original)]
        h=sum(t in r for t,r in zip(targets,u))
        print(name,k,"Coverage:",h/2000,
              "Recovered:",h-hits,
              "Mean size:",round(np.mean([len(r) for r in u]),1))
