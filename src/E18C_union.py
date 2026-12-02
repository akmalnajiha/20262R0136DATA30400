import json
import numpy as np
from config import CHECKPOINT_DIR, EXPERIMENT_DIR
from preprocess import load_datasets, prepare_catalog
from train_reranker import load_split

root = CHECKPOINT_DIR/"improvement_experiments"
old = root/"validation_cache"
new = root/"E18_final_fusion"
out = root/"E18C_union"
out.mkdir(parents=True,exist_ok=True)

a = json.load(open(old/"cross_encoder_scored_candidates.json"))
b = json.load(open(new/"cross_encoder_scored_candidates.json"))
t = json.load(open(old/"validation_ground_truth.json"))
assert a["query_ids"] == b["query_ids"] == t["query_ids"]
A = np.load(old/"cross_encoder_scores.npy")
B = np.load(new/"cross_encoder_scores.npy")

catalog,_,_ = load_datasets()
items,_ = prepare_catalog(catalog)
data = load_split("validation")
assert data["metadata"]["query_ids"] == a["query_ids"]

lgb = np.load(CHECKPOINT_DIR/"E17_score_fusion"/"original_lgb_scores.npy")
assert len(lgb) == len(data["product_indices"])

def norm(x):
    d = x.max()-x.min()
    return (x-x.min())/d if d>1e-8 else np.zeros_like(x)

def rank(x):
    return np.argsort(np.argsort(-x,kind="stable"),kind="stable")+1

groups = []
for i,(x,y) in enumerate(zip(a["predictions"],b["predictions"])):
    ids = list(dict.fromkeys(x+y))
    ce = dict(zip(y,B[i]))
    ce.update(dict(zip(x,A[i])))
    start,end = data["offsets"][i:i+2]
    lookup = {items[int(j)]:v for j,v in
              zip(data["product_indices"][start:end],lgb[start:end])}
    c = np.array([ce[j] for j in ids])
    l = np.array([lookup[j] for j in ids])
    target = np.array(ids)==t["item_ids"][i]
    groups.append((ids,c,l,target))

print("Union pairs:",sum(len(g[0]) for g in groups))
assert sum(len(g[0]) for g in groups)==224012
assert sum(g[3].any() for g in groups)==1847
print("Union coverage VERIFIED")

prepared = []
for ids,c,l,target in groups:
    cr,lr = rank(c),rank(l)
    prepared.append((ids,norm(c),norm(l),cr,lr,target))

def fuse(g,k,rw,sw,mix):
    ids,c,l,cr,lr,target = g
    rf = norm(rw/(k+cr)+(1-rw)/(k+lr))
    sf = norm(sw*c+(1-sw)*l)
    return mix*sf+(1-mix)*rf

def evaluate(k,rw,sw,mix):
    hits = 0
    for g in prepared:
        s = fuse(g,k,rw,sw,mix)
        order = np.argsort(-s,kind="stable")[:10]
        hits += g[-1][order].any()
    return hits/len(prepared)

fixed = evaluate(15,.43,.38,.5)
print("UNION WITH E03 PARAMETERS:",fixed)

from tqdm import tqdm

results = []
for k in tqdm([5,10,15,20]):
    for rw in [.3,.43,.6]:
        for sw in [.2,.38,.5]:
            for mix in [.25,.5,.75]:
                r = evaluate(k,rw,sw,mix)
                results.append({
                    "rrf_k":k,"rank_ce_weight":rw,
                    "score_ce_weight":sw,"score_mix":mix,
                    "Recall@10":r
                })

results.sort(key=lambda x:x["Recall@10"],reverse=True)
for r in results[:10]:
    print(r)

best = results[0]
args = [best[x] for x in ["rrf_k","rank_ce_weight",
                         "score_ce_weight","score_mix"]]
pred = []
for g in prepared:
    order = np.argsort(-fuse(g,*args),kind="stable")
    pred.append([g[0][j] for j in order])

for path,obj in [
    (out/"best_configuration.json",best),
    (out/"best_predictions.json",{
        "query_ids":a["query_ids"],"predictions":pred}),
    (EXPERIMENT_DIR/"E18C_results.json",results)
]:
    with open(path,"w") as f:
        json.dump(obj,f,indent=2)

print("BEST:",best)
print("E18C COMPLETED")
