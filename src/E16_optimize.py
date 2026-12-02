import json
from config import CHECKPOINT_DIR, EXPERIMENT_DIR
from preprocess import load_datasets, prepare_queries
from split_data import create_validation_split
from hybrid_retrieval import reciprocal_rank_fusion
from evaluate import evaluate_retrieval
from tqdm import tqdm

base = CHECKPOINT_DIR / "neural_fusion"
cache = CHECKPOINT_DIR / "E16_candidates"

_, train, _ = load_datasets()
_, val = create_validation_split(train)
query_ids, _ = prepare_queries(val)
truth = [q["item_id"] for q in val]

def load_rankings(path, k=200):
    d = json.load(open(path))
    assert d["query_ids"] == list(query_ids)
    return [r[:k] for r in d["predictions"]]

word = load_rankings(base/"val_word_candidates.json")
char = load_rankings(base/"val_char_candidates.json")

names = ["original","E12","E14","E15_A","E15_B","E15_C"]
dense = {n:load_rankings(cache/f"{n}.json") for n in names}

assert dense["original"] == load_rankings(
    base/"val_neural_candidates.json"
)
print("Original rankings: EXACT MATCH")

weights = [
    [2,1,3],
    [1,1,1],
    [1,1,2],
    [2,1,2],
    [2,1,4],
    [2,1,5],
    [2,1,6],
    [1,1,3],
    [1,0.5,3],
    [3,1,3],
    [1,0,2],
    [0,1,2]
]

rrf_values = [5,10,20,30]
results = []
ks = (1,5,10,20,50,100,200)

baseline = reciprocal_rank_fusion(
    [word,char,dense["original"]],
    [2,1,3],rrf_k=20,top_k=200
)
m = evaluate_retrieval(baseline,truth,ks=ks)

assert abs(m["Recall@10"]-0.5765)<1e-8
assert abs(m["Recall@100"]-0.8895)<1e-8
assert abs(m["Recall@200"]-0.9390)<1e-8
print("Original hybrid baseline: VERIFIED",m)

for name in tqdm(names):
    for w in weights:
        for k in rrf_values:
            pred = reciprocal_rank_fusion(
                [word,char,dense[name]],
                w,rrf_k=k,top_k=200
            )
            m = evaluate_retrieval(pred,truth,ks=ks)
            results.append({
                "model":name,
                "weights":w,
                "rrf_k":k,
                **m
            })

for k in [10,100,200]:
    metric = f"Recall@{k}"
    print(f"\n===== TOP 10 BY {metric} =====")
    ranked = sorted(results,key=lambda x:x[metric],reverse=True)
    for r in ranked[:10]:
        print(r)

with open(EXPERIMENT_DIR/"E16_hybrid_results.json","w") as f:
    json.dump(results,f,indent=2)

print("E16 OPTIMIZATION COMPLETED")
