import json
import time
import torch
import numpy as np
from tqdm import tqdm
from config import CHECKPOINT_DIR,set_seed
from preprocess import load_datasets,prepare_catalog,prepare_queries
from rerank_test import load_cross_encoder,tokenize_pairs,EVAL_BATCH_SIZE

set_seed()
start=time.time()
root=CHECKPOINT_DIR
out=root/"E25B_test_ranking"

base=json.load(open(out/"baseline_rankings.json"))
missing=json.load(open(out/"missing_pairs.json"))
scores=np.load(out/"partial_ce_scores.npy")

assert scores.shape==(19858,100)
assert np.isnan(scores).sum()==len(missing)

catalog,_,test=load_datasets()
items,product_texts=prepare_catalog(catalog)
qids,query_texts=prepare_queries(test)

assert list(qids)==base["query_ids"]

query_lookup=dict(zip(qids,query_texts))
product_lookup=dict(zip(items,product_texts))

model,tokenizer,config=load_cross_encoder()
model.eval()

@torch.inference_mode()
def infer(batch):
    inputs=tokenize_pairs(
        tokenizer,batch,query_lookup,product_lookup
    )
    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported()
    ):
        logits=model(**inputs).logits.float()
    return (logits[:,1]-logits[:,0]).cpu().numpy()

old=root/"test_reranking"
cached=json.load(open(old/"cross_encoder_scored_candidates.json"))
cached_scores=np.load(old/"cross_encoder_scores.npy")

assert cached["query_ids"]==base["query_ids"]

rng=np.random.default_rng(42)
sample=rng.choice(cached_scores.size,256,replace=False)

pairs=[]
expected=[]

for z in sample:
    i,j=divmod(int(z),100)
    pairs.append({
        "query_id":qids[i],
        "item_id":cached["predictions"][i][j]
    })
    expected.append(cached_scores[i,j])

actual=np.concatenate([
    infer(pairs[i:i+EVAL_BATCH_SIZE])
    for i in range(0,len(pairs),EVAL_BATCH_SIZE)
])

expected=np.asarray(expected)
diff=np.abs(actual-expected)
corr=np.corrcoef(actual,expected)[0,1]

print("Mean score difference:",diff.mean())
print("Maximum score difference:",diff.max())
print("Score correlation:",corr)

assert diff.mean()<.05
assert diff.max()<.25
assert corr>.999

print("TEST CACHE CONSISTENCY VERIFIED")

for i in tqdm(
    range(0,len(missing),EVAL_BATCH_SIZE),
    desc="Missing test CE pairs"
):
    batch=missing[i:i+EVAL_BATCH_SIZE]
    values=infer(batch)

    for p,v in zip(batch,values):
        r,c=p["row"],p["column"]

        assert qids[r]==p["query_id"]
        assert base["predictions"][r][c]==p["item_id"]

        scores[r,c]=v

assert np.isfinite(scores).all()

np.save(out/"cross_encoder_scores.npy",scores)

json.dump({
    "query_ids":list(qids),
    "predictions":[r[:100] for r in base["predictions"]]
},open(out/"cross_encoder_scored_candidates.json","w"))

print("Final score matrix:",scores.shape)
print("Missing scores:",np.isnan(scores).sum())
print("Runtime:",time.time()-start)
print("E25B TEST CE SCORING COMPLETED")
