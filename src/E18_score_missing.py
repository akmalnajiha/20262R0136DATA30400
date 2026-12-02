import json
import torch
import numpy as np
from tqdm import tqdm
from config import CHECKPOINT_DIR, set_seed
from preprocess import load_datasets, prepare_catalog, build_query_text
from split_data import create_validation_split
from rerank_test import load_cross_encoder
from rerank_test import tokenize_pairs, EVAL_BATCH_SIZE

set_seed()
out = CHECKPOINT_DIR/"improvement_experiments"/"E18_final_fusion"
scores = np.load(out/"partial_ce_scores.npy")
missing = json.load(open(out/"missing_pairs.json"))
base = json.load(open(out/"baseline_rankings.json"))

catalog, train, _ = load_datasets()
_, val = create_validation_split(train)
query_lookup = {q["query_id"]:build_query_text(q) for q in val}
ids, docs = prepare_catalog(catalog)
product_lookup = dict(zip(ids,docs))

assert set(base["query_ids"]) == set(query_lookup)
model, tokenizer, config = load_cross_encoder()
assert config["epoch"] == 2
assert len(missing) == 24012
use_bf16 = torch.cuda.is_bf16_supported()

@torch.inference_mode()
def infer(batch):
    inputs = tokenize_pairs(
        tokenizer,batch,query_lookup,product_lookup
    )
    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=use_bf16
    ):
        logits = model(**inputs).logits.float()
    s = (logits[:,1]-logits[:,0]).cpu().numpy()
    assert np.isfinite(s).all()
    return s

rng = np.random.default_rng(42)
valid = np.argwhere(np.isfinite(scores))
sample = valid[rng.choice(len(valid),256,replace=False)]

pairs = [
    {"query_id":base["query_ids"][i],
     "item_id":base["predictions"][i][j]}
    for i,j in sample
]

fresh = np.concatenate([
    infer(pairs[i:i+EVAL_BATCH_SIZE])
    for i in range(0,len(pairs),EVAL_BATCH_SIZE)
])

cached = scores[sample[:,0],sample[:,1]]
diff = np.abs(fresh-cached)
print("Mean score difference:",diff.mean())
print("Maximum score difference:",diff.max())
print("Score correlation:",np.corrcoef(fresh,cached)[0,1])

assert diff.mean() < 0.05, "Cached scores inconsistent"
assert diff.max() < 0.25, "Large score discrepancy"
assert np.corrcoef(fresh,cached)[0,1] > .999
print("CACHE CONSISTENCY VERIFIED")

for start in tqdm(range(0,len(missing),EVAL_BATCH_SIZE)):
    batch = missing[start:start+EVAL_BATCH_SIZE]
    values = infer(batch)
    for p,v in zip(batch,values):
        i,j = p["row"],p["column"]
        assert np.isnan(scores[i,j])
        scores[i,j] = v

assert scores.shape == (2000,100)
assert np.isfinite(scores).all()
np.save(out/"cross_encoder_scores.npy",scores)

with open(out/"cross_encoder_scored_candidates.json","w") as f:
    json.dump({
        "query_ids":base["query_ids"],
        "predictions":[r[:100] for r in base["predictions"]]
    },f)

print("Final score matrix:",scores.shape)
print("Missing scores:",np.isnan(scores).sum())
print("E18 INCREMENTAL SCORING COMPLETED")
