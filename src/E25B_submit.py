import csv
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from config import CHECKPOINT_DIR
from optimize_score_fusion import normalize_matrix
from generate_optimized_submissions import write_submission

root=CHECKPOINT_DIR
out=root/"E25B_test_ranking"
path=root/"E25B_features"

base=json.load(open(out/"baseline_rankings.json"))
cache=json.load(open(out/"cross_encoder_scored_candidates.json"))
ce=np.load(out/"cross_encoder_scores.npy")
raw=np.load(out/"baseline_scores.npy",mmap_mode="r")

items=json.load(open(path/"catalog_ids.json"))
meta=json.load(open(path/"metadata.json"))
groups=np.load(path/"groups.npy")
indices=np.load(path/"product_indices.npy",mmap_mode="r")
offsets=np.r_[0,np.cumsum(groups,dtype=np.int64)]

qids=base["query_ids"]

assert qids==cache["query_ids"]==meta["query_ids"]
assert len(qids)==19858
assert ce.shape==(len(qids),100)
assert len(raw)==len(indices)==offsets[-1]
assert np.isfinite(ce).all()
assert cache["predictions"]==[r[:100] for r in base["predictions"]]

aligned=np.zeros_like(ce)

for i,row in enumerate(tqdm(base["predictions"],desc="Aligning scores")):
    a,b=offsets[i:i+2]
    lookup={items[int(j)]:v for j,v in
            zip(indices[a:b],raw[a:b])}
    aligned[i]=[lookup[x] for x in row[:100]]

assert np.isfinite(aligned).all()
print("SCORE ALIGNMENT VERIFIED")

cfg=json.load(open("configs/final_model.json"))
fusion=cfg["fusion"]
k=fusion["rrf_k"]
rw=fusion["rank_ce_weight"]
sw=fusion["score_ce_weight"]
mix=fusion["score_mix"]

norm=lambda x:normalize_matrix(x,"minmax")

cr=np.argsort(
    np.argsort(-ce,axis=1,kind="stable"),
    axis=1,kind="stable"
)+1

br=np.arange(1,101)[None,:]

rank=norm(rw/(k+cr)+(1-rw)/(k+br))
score=norm(sw*norm(ce)+(1-sw)*norm(aligned))
fused=mix*score+(1-mix)*rank

assert np.isfinite(fused).all()

order=np.argsort(-fused,axis=1,kind="stable")
predictions=[]

for i,row in enumerate(base["predictions"]):
    top=[row[int(j)] for j in order[i]]
    predictions.append(top+row[100:])

print("E24-A FINAL FUSION COMPLETED")

reference=Path(
    "submissions/2024320321_final.csv"
)

with open(reference,newline="") as f:
    reader=csv.reader(f)
    header=next(reader)
    reference_ids=[r[0] for r in reader]

assert reference_ids==list(map(str,qids))

destination=Path(
    "submissions/optimized/E24_A/2024320321_final.csv"
)

checksum=write_submission(
    destination,qids,predictions,items,header
)

print("E24-A KAGGLE SUBMISSION READY")
