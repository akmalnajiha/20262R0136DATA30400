import json
import numpy as np
import train_reranker as tr
from config import CHECKPOINT_DIR, EXPERIMENT_DIR
from optimize_score_fusion import normalize_matrix

root=CHECKPOINT_DIR
truth=json.load(open(root/"improvement_experiments/validation_cache/validation_ground_truth.json"))
target=np.asarray(truth["item_ids"])
results=[]

norm=lambda x:normalize_matrix(x,"minmax")

for name,k in [("E24_A",300),("E24_B",500)]:
    out=root/"E24_evaluation"/name
    tr.FEATURE_DIR=root/f"E24_features_{k}"
    val=tr.load_split("validation")
    items=json.load(open(tr.FEATURE_DIR/"catalog_ids.json"))
    base=json.load(open(out/"baseline_rankings.json"))
    cache=json.load(open(out/"cross_encoder_scored_candidates.json"))
    ce=np.load(out/"cross_encoder_scores.npy")
    raw=np.load(out/"baseline_scores.npy")

    assert base["query_ids"]==truth["query_ids"]
    assert cache["query_ids"]==truth["query_ids"]
    assert val["metadata"]["query_ids"]==truth["query_ids"]
    assert cache["predictions"]==[r[:100] for r in base["predictions"]]
    assert ce.shape==(2000,100)
    aligned=np.zeros_like(ce)

    for i,row in enumerate(base["predictions"]):
        a,b=val["offsets"][i:i+2]
        lookup={items[int(j)]:v for j,v in
                zip(val["product_indices"][a:b],raw[a:b])}
        aligned[i]=[lookup[x] for x in row[:100]]

    assert np.isfinite(aligned).all()
    candidates=np.asarray(cache["predictions"])
    match=candidates==target[:,None]

    cr=np.argsort(np.argsort(-ce,axis=1,kind="stable"),
                  axis=1,kind="stable")+1
    br=np.arange(1,101)[None,:]

    configs=[
        ("E03",15,.43,.38,.5),
        ("E23_best",5,.3,.6,.5),
        ("E23_alt1",5,.3,.6,.75),
        ("E23_alt2",10,.3,.7,.5),
        ("E23_alt3",5,.43,.5,.75)
    ]

    best=None
    best_order=None

    for label,k0,rw,sw,mix in configs:
        rf=norm(rw/(k0+cr)+(1-rw)/(k0+br))
        sf=norm(sw*norm(ce)+(1-sw)*norm(aligned))
        fused=mix*sf+(1-mix)*rf
        order=np.argsort(-fused,axis=1,kind="stable")
        hits=np.take_along_axis(match,order,axis=1)

        m={f"Recall@{j}":float(hits[:,:j].any(1).mean())
           for j in [1,5,10,20,50,100]}
        r={"name":name,"configuration":label,
           "rrf_k":k0,"rank_ce_weight":rw,
           "score_ce_weight":sw,"score_mix":mix,**m}
        results.append(r)
        print(r)

        if best is None or r["Recall@10"]>best["Recall@10"]:
            best=r
            best_order=order.copy()

    pred=np.take_along_axis(candidates,best_order,axis=1)
    json.dump(best,open(out/"best_configuration.json","w"),indent=2)
    json.dump({"query_ids":truth["query_ids"],
               "predictions":pred.tolist()},
              open(out/"best_predictions.json","w"))

results.sort(key=lambda x:x["Recall@10"],reverse=True)
json.dump(results,open(EXPERIMENT_DIR/"E24_final_results.json","w"),indent=2)
print("BEST:",results[0])
print("E24 FINAL EVALUATION COMPLETED")
