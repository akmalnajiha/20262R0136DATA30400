import torch
import time
import gc
import neural_fusion as nf
from config import CHECKPOINT_DIR,set_seed
from preprocess import load_datasets,prepare_queries

set_seed()
start=time.time()
root=CHECKPOINT_DIR
out=root/"E25B_embeddings"
out.mkdir(parents=True,exist_ok=True)

_,_,test=load_datasets()
qids,texts=prepare_queries(test)

assert len(qids)==19858
assert len(set(qids))==len(qids)

for name in ["E12","E14"]:
    print("ENCODING:",name,flush=True)

    nf.MODEL_PATH=root/f"{name}_dual_encoder"
    model=nf.FineTunedRetriever()

    embeddings=model.encode(
        texts,batch_size=32,max_length=256
    )

    embeddings=torch.as_tensor(embeddings).cpu()
    assert embeddings.shape==(len(qids),768)
    assert torch.isfinite(embeddings).all()

    torch.save({
        "query_ids":list(qids),
        "embeddings":embeddings
    },out/f"{name}_test_queries.pt")

    print(name,embeddings.shape,flush=True)

    del model,embeddings
    gc.collect()
    torch.cuda.empty_cache()

print("Runtime:",time.time()-start)
print("E25B TEST EMBEDDINGS COMPLETED")
