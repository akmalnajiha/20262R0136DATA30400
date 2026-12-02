import gc
import torch
import neural_fusion as nf
from config import CHECKPOINT_DIR, set_seed
from preprocess import load_datasets, prepare_catalog, prepare_queries
from split_data import create_validation_split

set_seed()
OUT = CHECKPOINT_DIR / "E15_embeddings"
OUT.mkdir(parents=True, exist_ok=True)

catalog, train, _ = load_datasets()
_, val = create_validation_split(train)
item_ids, docs = prepare_catalog(catalog)
query_ids, texts = prepare_queries(val)

base = CHECKPOINT_DIR / "neural_fusion"
p = torch.load(base/"product_embeddings_v1.pt", map_location="cpu")
q = torch.load(base/"val_embeddings_v1.pt", map_location="cpu")
assert list(p["item_ids"]) == list(item_ids)
assert list(q["query_ids"]) == list(query_ids)
print("Original cache alignment: VERIFIED")
del p, q

for name in ["E12", "E14"]:
    nf.MODEL_PATH = CHECKPOINT_DIR / f"{name}_dual_encoder"
    model = nf.FineTunedRetriever()
    p = model.encode(docs, batch_size=32, max_length=256)
    q = model.encode(texts, batch_size=32, max_length=256)
    torch.save({"item_ids":item_ids,"embeddings":p.cpu()},
               OUT/f"{name}_products.pt")
    torch.save({"query_ids":query_ids,"embeddings":q.cpu()},
               OUT/f"{name}_queries.pt")
    print(name, "SAVED:", p.shape, q.shape)
    del model, p, q
    gc.collect()
    torch.cuda.empty_cache()

print("E15 EMBEDDING CACHING COMPLETED")
