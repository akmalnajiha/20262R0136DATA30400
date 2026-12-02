import json
import random
from collections import defaultdict

def build_hard_pairs(train_set, lookup, build_text):
    path = "checkpoints/E08_cross_encoder_data/training_pairs.json"
    pairs = json.load(open(path))
    groups = defaultdict(list)
    for p in pairs:
        groups[p["query_id"]].append(p)
    rng = random.Random(42)
    result = []
    for q in train_set:
        rows = groups[q["query_id"]]
        pos = q["item_id"]
        assert [p["item_id"] for p in rows if p["label"] == 1] == [pos]
        neg = [p["item_id"] for p in rows if p["label"] == 0]
        assert pos not in neg
        ids = [pos] + rng.sample(neg, 3)
        result.append((build_text(q), [lookup[i] for i in ids], ids))
    return result

def collate_hard_pairs(batch):
    queries, products, ids = zip(*batch)
    products = [p for group in products for p in group]
    return list(queries), products, list(ids)
