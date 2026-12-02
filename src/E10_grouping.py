import numpy as np

def grouped_order(pairs, generator):
    groups = {}
    for i, p in enumerate(pairs):
        groups.setdefault(p["query_id"], []).append(i)
    keys = list(groups)
    order = []
    for j in generator.permutation(len(keys)):
        ids = groups[keys[j]]
        assert len(ids) == 8
        assert sum(pairs[i]["label"] for i in ids) == 1
        order.extend(sorted(ids, key=lambda i: -pairs[i]["label"]))
    return np.asarray(order)
