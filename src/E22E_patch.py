from pathlib import Path

p = Path("src/E22E_train.py")
s = p.read_text()

s = s.replace(
    'set_seed()',
    '''import train_reranker as tr
tr.FEATURE_DIR = CHECKPOINT_DIR/"E22D_features"
set_seed()''',1
)

s = s.replace('"E22_rankers"','"E22E_rankers"')
s = s.replace('"reranker_features/catalog_ids.json"',
              '"E22D_features/catalog_ids.json"')
s = s.replace('"E22_results.json"','"E22E_results.json"')
p.write_text(s)

s = p.read_text()
start = s.index("configs = {")
end = s.index("results = []",start)

s = s[:start] + '''
configs = {
    "E22_E1":{
        "objective":"lambdarank",
        "num_leaves":15,
        "lambdarank_truncation_level":13},
    "E22_E2":{
        "objective":"lambdarank",
        "num_leaves":31,
        "lambdarank_truncation_level":13},
    "E22_E3":{
        "objective":"lambdarank",
        "num_leaves":31,
        "lambdarank_truncation_level":20},
    "E22_E4":{
        "objective":"lambdarank",
        "num_leaves":63,
        "lambdarank_truncation_level":13}
}

''' + s[end:]

p.write_text(s)
print("E22E PATCH COMPLETED")

s = p.read_text()
marker = 'X,y,groups = prepare_training_data(train)'
assert s.count(marker)==1

s = s.replace(marker,marker+'''
assert X.shape[1] == 58
assert val["X"].shape[1] == 58
assert train["metadata"]["feature_names"] == val["metadata"]["feature_names"]
print("ENHANCED FEATURES VERIFIED")
''')

p.write_text(s)
