from pathlib import Path

p = Path("src/E22D_extract.py")
s = p.read_text()

marker = 'if __name__ == "__main__":'
assert s.count(marker)==1

addition = '''
from E22D_features import NEW_NAMES, initialize, extract_extra

ORIGINAL_N = N_FEATURES
ORIGINAL_EXTRACT = extract_query_features
FEATURE_NAMES = list(FEATURE_NAMES) + NEW_NAMES
N_FEATURES = len(FEATURE_NAMES)
assert N_FEATURES == 58

'''

s = s.replace(marker,addition+marker)
p.write_text(s)

s = p.read_text()
marker = "    assert np.isfinite(X).all()"
assert s.count(marker)==1

addition = '''
    X[:,34:] = extract_extra(
        query,query_text,candidates,product_indices,
        product_metadata,word_model,char_model,EXTRA_RESOURCES
    )

'''

s = s.replace(marker,addition+marker)
p.write_text(s)

s = p.read_text()
marker = "    train_results = process_split("
assert s.count(marker)==1

addition = '''
    EXTRA_RESOURCES = initialize(
        catalog,catalog_ids,product_metadata
    )

'''

s = s.replace(marker,addition+marker)
p.write_text(s)

s = p.read_text()
s = s.replace('"reranker_features_smoke"',
              '"E22D_features_smoke"')
s = s.replace("output_dir = OUTPUT_DIR",
              'output_dir = CHECKPOINT_DIR/"E22D_features"')
s = s.replace('"reranker_feature_results.json"',
              '"E22D_feature_results.json"')

p.write_text(s)
print("E22D PATCH COMPLETED")
