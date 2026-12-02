from pathlib import Path

p=Path("src/E25B_extract.py")
s=p.read_text()

marker="def main():"
addition='''
from E22D_features import NEW_NAMES,initialize,extract_extra

FEATURE_NAMES = FEATURE_NAMES + NEW_NAMES
N_FEATURES = len(FEATURE_NAMES)

'''

assert s.count(marker)==1
s=s.replace(marker,addition+marker)

s=s.replace('/ "reranker_features"',
            '/ "E22D_features"')
s=s.replace('/ "test_features_smoke"',
            '/ "E25B_features_smoke"')
s=s.replace('/ "test_features"',
            '/ "E25B_features"')
s=s.replace("assert N_FEATURES == 34",
            "assert N_FEATURES == 58")

p.write_text(s)

s=p.read_text()

marker="    del catalog"
assert s.count(marker)==1

s=s.replace(marker,'''
    resources=initialize(
        catalog,catalog_ids,product_metadata
    )

'''+marker)

p.write_text(s)

s=p.read_text()

marker='    print("\\nLoading neural embeddings...")'
assert s.count(marker)==1

addition='''
    for name in ["E15_A","E15_B","E15_C"]:
        saved=load_json(
            CHECKPOINT_DIR/"E25B_candidates"/f"{name}.json"
        )

        predictions=align_predictions(saved,query_ids)

        assert len(predictions)==len(test)
        assert all(len(r)==len(set(r))==300 for r in predictions)

        model_predictions.append(predictions)
        print(name,": verified")

'''

s=s.replace(marker,addition+marker)
s=s.replace("3 * CANDIDATE_K",
            "3 * CANDIDATE_K + 900")

p.write_text(s)

s=p.read_text()

assert s.count("rank_lists=rank_lists,")==1
s=s.replace("rank_lists=rank_lists,",
            "rank_lists=rank_lists[:3],")

marker="            n = len(candidates)"
assert s.count(marker)==1

addition='''
            extra=extract_extra(
                query,query_texts[i],candidates,indices,
                product_metadata,word_model,char_model,
                resources
            )

            features=np.concatenate(
                [features,extra],axis=1
            )

'''

s=s.replace(marker,addition+marker)

p.write_text(s)
print("E25B EXTRACTOR PATCHED")
