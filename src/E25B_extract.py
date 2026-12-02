
import argparse
import time
import gc

import joblib
import numpy as np

from numpy.lib.format import open_memmap
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import (
    SEED,
    set_seed,
    CHECKPOINT_DIR
)

from preprocess import (
    load_datasets,
    prepare_queries
)

from generate_training_candidates import (
    load_json,
    save_json,
    align_predictions
)

from extract_reranker_features import (
    FEATURE_NAMES,
    N_FEATURES,
    CANDIDATE_K,
    prepare_product_metadata,
    load_embedding_bundle,
    extract_query_features
)


# ==============================
# Configuration
# ==============================

INDEX_DIR = (
    CHECKPOINT_DIR / "reranker_candidates"
)

NEURAL_DIR = (
    CHECKPOINT_DIR / "neural_fusion"
)

TRAIN_FEATURE_DIR = (
    CHECKPOINT_DIR / "E22D_features"
)


# ==============================
# Main pipeline
# ==============================


from E22D_features import NEW_NAMES,initialize,extract_extra

FEATURE_NAMES = FEATURE_NAMES + NEW_NAMES
N_FEATURES = len(FEATURE_NAMES)

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    set_seed(SEED)

    start_time = time.time()

    print("===== TEST FEATURE EXTRACTION =====")

    if args.smoke_test:

        candidate_dir = (
            CHECKPOINT_DIR
            / "test_candidates_smoke"
        )

        output_dir = (
            CHECKPOINT_DIR
            / "E25B_features_smoke"
        )

    else:

        candidate_dir = (
            CHECKPOINT_DIR
            / "test_candidates"
        )

        output_dir = (
            CHECKPOINT_DIR
            / "E25B_features"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata_path = (
        output_dir / "metadata.json"
    )

    # Remove old completion marker.

    if metadata_path.exists():
        metadata_path.unlink()

    # ==============================
    # Dataset
    # ==============================

    catalog, train, test = load_datasets()

    assert len(catalog) == 50000
    assert len(test) == 19858

    if args.smoke_test:

        test = test[:20]

        print("SMOKE TEST: 20 queries")

    query_ids, query_texts = (
        prepare_queries(test)
    )

    assert len(set(query_ids)) == len(query_ids)

    assert all(
        len(q["reviews"]) == 5
        for q in test
    )

    del train
    gc.collect()

    print("Test queries:", len(query_ids))
    print("Features per pair:", N_FEATURES)

    # ==============================
    # Verify training feature schema
    # ==============================

    training_metadata = load_json(
        TRAIN_FEATURE_DIR
        / "train"
        / "metadata.json"
    )

    assert training_metadata["complete"]

    assert training_metadata[
        "feature_names"
    ] == FEATURE_NAMES

    assert training_metadata[
        "feature_count"
    ] == N_FEATURES

    assert N_FEATURES == 58

    print("Training feature schema verified!")

    # ==============================
    # Load fitted lexical indexes
    # ==============================

    print("\nLoading Word TF-IDF index...")

    word_model = joblib.load(
        INDEX_DIR
        / "word_tfidf_index.joblib"
    )

    print("Loading Character TF-IDF index...")

    char_model = joblib.load(
        INDEX_DIR
        / "char_tfidf_index.joblib"
    )

    catalog_ids = list(
        word_model.item_ids
    )

    assert catalog_ids == list(
        char_model.item_ids
    )

    assert catalog_ids == [
        p["item_id"] for p in catalog
    ]

    assert catalog_ids == load_json(
        TRAIN_FEATURE_DIR
        / "catalog_ids.json"
    )

    assert len(set(catalog_ids)) == 50000

    item_lookup = {
        item_id: i
        for i, item_id in enumerate(catalog_ids)
    }

    save_json(
        output_dir / "catalog_ids.json",
        catalog_ids
    )

    # ==============================
    # Prepare product metadata
    # ==============================

    product_metadata = (
        prepare_product_metadata(catalog)
    )

    assert set(product_metadata) == set(
        catalog_ids
    )


    resources=initialize(
        catalog,catalog_ids,product_metadata
    )

    del catalog
    gc.collect()

    # ==============================
    # Load test candidate rankings
    # ==============================

    print("\nLoading test candidates...")

    model_predictions = []

    candidate_files = [
        "test_word_candidates.json",
        "test_char_candidates.json",
        "test_neural_candidates.json"
    ]

    for filename in candidate_files:

        saved = load_json(
            candidate_dir / filename
        )

        predictions = align_predictions(
            saved,
            query_ids
        )

        assert len(predictions) == len(test)

        for ranking in predictions:

            assert len(ranking) == CANDIDATE_K

            assert len(set(ranking)) == (
                CANDIDATE_K
            )

            assert all(
                item_id in item_lookup
                for item_id in ranking
            )

        model_predictions.append(
            predictions
        )

        print(filename, ": verified")

    # ==============================
    # Load neural embeddings
    # ==============================


    for name in ["E15_A","E15_B","E15_C"]:
        saved=load_json(
            CHECKPOINT_DIR/"E25B_candidates"/f"{name}.json"
        )

        lookup=dict(zip(saved["query_ids"],saved["predictions"]))
        assert len(lookup)==len(saved["query_ids"])
        assert all(qid in lookup for qid in query_ids)
        predictions=[lookup[qid] for qid in query_ids]

        assert len(predictions)==len(test)
        assert all(len(r)==len(set(r))==300 for r in predictions)

        model_predictions.append(predictions)
        print(name,": verified")

    print("\nLoading neural embeddings...")

    neural_bundle = load_embedding_bundle(
        NEURAL_DIR
        / "product_embeddings_v1.pt",

        candidate_dir
        / "test_embeddings_v1.pt",

        catalog_ids
    )

    assert set(
        neural_bundle["query_lookup"]
    ) == set(query_ids)

    print(
        "Product embeddings:",
        neural_bundle["products"].shape
    )

    print(
        "Test query embeddings:",
        neural_bundle["queries"].shape
    )

    # ==============================
    # Determine candidate group sizes
    # ==============================

    group_sizes = []

    for i in range(len(test)):

        union = set()

        for predictions in model_predictions:

            union.update(predictions[i])

        assert CANDIDATE_K <= len(union)

        assert len(union) <= (
            3 * CANDIDATE_K + 900
        )

        group_sizes.append(
            len(union)
        )

    total_rows = sum(group_sizes)

    print("\nCandidate pairs:", f"{total_rows:,}")

    # ==============================
    # Allocate memory-mapped arrays
    # ==============================

    X = open_memmap(
        output_dir / "features.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total_rows, N_FEATURES)
    )

    product_rows = open_memmap(
        output_dir / "product_indices.npy",
        mode="w+",
        dtype=np.int32,
        shape=(total_rows,)
    )

    groups = np.asarray(
        group_sizes,
        dtype=np.int32
    )

    np.save(
        output_dir / "groups.npy",
        groups
    )

    # ==============================
    # Transform queries once
    # ==============================

    print("\nTransforming Word queries...")

    word_queries = (
        word_model.vectorizer.transform(
            query_texts
        )
    ).tocsr()

    print("Transforming Character queries...")

    char_queries = (
        char_model.vectorizer.transform(
            query_texts
        )
    ).tocsr()

    # ==============================
    # Feature extraction
    # ==============================

    offset = 0

    with threadpool_limits(limits=1):

        progress = tqdm(
            range(len(test)),
            desc="Test features"
        )

        for i in progress:

            query = test[i]

            rank_lists = [
                predictions[i]
                for predictions
                in model_predictions
            ]

            union = set()

            for ranking in rank_lists:

                union.update(ranking)

            # Match training candidate order exactly.

            candidates = sorted(
                union,
                key=item_lookup.__getitem__
            )

            indices = np.asarray(
                [
                    item_lookup[item_id]
                    for item_id in candidates
                ],
                dtype=np.int32
            )

            # Reuse the original training function.

            features = extract_query_features(
                query=query,
                query_text=query_texts[i],
                candidates=candidates,
                rank_lists=rank_lists[:3],
                product_indices=indices,
                product_metadata=product_metadata,
                word_model=word_model,
                char_model=char_model,
                word_query_vector=word_queries[i],
                char_query_vector=char_queries[i],
                neural_bundle=neural_bundle
            )


            extra=extract_extra(
                query,query_texts[i],candidates,indices,
                product_metadata,word_model,char_model,
                resources
            )

            features=np.concatenate(
                [features,extra],axis=1
            )

            n = len(candidates)

            assert n == groups[i]

            assert features.shape == (
                n,
                N_FEATURES
            )

            assert np.isfinite(features).all()

            end = offset + n

            X[offset:end] = features

            product_rows[offset:end] = indices

            offset = end

            if (i + 1) % 500 == 0:

                X.flush()
                product_rows.flush()

                progress.set_postfix(
                    rows=f"{offset:,}"
                )

    # ==============================
    # Final verification
    # ==============================

    assert offset == total_rows

    assert int(groups.sum()) == total_rows

    assert len(groups) == len(query_ids)

    X.flush()
    product_rows.flush()

    elapsed = time.time() - start_time

    # Write metadata last as completion marker.

    metadata = {
        "split": "test",
        "complete": True,
        "seed": SEED,
        "smoke_test": args.smoke_test,
        "query_ids": query_ids,
        "feature_names": FEATURE_NAMES,
        "feature_count": N_FEATURES,
        "query_count": len(query_ids),
        "candidate_pairs": total_rows,
        "runtime_seconds": elapsed
    }

    save_json(
        metadata_path,
        metadata
    )

    print("\n===== TEST FEATURE SUMMARY =====")

    print("Queries:", len(query_ids))

    print("Candidate pairs:", f"{total_rows:,}")

    print("Features:", N_FEATURES)

    print("Feature matrix:", X.shape)

    print(
        "Average candidates:",
        round(total_rows / len(query_ids), 2)
    )

    print(
        "Runtime:",
        round(elapsed, 2),
        "seconds"
    )

    print("Training and test feature schema: MATCH")

    print("\nTEST FEATURE EXTRACTION COMPLETED!")

    del X
    del product_rows
    del word_model
    del char_model
    del neural_bundle

    gc.collect()


if __name__ == "__main__":
    main()
