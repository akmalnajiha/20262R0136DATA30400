
import json
import time
import re
import gc
import argparse

import joblib
import numpy as np
import torch

from collections import defaultdict
from numpy.lib.format import open_memmap
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import (
    set_seed,
    CHECKPOINT_DIR,
    EXPERIMENT_DIR
)

from preprocess import (
    load_datasets,
    prepare_queries,
    clean_text
)

from split_data import create_validation_split

from generate_training_candidates import (
    load_json,
    save_json,
    align_predictions
)


# ==============================
# Configuration
# ==============================

CANDIDATE_K = 200
MISSING_RANK = CANDIDATE_K + 1

RRF_K = 20

FUSION_WEIGHTS = np.array(
    [2.0, 1.0, 3.0],
    dtype=np.float32
)

CANDIDATE_DIR = (
    CHECKPOINT_DIR / "reranker_candidates"
)

OOF_DIR = (
    CHECKPOINT_DIR / "oof_encoders"
)

VALIDATION_DIR = (
    CHECKPOINT_DIR / "neural_fusion"
)

OUTPUT_DIR = (
    CHECKPOINT_DIR / "reranker_features"
)

FEATURE_NAMES = [
    # Retrieval ranks
    "word_rank",
    "char_rank",
    "neural_rank",

    # Reciprocal ranks
    "word_reciprocal_rank",
    "char_reciprocal_rank",
    "neural_reciprocal_rank",

    # Fusion and agreement
    "rrf_score",
    "retrieval_count",
    "best_rank",
    "mean_rank",

    # Actual similarity
    "word_cosine",
    "char_cosine",
    "neural_cosine",

    # Relative similarities
    "word_gap_from_max",
    "char_gap_from_max",
    "neural_gap_from_max",
    "word_zscore",
    "char_zscore",
    "neural_zscore",

    # Metadata matching
    "title_coverage",
    "title_jaccard",
    "title_exact_match",
    "store_coverage",
    "store_jaccard",
    "store_exact_match",

    # Individual review matching
    "review_title_max",
    "review_title_mean",
    "review_title_min",
    "review_store_max",
    "review_store_mean",
    "review_store_min",

    # Text statistics
    "query_word_count",
    "title_word_count",
    "store_word_count"
]

N_FEATURES = len(FEATURE_NAMES)

assert N_FEATURES == 34

TOKEN_PATTERN = re.compile(r"\b\w+\b")


# ==============================
# Text utilities
# ==============================

def tokenize(text):

    return TOKEN_PATTERN.findall(
        text.lower()
    )


def normalized_phrase(text):

    return " ".join(tokenize(text))


def coverage(a, b):

    if not b:
        return 0.0

    return len(a & b) / len(b)


def jaccard(a, b):

    union = len(a | b)

    if union == 0:
        return 0.0

    return len(a & b) / union


def exact_match(query, phrase):

    if not phrase:
        return 0.0

    return float(
        (" " + phrase + " ")
        in (" " + query + " ")
    )


# ==============================
# Product metadata
# ==============================

def prepare_product_metadata(catalog):

    metadata = {}

    for product in tqdm(
        catalog,
        desc="Preparing product metadata"
    ):

        item_id = product["item_id"]

        title = clean_text(
            product.get("title", "")
        )

        store = clean_text(
            product.get("store", "")
        )

        title_tokens = tokenize(title)
        store_tokens = tokenize(store)

        metadata[item_id] = {
            "title_tokens": set(title_tokens),
            "store_tokens": set(store_tokens),
            "title_phrase": " ".join(title_tokens),
            "store_phrase": " ".join(store_tokens),
            "title_length": len(title_tokens),
            "store_length": len(store_tokens)
        }

    return metadata


# ==============================
# Neural embedding loading
# ==============================

def load_embedding_bundle(
    product_path,
    query_path,
    catalog_ids
):

    product_data = torch.load(
        product_path,
        map_location="cpu",
        weights_only=True
    )

    query_data = torch.load(
        query_path,
        map_location="cpu",
        weights_only=True
    )

    saved_item_ids = list(
        product_data["item_ids"]
    )

    assert saved_item_ids == catalog_ids

    product_embeddings = (
        product_data["embeddings"]
        .float()
        .contiguous()
        .numpy()
    )

    query_embeddings = (
        query_data["embeddings"]
        .float()
        .contiguous()
        .numpy()
    )

    query_ids = list(
        query_data["query_ids"]
    )

    assert len(query_ids) == len(
        query_embeddings
    )

    assert len(set(query_ids)) == len(
        query_ids
    )

    assert len(product_embeddings) == len(
        catalog_ids
    )

    query_lookup = {
        qid: i
        for i, qid in enumerate(query_ids)
    }

    return {
        "products": product_embeddings,
        "queries": query_embeddings,
        "query_lookup": query_lookup
    }


def load_neural_features(
    split_name,
    catalog_ids
):

    bundles = {}
    query_to_bundle = {}

    if split_name == "train":

        for fold in range(1, 4):

            fold_dir = (
                OOF_DIR / f"fold_{fold}"
            )

            bundle = load_embedding_bundle(
                fold_dir / "product_embeddings.pt",
                fold_dir / "query_embeddings.pt",
                catalog_ids
            )

            bundles[fold] = bundle

            for qid in bundle["query_lookup"]:

                assert qid not in query_to_bundle

                query_to_bundle[qid] = fold

    else:

        bundle = load_embedding_bundle(
            VALIDATION_DIR
            / "product_embeddings_v1.pt",

            VALIDATION_DIR
            / "val_embeddings_v1.pt",

            catalog_ids
        )

        bundles[0] = bundle

        for qid in bundle["query_lookup"]:

            query_to_bundle[qid] = 0

    return bundles, query_to_bundle


# ==============================
# Candidate loading
# ==============================

def load_candidates(
    split_name,
    query_ids
):

    if split_name == "train":

        paths = [
            CANDIDATE_DIR
            / "train_word_candidates.json",

            CANDIDATE_DIR
            / "train_char_candidates.json",

            OOF_DIR
            / "all_oof_candidates.json"
        ]

    else:

        paths = [
            VALIDATION_DIR
            / "val_word_candidates.json",

            VALIDATION_DIR
            / "val_char_candidates.json",

            VALIDATION_DIR
            / "val_neural_candidates.json"
        ]

    predictions = []

    for path in paths:

        saved = load_json(path)

        aligned = align_predictions(
            saved,
            query_ids
        )

        predictions.append(aligned)

    return predictions


# ==============================
# Similarity functions
# ==============================

def sparse_cosine(
    model,
    query_vector,
    product_indices
):

    candidate_matrix = (
        model.product_matrix[product_indices]
    )

    scores = (
        candidate_matrix @ query_vector.T
    )

    return (
        scores.toarray()
        .ravel()
        .astype(np.float32)
    )


def relative_features(scores):

    gap = scores - scores.max()

    std = scores.std()

    if std < 1e-8:

        zscore = np.zeros_like(scores)

    else:

        zscore = (
            scores - scores.mean()
        ) / std

    return gap, zscore


# ==============================
# Extract one query
# ==============================

def extract_query_features(
    query,
    query_text,
    candidates,
    rank_lists,
    product_indices,
    product_metadata,
    word_model,
    char_model,
    word_query_vector,
    char_query_vector,
    neural_bundle
):

    n = len(candidates)

    X = np.zeros(
        (n, N_FEATURES),
        dtype=np.float32
    )

    # --------------------------
    # Retrieval ranks
    # --------------------------

    rank_maps = [
        {
            item_id: rank
            for rank, item_id in enumerate(
                ranking,
                start=1
            )
        }
        for ranking in rank_lists
    ]

    ranks = np.array([
        [
            mapping.get(
                item_id,
                MISSING_RANK
            )
            for mapping in rank_maps
        ]
        for item_id in candidates
    ], dtype=np.float32)

    retrieved = ranks <= CANDIDATE_K

    reciprocal = np.where(
        retrieved,
        1.0 / ranks,
        0.0
    )

    rrf_scores = (
        np.where(
            retrieved,
            1.0 / (RRF_K + ranks),
            0.0
        ) @ FUSION_WEIGHTS
    )

    X[:, 0:3] = ranks
    X[:, 3:6] = reciprocal

    X[:, 6] = rrf_scores

    X[:, 7] = retrieved.sum(axis=1)

    X[:, 8] = ranks.min(axis=1)

    X[:, 9] = ranks.mean(axis=1)

    # --------------------------
    # Actual cosine similarity
    # --------------------------

    word_scores = sparse_cosine(
        word_model,
        word_query_vector,
        product_indices
    )

    char_scores = sparse_cosine(
        char_model,
        char_query_vector,
        product_indices
    )

    query_index = neural_bundle[
        "query_lookup"
    ][query["query_id"]]

    neural_query = neural_bundle[
        "queries"
    ][query_index]

    neural_products = neural_bundle[
        "products"
    ][product_indices]

    neural_scores = (
        neural_products @ neural_query
    )

    X[:, 10] = word_scores
    X[:, 11] = char_scores
    X[:, 12] = neural_scores

    # --------------------------
    # Relative similarity
    # --------------------------

    for i, scores in enumerate([
        word_scores,
        char_scores,
        neural_scores
    ]):

        gap, zscore = relative_features(
            scores
        )

        X[:, 13 + i] = gap
        X[:, 16 + i] = zscore

    # --------------------------
    # Review text preparation
    # --------------------------

    query_tokens_list = tokenize(
        query_text
    )

    query_tokens = set(
        query_tokens_list
    )

    query_phrase = " ".join(
        query_tokens_list
    )

    review_token_sets = [
        set(
            tokenize(
                clean_text(
                    review.get("text", "")
                )
            )
        )
        for review in query["reviews"]
    ]

    assert len(review_token_sets) == 5

    # --------------------------
    # Metadata matching
    # --------------------------

    for i, item_id in enumerate(
        candidates
    ):

        product = product_metadata[
            item_id
        ]

        title_tokens = product[
            "title_tokens"
        ]

        store_tokens = product[
            "store_tokens"
        ]

        X[i, 19] = coverage(
            query_tokens,
            title_tokens
        )

        X[i, 20] = jaccard(
            query_tokens,
            title_tokens
        )

        X[i, 21] = exact_match(
            query_phrase,
            product["title_phrase"]
        )

        X[i, 22] = coverage(
            query_tokens,
            store_tokens
        )

        X[i, 23] = jaccard(
            query_tokens,
            store_tokens
        )

        X[i, 24] = exact_match(
            query_phrase,
            product["store_phrase"]
        )

        # Individual review overlap

        title_scores = [
            coverage(tokens, title_tokens)
            for tokens in review_token_sets
        ]

        store_scores = [
            coverage(tokens, store_tokens)
            for tokens in review_token_sets
        ]

        X[i, 25] = max(title_scores)
        X[i, 26] = sum(title_scores) / 5
        X[i, 27] = min(title_scores)

        X[i, 28] = max(store_scores)
        X[i, 29] = sum(store_scores) / 5
        X[i, 30] = min(store_scores)

        # Length features

        X[i, 31] = len(
            query_tokens_list
        )

        X[i, 32] = product[
            "title_length"
        ]

        X[i, 33] = product[
            "store_length"
        ]


    X[:,34:] = extract_extra(
        query,query_text,candidates,product_indices,
        product_metadata,word_model,char_model,EXTRA_RESOURCES
    )

    assert np.isfinite(X).all()

    return X


# ==============================
# Process complete dataset split
# ==============================

def process_split(
    split_name,
    dataset,
    catalog_ids,
    product_metadata,
    word_model,
    char_model,
    output_dir,
    limit=None
):

    split_start = time.time()

    print(
        f"\n===== EXTRACTING "
        f"{split_name.upper()} FEATURES ====="
    )

    query_ids, query_texts = prepare_queries(
        dataset
    )

    query_ids = list(query_ids)

    assert query_ids == [
        q["query_id"] for q in dataset
    ]

    model_predictions = load_candidates(
        split_name,
        query_ids
    )

    bundles, query_to_bundle = (
        load_neural_features(
            split_name,
            catalog_ids
        )
    )

    assert set(query_ids) == set(
        query_to_bundle
    )

    # Optional small smoke test

    if limit is not None:

        dataset = dataset[:limit]

        query_ids = query_ids[:limit]

        query_texts = query_texts[:limit]

        model_predictions = [
            predictions[:limit]
            for predictions
            in model_predictions
        ]

    item_lookup = {
        item_id: index
        for index, item_id
        in enumerate(catalog_ids)
    }

    # Determine candidate counts
    # before allocating feature arrays

    group_sizes = []

    for i in range(len(dataset)):

        union = set()

        for predictions in model_predictions:

            union.update(predictions[i])

        group_sizes.append(len(union))

    total_rows = sum(group_sizes)

    print("Queries:", len(dataset))
    print("Candidate pairs:", total_rows)
    print("Features per pair:", N_FEATURES)

    split_dir = output_dir / split_name
    split_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata_path = (
        split_dir / "metadata.json"
    )

    # Remove completion marker before writing
    if metadata_path.exists():
        metadata_path.unlink()

    # Memory-mapped arrays

    X = open_memmap(
        split_dir / "features.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total_rows, N_FEATURES)
    )

    y = open_memmap(
        split_dir / "labels.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(total_rows,)
    )

    product_rows = open_memmap(
        split_dir / "product_indices.npy",
        mode="w+",
        dtype=np.int32,
        shape=(total_rows,)
    )

    groups = np.asarray(
        group_sizes,
        dtype=np.int32
    )

    np.save(
        split_dir / "groups.npy",
        groups
    )

    # Transform each query only once

    print("Transforming Word queries...")

    word_queries = (
        word_model.vectorizer.transform(
            query_texts
        )
    ).tocsr()

    print("Transforming Char queries...")

    char_queries = (
        char_model.vectorizer.transform(
            query_texts
        )
    ).tocsr()

    offset = 0
    positive_count = 0
    missing_count = 0

    # Single-threaded BLAS avoids overhead
    # for thousands of small matrix products.

    with threadpool_limits(limits=1):

        progress = tqdm(
            range(len(dataset)),
            desc=f"{split_name} features"
        )

        for i in progress:

            query = dataset[i]
            qid = query_ids[i]

            rank_lists = [
                predictions[i]
                for predictions
                in model_predictions
            ]

            # Deterministic candidate ordering

            union = set()

            for ranking in rank_lists:

                union.update(ranking)

            candidates = sorted(
                union,
                key=item_lookup.__getitem__
            )

            indices = np.array([
                item_lookup[item_id]
                for item_id in candidates
            ], dtype=np.int32)

            neural_bundle = bundles[
                query_to_bundle[qid]
            ]

            features = extract_query_features(
                query=query,
                query_text=query_texts[i],
                candidates=candidates,
                rank_lists=rank_lists,
                product_indices=indices,
                product_metadata=product_metadata,
                word_model=word_model,
                char_model=char_model,
                word_query_vector=word_queries[i],
                char_query_vector=char_queries[i],
                neural_bundle=neural_bundle
            )

            # Ground truth is used ONLY for labels.

            correct_item = query["item_id"]

            labels = np.array([
                int(item_id == correct_item)
                for item_id in candidates
            ], dtype=np.uint8)

            n = len(candidates)

            assert n == groups[i]
            assert labels.sum() <= 1

            end = offset + n

            X[offset:end] = features
            y[offset:end] = labels
            product_rows[offset:end] = indices

            offset = end

            positive_count += int(
                labels.sum()
            )

            missing_count += int(
                labels.sum() == 0
            )

            if (i + 1) % 500 == 0:

                X.flush()
                y.flush()
                product_rows.flush()

                progress.set_postfix(
                    rows=f"{offset:,}"
                )

    assert offset == total_rows

    assert positive_count + missing_count == (
        len(dataset)
    )

    X.flush()
    y.flush()
    product_rows.flush()

    elapsed = time.time() - split_start

    metadata = {
        "split": split_name,
        "complete": True,
        "query_ids": query_ids,
        "feature_names": FEATURE_NAMES,
        "feature_count": N_FEATURES,
        "query_count": len(dataset),
        "candidate_pairs": total_rows,
        "positive_count": positive_count,
        "missing_count": missing_count,
        "candidate_coverage":
            positive_count / len(dataset),
        "runtime_seconds": elapsed
    }

    # Write metadata last as completion marker

    save_json(
        metadata_path,
        metadata
    )

    print(
        f"\n===== {split_name.upper()} "
        "FEATURE SUMMARY ====="
    )

    for key in [
        "query_count",
        "candidate_pairs",
        "feature_count",
        "positive_count",
        "missing_count",
        "candidate_coverage",
        "runtime_seconds"
    ]:

        print(f"{key}: {metadata[key]}")

    del X
    del y
    del product_rows
    del bundles
    del word_queries
    del char_queries
    del model_predictions

    gc.collect()

    # Return aggregate results only

    return {
        key: value
        for key, value in metadata.items()
        if key != "query_ids"
    }


# ==============================
# Main experiment
# ==============================


from E22D_features import NEW_NAMES, initialize, extract_extra

ORIGINAL_N = N_FEATURES
ORIGINAL_EXTRACT = extract_query_features
FEATURE_NAMES = list(FEATURE_NAMES) + NEW_NAMES
N_FEATURES = len(FEATURE_NAMES)
assert N_FEATURES == 58

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.limit is not None:

        assert args.limit > 0

    set_seed()

    start_time = time.time()

    print("===== RERANKER FEATURE EXTRACTION =====")

    print("Features:", N_FEATURES)

    if args.limit is not None:

        print(
            "SMOKE TEST MODE:",
            args.limit,
            "queries per split"
        )

        output_dir = (
            CHECKPOINT_DIR
            / "E22D_features_smoke"
        )

    else:

        output_dir = CHECKPOINT_DIR/"E22D_features"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    catalog, train, test = load_datasets()

    train_set, val_set = (
        create_validation_split(train)
    )

    train_ids = {
        q["query_id"] for q in train_set
    }

    val_ids = {
        q["query_id"] for q in val_set
    }

    assert train_ids.isdisjoint(val_ids)

    # Load fitted lexical indexes

    print("\nLoading Word TF-IDF index...")

    word_model = joblib.load(
        CANDIDATE_DIR
        / "word_tfidf_index.joblib"
    )

    print("Loading Character TF-IDF index...")

    char_model = joblib.load(
        CANDIDATE_DIR
        / "char_tfidf_index.joblib"
    )

    catalog_ids = list(
        word_model.item_ids
    )

    assert catalog_ids == list(
        char_model.item_ids
    )

    assert len(catalog_ids) == 50000

    assert len(set(catalog_ids)) == 50000

    # Save catalog ordering
    save_json(
        output_dir / "catalog_ids.json",
        catalog_ids
    )

    product_metadata = (
        prepare_product_metadata(
            catalog
        )
    )

    assert set(catalog_ids) == set(
        product_metadata
    )

    # Extract training features


    EXTRA_RESOURCES = initialize(
        catalog,catalog_ids,product_metadata
    )

    train_results = process_split(
        split_name="train",
        dataset=train_set,
        catalog_ids=catalog_ids,
        product_metadata=product_metadata,
        word_model=word_model,
        char_model=char_model,
        output_dir=output_dir,
        limit=args.limit
    )

    # Extract validation features

    val_results = process_split(
        split_name="validation",
        dataset=val_set,
        catalog_ids=catalog_ids,
        product_metadata=product_metadata,
        word_model=word_model,
        char_model=char_model,
        output_dir=output_dir,
        limit=args.limit
    )

    elapsed = time.time() - start_time

    output = {
        "feature_count": N_FEATURES,
        "feature_names": FEATURE_NAMES,
        "train": train_results,
        "validation": val_results,
        "total_runtime_seconds": elapsed
    }

    if args.limit is None:

        save_json(
            EXPERIMENT_DIR
            / "E22D_feature_results.json",
            output
        )

    else:

        save_json(
            output_dir
            / "smoke_test_results.json",
            output
        )

    print("\n===== FINAL FEATURE SUMMARY =====")

    print(
        "Training pairs:",
        f"{train_results['candidate_pairs']:,}"
    )

    print(
        "Validation pairs:",
        f"{val_results['candidate_pairs']:,}"
    )

    print("Features per pair:", N_FEATURES)

    print(
        "Training coverage:",
        train_results["candidate_coverage"]
    )

    print(
        "Validation coverage:",
        val_results["candidate_coverage"]
    )

    print(
        "Total runtime:",
        round(elapsed, 2),
        "seconds"
    )

    print("\nFeature extraction completed!")
