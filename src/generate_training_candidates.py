
import json
import time
import gc

import joblib
import numpy as np

from config import (
    set_seed,
    EXPERIMENT_DIR,
    CHECKPOINT_DIR
)

from preprocess import (
    load_datasets,
    prepare_queries
)

from split_data import create_validation_split

from weighted_tfidf import (
    prepare_weighted_catalog,
    CONFIGURATIONS
)

from tfidf_retrieval import WordTFIDFRetriever
from char_tfidf import CharTFIDFRetriever

from hybrid_retrieval import reciprocal_rank_fusion

from evaluate import (
    evaluate_retrieval,
    print_results
)


# ==============================
# Configuration
# ==============================

CANDIDATE_K = 200
QUERY_BATCH_SIZE = 500

FUSION_WEIGHTS = [2.0, 1.0, 3.0]
RRF_K = 20

OUTPUT_DIR = CHECKPOINT_DIR / "reranker_candidates"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OOF_PATH = (
    CHECKPOINT_DIR
    / "oof_encoders"
    / "all_oof_candidates.json"
)

VALIDATION_DIR = (
    CHECKPOINT_DIR / "neural_fusion"
)


# ==============================
# Utility functions
# ==============================

def save_json(path, data):

    temporary_path = path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(data, f)

    temporary_path.replace(path)

    print("Saved:", path)


def load_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def retrieve_in_batches(
    model,
    texts,
    retrieval_batch_size,
    name
):

    predictions = []

    for start in range(
        0,
        len(texts),
        QUERY_BATCH_SIZE
    ):

        end = min(
            start + QUERY_BATCH_SIZE,
            len(texts)
        )

        batch_predictions = model.retrieve(
            texts[start:end],
            top_k=CANDIDATE_K,
            batch_size=retrieval_batch_size
        )

        predictions.extend(batch_predictions)

        print(
            f"{name}: "
            f"{end}/{len(texts)} queries",
            flush=True
        )

    assert len(predictions) == len(texts)

    return predictions


def align_predictions(
    saved,
    expected_query_ids
):

    saved_ids = saved["query_ids"]

    assert len(saved_ids) == len(
        saved["predictions"]
    )

    assert len(set(saved_ids)) == len(saved_ids)

    assert set(saved_ids) == set(
        expected_query_ids
    )

    lookup = dict(
        zip(
            saved_ids,
            saved["predictions"]
        )
    )

    return [
        lookup[qid]
        for qid in expected_query_ids
    ]


# ==============================
# Candidate union statistics
# ==============================

def union_statistics(
    model_predictions,
    ground_truth
):

    sizes = []
    hits = 0

    for i, truth in enumerate(ground_truth):

        candidates = set()

        for predictions in model_predictions:
            candidates.update(predictions[i])

        sizes.append(len(candidates))

        if truth in candidates:
            hits += 1

    return {
        "coverage": hits / len(ground_truth),
        "correct_candidates": hits,
        "missing_candidates":
            len(ground_truth) - hits,
        "total_queries": len(ground_truth),
        "total_candidate_pairs": int(sum(sizes)),
        "mean_candidates": float(np.mean(sizes)),
        "min_candidates": int(min(sizes)),
        "max_candidates": int(max(sizes))
    }


# ==============================
# Main experiment
# ==============================

if __name__ == "__main__":

    set_seed()

    start_time = time.time()

    print("===== RERANKER CANDIDATE GENERATION =====")

    catalog, train, test = load_datasets()

    train_set, val_set = create_validation_split(
        train
    )

    train_ids, train_texts = prepare_queries(
        train_set
    )

    val_ids, val_texts = prepare_queries(
        val_set
    )

    train_ids = list(train_ids)
    val_ids = list(val_ids)

    train_truth = [
        q["item_id"] for q in train_set
    ]

    val_truth = [
        q["item_id"] for q in val_set
    ]

    assert len(train_ids) == 18000
    assert len(val_ids) == 2000

    assert set(train_ids).isdisjoint(val_ids)

    assert train_ids == [
        q["query_id"] for q in train_set
    ]

    assert val_ids == [
        q["query_id"] for q in val_set
    ]

    print("Training queries:", len(train_ids))
    print("Validation queries:", len(val_ids))

    # ==============================
    # Load OOF neural predictions
    # ==============================

    print("\n===== LOADING OOF CANDIDATES =====")

    oof_data = load_json(OOF_PATH)

    train_neural = align_predictions(
        oof_data,
        train_ids
    )

    oof_truth_lookup = dict(
        zip(
            oof_data["query_ids"],
            oof_data["ground_truth"]
        )
    )

    assert train_truth == [
        oof_truth_lookup[qid]
        for qid in train_ids
    ]

    print("OOF predictions verified.")

    # ==============================
    # Weighted catalog
    # ==============================

    metadata_weights = CONFIGURATIONS[
        "E_title_dominant"
    ]

    item_ids, weighted_docs = (
        prepare_weighted_catalog(
            catalog,
            metadata_weights
        )
    )

    item_ids = list(item_ids)

    assert len(item_ids) == 50000
    assert len(set(item_ids)) == 50000

    catalog_ids = set(item_ids)

    print("Catalog products:", len(item_ids))

    # ==============================
    # Word TF-IDF
    # ==============================

    print("\n===== WORD TF-IDF =====")

    word_index_path = (
        OUTPUT_DIR / "word_tfidf_index.joblib"
    )

    word_candidates_path = (
        OUTPUT_DIR / "train_word_candidates.json"
    )

    if (
        word_index_path.exists()
        and word_candidates_path.exists()
    ):

        print("Loading saved Word candidates.")

        train_word = align_predictions(
            load_json(word_candidates_path),
            train_ids
        )

    else:

        word_model = WordTFIDFRetriever()

        word_model.fit(
            item_ids,
            weighted_docs
        )

        train_word = retrieve_in_batches(
            word_model,
            train_texts,
            retrieval_batch_size=64,
            name="Word TF-IDF"
        )

        print("Saving fitted Word index...")

        joblib.dump(
            word_model,
            word_index_path,
            compress=0
        )

        save_json(
            word_candidates_path,
            {
                "query_ids": train_ids,
                "predictions": train_word
            }
        )

        del word_model
        gc.collect()

    word_results = evaluate_retrieval(
        train_word,
        train_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    print_results(word_results)

    # ==============================
    # Character TF-IDF
    # ==============================

    print("\n===== CHARACTER TF-IDF =====")

    char_index_path = (
        OUTPUT_DIR / "char_tfidf_index.joblib"
    )

    char_candidates_path = (
        OUTPUT_DIR / "train_char_candidates.json"
    )

    if (
        char_index_path.exists()
        and char_candidates_path.exists()
    ):

        print("Loading saved Character candidates.")

        train_char = align_predictions(
            load_json(char_candidates_path),
            train_ids
        )

    else:

        char_model = CharTFIDFRetriever(
            ngram_range=(3, 5)
        )

        char_model.fit(
            item_ids,
            weighted_docs
        )

        train_char = retrieve_in_batches(
            char_model,
            train_texts,
            retrieval_batch_size=32,
            name="Character TF-IDF"
        )

        print("Saving fitted Character index...")

        joblib.dump(
            char_model,
            char_index_path,
            compress=0
        )

        save_json(
            char_candidates_path,
            {
                "query_ids": train_ids,
                "predictions": train_char
            }
        )

        del char_model
        gc.collect()

    char_results = evaluate_retrieval(
        train_char,
        train_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    print_results(char_results)

    del weighted_docs
    gc.collect()

    # ==============================
    # Load validation candidates
    # ==============================

    print("\n===== LOADING VALIDATION CANDIDATES =====")

    val_word = align_predictions(
        load_json(
            VALIDATION_DIR
            / "val_word_candidates.json"
        ),
        val_ids
    )

    val_char = align_predictions(
        load_json(
            VALIDATION_DIR
            / "val_char_candidates.json"
        ),
        val_ids
    )

    val_neural = align_predictions(
        load_json(
            VALIDATION_DIR
            / "val_neural_candidates.json"
        ),
        val_ids
    )

    print("Validation candidates verified.")

    # ==============================
    # Candidate integrity checks
    # ==============================

    print("\n===== CANDIDATE INTEGRITY CHECKS =====")

    for name, predictions, expected_size in [
        ("Train Word", train_word, len(train_ids)),
        ("Train Char", train_char, len(train_ids)),
        ("Train Neural", train_neural, len(train_ids)),
        ("Val Word", val_word, len(val_ids)),
        ("Val Char", val_char, len(val_ids)),
        ("Val Neural", val_neural, len(val_ids))
    ]:

        assert len(predictions) == expected_size

        for candidates in predictions:

            assert len(candidates) == CANDIDATE_K

            assert len(set(candidates)) == len(
                candidates
            )

            assert all(
                item_id in catalog_ids
                for item_id in candidates
            )

        print(name, ": PASS")

    # ==============================
    # Candidate union coverage
    # ==============================

    print("\n===== CANDIDATE UNION STATISTICS =====")

    train_models = [
        train_word,
        train_char,
        train_neural
    ]

    val_models = [
        val_word,
        val_char,
        val_neural
    ]

    train_stats = union_statistics(
        train_models,
        train_truth
    )

    val_stats = union_statistics(
        val_models,
        val_truth
    )

    for name, stats in [
        ("TRAIN OOF", train_stats),
        ("VALIDATION", val_stats)
    ]:

        print(f"\n{name}")

        for key, value in stats.items():
            print(f"{key}: {value}")

    # ==============================
    # Evaluate training fusion
    # ==============================

    print("\n===== TRAIN OOF FUSION =====")

    train_fused = reciprocal_rank_fusion(
        train_models,
        FUSION_WEIGHTS,
        rrf_k=RRF_K,
        top_k=200
    )

    train_fusion_results = evaluate_retrieval(
        train_fused,
        train_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    print_results(train_fusion_results)

    save_json(
        OUTPUT_DIR / "train_fused_candidates.json",
        {
            "query_ids": train_ids,
            "predictions": train_fused
        }
    )

    # ==============================
    # Verify validation fusion
    # ==============================

    print("\n===== VALIDATION FUSION =====")

    val_fused = reciprocal_rank_fusion(
        val_models,
        FUSION_WEIGHTS,
        rrf_k=RRF_K,
        top_k=200
    )

    val_fusion_results = evaluate_retrieval(
        val_fused,
        val_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    print_results(val_fusion_results)

    # ==============================
    # Save aggregate results
    # ==============================

    elapsed = time.time() - start_time

    output = {
        "candidate_k_per_model": CANDIDATE_K,
        "fusion_weights": FUSION_WEIGHTS,
        "rrf_k": RRF_K,
        "training_queries": len(train_ids),
        "validation_queries": len(val_ids),
        "train_word_metrics": word_results,
        "train_char_metrics": char_results,
        "train_candidate_union": train_stats,
        "validation_candidate_union": val_stats,
        "train_oof_fusion": train_fusion_results,
        "validation_fusion": val_fusion_results,
        "total_runtime_seconds": elapsed
    }

    save_json(
        EXPERIMENT_DIR
        / "reranker_candidate_results.json",
        output
    )

    print("\n===== FINAL CANDIDATE SUMMARY =====")

    print("Training queries:", len(train_ids))
    print("Validation queries:", len(val_ids))

    print(
        "Training union coverage:",
        f"{train_stats['coverage']:.4f}"
    )

    print(
        "Validation union coverage:",
        f"{val_stats['coverage']:.4f}"
    )

    print(
        "Training candidate pairs:",
        f"{train_stats['total_candidate_pairs']:,}"
    )

    print(
        "Validation candidate pairs:",
        f"{val_stats['total_candidate_pairs']:,}"
    )

    print(
        "Average training candidates:",
        f"{train_stats['mean_candidates']:.2f}"
    )

    print(
        "Training fusion R@10:",
        train_fusion_results["Recall@10"]
    )

    print(
        "Validation fusion R@10:",
        val_fusion_results["Recall@10"]
    )

    print(f"\nTotal runtime: {elapsed:.2f}s")

    print("\nCandidate generation completed!")
