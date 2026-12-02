
import argparse
import gc
import json
import time

import joblib
import torch

from config import (
    SEED,
    set_seed,
    CHECKPOINT_DIR,
    EXPERIMENT_DIR
)

from preprocess import (
    load_datasets,
    prepare_queries
)

from neural_fusion import (
    FineTunedRetriever,
    CANDIDATE_K,
    MAX_LENGTH
)
from bm25_retrieval import BM25Retriever

from preprocess import prepare_catalog

from weighted_tfidf import (
    prepare_weighted_catalog,
    CONFIGURATIONS
)
from generate_training_candidates import (
    FUSION_WEIGHTS,
    RRF_K
)
from hybrid_retrieval import reciprocal_rank_fusion
from generate_training_candidates import retrieve_in_batches
# ==============================
# Configuration
# ==============================

OUTPUT_DIR = CHECKPOINT_DIR / "test_candidates"

INDEX_DIR = CHECKPOINT_DIR / "reranker_candidates"

NEURAL_DIR = CHECKPOINT_DIR / "neural_fusion"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================
# Utilities
# ==============================

def save_json(path, data):

    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    temp_path.replace(path)


def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_rankings(
    predictions,
    query_ids,
    valid_item_ids,
    top_k
):

    assert len(predictions) == len(query_ids)

    for prediction in predictions:

        assert len(prediction) == top_k

        assert len(set(prediction)) == top_k

        assert all(
            item_id in valid_item_ids
            for item_id in prediction
        )


def save_rankings(
    filename,
    query_ids,
    predictions,
    valid_item_ids
):

    validate_rankings(
        predictions,
        query_ids,
        valid_item_ids,
        CANDIDATE_K
    )

    path = OUTPUT_DIR / filename

    save_json(
        path,
        {
            "query_ids": query_ids,
            "predictions": predictions
        }
    )

    print("Saved:", path)


def clear_memory():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================
# Main pipeline
# ==============================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    set_seed(SEED)

    start_time = time.time()

    print("===== TEST CANDIDATE GENERATION =====")

    if not torch.cuda.is_available():
        raise RuntimeError("Run this script on AWS GPU.")

    catalog, train, test = load_datasets()

    assert len(catalog) == 50000
    assert len(test) == 19858

    item_ids = [
        product["item_id"]
        for product in catalog
    ]

    valid_item_ids = set(item_ids)

    assert len(valid_item_ids) == 50000

    if args.smoke_test:

        test = test[:20]

        global OUTPUT_DIR

        OUTPUT_DIR = (
            CHECKPOINT_DIR / "test_candidates_smoke"
        )

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        print("SMOKE TEST: 20 test queries")

    query_ids, query_texts = prepare_queries(test)

    assert len(set(query_ids)) == len(query_ids)

    print("Catalog size:", len(item_ids))
    print("Test queries:", len(query_ids))
    print("Candidates per retriever:", CANDIDATE_K)

    del train
  

    clear_memory()

    # ==============================
    # BM25 comparison
    # ==============================

    print("\n===== BM25 RETRIEVAL =====")

    bm25_results = load_json(
        EXPERIMENT_DIR / "bm25_results.json"
    )

    best_bm25 = max(
        bm25_results,
        key=lambda x: x["metrics"]["Recall@10"]
    )

    print("Best BM25 configuration:",
          best_bm25["name"])

    print("k1:", best_bm25["k1"])
    print("b:", best_bm25["b"])
    print("Weighted:", best_bm25["weighted"])

    if best_bm25["weighted"]:

        bm25_item_ids, bm25_documents = (
            prepare_weighted_catalog(
                catalog,
                best_bm25["weights"]
            )
        )

    else:

        bm25_item_ids, bm25_documents = (
            prepare_catalog(catalog)
        )

    assert list(bm25_item_ids) == item_ids

    bm25_model = BM25Retriever(
        k1=best_bm25["k1"],
        b=best_bm25["b"]
    )

    bm25_model.fit(
        bm25_item_ids,
        bm25_documents
    )

    bm25_predictions = bm25_model.retrieve(
        query_texts,
        top_k=100,
        batch_size=64
    )

    validate_rankings(
        bm25_predictions,
        query_ids,
        valid_item_ids,
        top_k=100
    )

    save_json(
        OUTPUT_DIR / "test_bm25_candidates.json",
        {
            "query_ids": query_ids,
            "predictions": bm25_predictions
        }
    )

    save_json(
        OUTPUT_DIR / "bm25_configuration.json",
        best_bm25
    )

    print("BM25 test predictions saved!")

    del bm25_model
    del bm25_documents
    del bm25_predictions
    del bm25_item_ids
    del catalog

    clear_memory()
    # ==============================
    # Word TF-IDF
    # ==============================

    print("\n===== WORD TF-IDF =====")

    word_model = joblib.load(
        INDEX_DIR / "word_tfidf_index.joblib"
    )

    assert list(word_model.item_ids) == item_ids

    word_predictions = retrieve_in_batches(
        word_model,
        query_texts,
        retrieval_batch_size=64,
        name="Test Word TF-IDF"
    )
    save_rankings(
        "test_word_candidates.json",
        query_ids,
        word_predictions,
        valid_item_ids
    )

    del word_model

    clear_memory()

    # ==============================
    # Character TF-IDF
    # ==============================

    print("\n===== CHARACTER TF-IDF =====")

    char_model = joblib.load(
        INDEX_DIR / "char_tfidf_index.joblib"
    )

    assert list(char_model.item_ids) == item_ids

    char_predictions = retrieve_in_batches(
        char_model,
        query_texts,
        retrieval_batch_size=32,
        name="Test Character TF-IDF"
    )

    save_rankings(
        "test_char_candidates.json",
        query_ids,
        char_predictions,
        valid_item_ids
    )

    del char_model

    clear_memory()

    # ==============================
    # Fine-tuned dense retrieval
    # ==============================

    print("\n===== FINE-TUNED BERT =====")

    neural_model = FineTunedRetriever()

    product_cache = torch.load(
        NEURAL_DIR / "product_embeddings_v1.pt",
        map_location="cpu",
        weights_only=False
    )

    assert list(product_cache["item_ids"]) == item_ids

    product_embeddings = product_cache["embeddings"]

    assert product_embeddings.shape[0] == len(item_ids)

    print(
        "Cached product embeddings:",
        product_embeddings.shape
    )

    query_embeddings = neural_model.encode(
        query_texts,
        batch_size=32,
        max_length=MAX_LENGTH,
        description="Encoding test queries"
    )

    assert query_embeddings.shape[0] == len(query_ids)

    torch.save(
        {
            "query_ids": query_ids,
            "embeddings": query_embeddings
        },
        OUTPUT_DIR / "test_embeddings_v1.pt"
    )

    neural_predictions = neural_model.retrieve(
        item_ids,
        product_embeddings,
        query_embeddings,
        top_k=CANDIDATE_K
    )

    save_rankings(
        "test_neural_candidates.json",
        query_ids,
        neural_predictions,
        valid_item_ids
    )

    del neural_model
    del product_cache
    del product_embeddings
    del query_embeddings

    clear_memory()

    # ==============================
    # Hybrid retrieval
    # ==============================

    print("\n===== HYBRID RETRIEVAL =====")

    fusion_results = load_json(
        EXPERIMENT_DIR / "neural_fusion_results.json"
    )

    best_config = fusion_results[
        "best_configuration"
    ]

    fusion_weights = best_config["weights"]

    rrf_k = best_config["rrf_k"]

    print("Configuration:", best_config["name"])
    print("Fusion weights:", fusion_weights)
    print("RRF k:", rrf_k)

    fused_predictions = reciprocal_rank_fusion(
        [
            word_predictions,
            char_predictions,
            neural_predictions
        ],
        fusion_weights,
        rrf_k=rrf_k,
        top_k=CANDIDATE_K
    )

    save_rankings(
        "test_fused_candidates.json",
        query_ids,
        fused_predictions,
        valid_item_ids
    )

        # ==============================
    # RRF configuration used by LightGBM
    # ==============================

    print("\n===== RERANKER RRF CONFIGURATION =====")

    reranker_fused_predictions = reciprocal_rank_fusion(
        [
            word_predictions,
            char_predictions,
            neural_predictions
        ],
        FUSION_WEIGHTS,
        rrf_k=RRF_K,
        top_k=CANDIDATE_K
    )

    save_rankings(
        "test_reranker_fused_candidates.json",
        query_ids,
        reranker_fused_predictions,
        valid_item_ids
    )

    print("Reranker fusion weights:", FUSION_WEIGHTS)
    print("Reranker RRF k:", RRF_K)

    # ==============================
    # Full candidate union
    # ==============================

    print("\n===== FULL CANDIDATE UNION =====")

    candidate_unions = []

    for word, char, neural in zip(
        word_predictions,
        char_predictions,
        neural_predictions
    ):

        union = list(
            dict.fromkeys(
                word + char + neural
            )
        )

        assert len(union) >= CANDIDATE_K

        assert len(union) <= 3 * CANDIDATE_K

        assert all(
            item_id in valid_item_ids
            for item_id in union
        )

        candidate_unions.append(union)

    union_sizes = [
        len(candidates)
        for candidates in candidate_unions
    ]

    save_json(
        OUTPUT_DIR / "test_candidate_union.json",
        {
            "query_ids": query_ids,
            "predictions": candidate_unions
        }
    )

    # ==============================
    # Summary
    # ==============================

    elapsed = time.time() - start_time

    results = {
        "seed": SEED,
        "smoke_test": args.smoke_test,
        "test_queries": len(query_ids),
        "catalog_size": len(item_ids),
        "candidate_k": CANDIDATE_K,
        "fusion_configuration": best_config,
        "candidate_union": {
            "total_pairs": sum(union_sizes),
            "average_size": (
                sum(union_sizes) / len(union_sizes)
            ),
            "minimum_size": min(union_sizes),
            "maximum_size": max(union_sizes)
        },
        "runtime_seconds": elapsed
    }

    save_json(
        OUTPUT_DIR / "test_candidate_results.json",
        results
    )

    print("\n===== FINAL SUMMARY =====")

    print("Test queries:", len(query_ids))

    print(
        "Total candidate pairs:",
        sum(union_sizes)
    )

    print(
        "Average candidates per query:",
        round(
            sum(union_sizes) / len(union_sizes),
            2
        )
    )

    print(f"Runtime: {elapsed:.2f} seconds")

    print("\nTEST CANDIDATE GENERATION COMPLETED!")


if __name__ == "__main__":
    main()
