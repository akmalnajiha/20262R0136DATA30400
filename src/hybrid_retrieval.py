
import json
import time
import gc

from collections import defaultdict

from config import set_seed, EXPERIMENT_DIR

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
from bm25_retrieval import BM25Retriever

from evaluate import (
    evaluate_retrieval,
    print_results
)


# ==============================
# Experimental configuration
# ==============================

CANDIDATE_K = 200

FUSION_CONFIGS = {
    "A_word_char": [1.0, 1.0, 0.0],
    "B_word_dominant": [2.0, 1.0, 0.0],
    "C_equal_ensemble": [1.0, 1.0, 1.0],
    "D_low_bm25": [1.0, 1.0, 0.25],
    "E_word_dominant_bm25": [2.0, 1.0, 0.5],
    "F_char_dominant": [1.0, 2.0, 0.25],
    "G_word_bm25": [1.0, 0.0, 0.5]
}

RRF_K_VALUES = [10, 30, 60]


# ==============================
# Reciprocal Rank Fusion
# ==============================

def reciprocal_rank_fusion(
    model_predictions,
    weights,
    rrf_k=60,
    top_k=100
):

    num_queries = len(model_predictions[0])

    all_predictions = []

    for query_idx in range(num_queries):

        fused_scores = defaultdict(float)

        for predictions, weight in zip(
            model_predictions,
            weights
        ):

            if weight == 0:
                continue

            ranked_items = predictions[query_idx]

            for rank, item_id in enumerate(
                ranked_items,
                start=1
            ):

                fused_scores[item_id] += (
                    weight / (rrf_k + rank)
                )

        ranked_items = sorted(
            fused_scores.items(),
            key=lambda x: (-x[1], x[0])
        )

        all_predictions.append([
            item_id
            for item_id, score in ranked_items[:top_k]
        ])

    return all_predictions


# ==============================
# Candidate union coverage
# ==============================

def candidate_union_recall(
    model_predictions,
    ground_truth
):

    hits = 0

    for i, true_id in enumerate(ground_truth):

        candidates = set()

        for predictions in model_predictions:

            candidates.update(predictions[i])

        if true_id in candidates:
            hits += 1

    return hits / len(ground_truth)


# ==============================
# Validation experiments
# ==============================

if __name__ == "__main__":

    set_seed()

    total_start = time.time()

    print("===== HYBRID RETRIEVAL =====")

    catalog, train, test = load_datasets()

    train_set, val_set = create_validation_split(train)

    val_ids, val_texts = prepare_queries(val_set)

    ground_truth = [
        q["item_id"] for q in val_set
    ]

    weights = CONFIGURATIONS[
        "E_title_dominant"
    ]

    item_ids, documents = prepare_weighted_catalog(
        catalog,
        weights
    )

    # ==============================
    # Model 1: Weighted Word TF-IDF
    # ==============================

    print("\n===== MODEL 1: WORD TF-IDF =====")

    word_model = WordTFIDFRetriever()

    word_model.fit(item_ids, documents)

    word_predictions = word_model.retrieve(
        val_texts,
        top_k=CANDIDATE_K
    )

    word_results = evaluate_retrieval(
        word_predictions,
        ground_truth,
        ks=(10, 50, 100, 200)
    )

    print_results(word_results)

    del word_model
    gc.collect()

    # ==============================
    # Model 2: Character TF-IDF
    # ==============================

    print("\n===== MODEL 2: CHARACTER TF-IDF =====")

    char_model = CharTFIDFRetriever(
        ngram_range=(3, 5)
    )

    char_model.fit(item_ids, documents)

    char_predictions = char_model.retrieve(
        val_texts,
        top_k=CANDIDATE_K,
        batch_size=32
    )

    char_results = evaluate_retrieval(
        char_predictions,
        ground_truth,
        ks=(10, 50, 100, 200)
    )

    print_results(char_results)

    del char_model
    gc.collect()

    # ==============================
    # Model 3: BM25
    # ==============================

    print("\n===== MODEL 3: BM25 =====")

    bm25_model = BM25Retriever(
        k1=2.0,
        b=0.75
    )

    bm25_model.fit(item_ids, documents)

    bm25_predictions = bm25_model.retrieve(
        val_texts,
        top_k=CANDIDATE_K
    )

    bm25_results = evaluate_retrieval(
        bm25_predictions,
        ground_truth,
        ks=(10, 50, 100, 200)
    )

    print_results(bm25_results)

    del bm25_model
    del documents
    gc.collect()

    model_predictions = [
        word_predictions,
        char_predictions,
        bm25_predictions
    ]

    # ==============================
    # Candidate coverage analysis
    # ==============================

    print("\n===== CANDIDATE UNION COVERAGE =====")

    word_char_coverage = candidate_union_recall(
        [word_predictions, char_predictions],
        ground_truth
    )

    all_coverage = candidate_union_recall(
        model_predictions,
        ground_truth
    )

    print(
        f"Word + Char candidate coverage: "
        f"{word_char_coverage:.4f}"
    )

    print(
        f"Word + Char + BM25 candidate coverage: "
        f"{all_coverage:.4f}"
    )

    # ==============================
    # Fusion experiments
    # ==============================

    all_results = []

    for name, fusion_weights in FUSION_CONFIGS.items():

        for rrf_k in RRF_K_VALUES:

            start = time.time()

            predictions = reciprocal_rank_fusion(
                model_predictions,
                fusion_weights,
                rrf_k=rrf_k,
                top_k=100
            )

            results = evaluate_retrieval(
                predictions,
                ground_truth
            )

            experiment = {
                "name": name,
                "weights": fusion_weights,
                "rrf_k": rrf_k,
                "candidate_k": CANDIDATE_K,
                "metrics": results,
                "fusion_runtime_seconds": time.time() - start
            }

            all_results.append(experiment)

            print(
                f"{name:25s} | "
                f"k={rrf_k:2d} | "
                f"R@10: {results['Recall@10']:.4f} | "
                f"R@100: {results['Recall@100']:.4f}"
            )

    # ==============================
    # Final ranking
    # ==============================

    ranked_results = sorted(
        all_results,
        key=lambda x: x["metrics"]["Recall@10"],
        reverse=True
    )

    best = ranked_results[0]

    print("\n===== FINAL EXPERIMENT RANKING =====")

    print(
        "Weighted Word TF-IDF (AWS):",
        word_results["Recall@10"]
    )

    print(
        "Character TF-IDF:",
        char_results["Recall@10"]
    )

    print(
        "BM25:",
        bm25_results["Recall@10"]
    )

    for result in ranked_results:

        print(
            f"{result['name']:25s} | "
            f"k={result['rrf_k']:2d} | "
            f"R@10: {result['metrics']['Recall@10']:.4f} | "
            f"R@100: {result['metrics']['Recall@100']:.4f}"
        )

    print("\nBest configuration:", best["name"])
    print("Best weights:", best["weights"])
    print("Best RRF k:", best["rrf_k"])

    print_results(best["metrics"])

    elapsed = time.time() - total_start

    print(f"\nTotal runtime: {elapsed:.2f}s")

    # Save aggregate results only
    output = {
        "standalone_models": {
            "word_tfidf": word_results,
            "char_tfidf": char_results,
            "bm25": bm25_results
        },
        "candidate_union_coverage": {
            "word_char": word_char_coverage,
            "all_models": all_coverage
        },
        "experiments": ranked_results,
        "best_configuration": best,
        "total_runtime_seconds": elapsed
    }

    output_path = (
        EXPERIMENT_DIR /
        "hybrid_retrieval_results.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(output, f, indent=4)

    print("\nResults saved to:", output_path)

    print("\nAll hybrid experiments completed!")
