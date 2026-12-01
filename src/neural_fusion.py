
import json
import time
import gc

import torch

from transformers import AutoModel, AutoTokenizer

from config import (
    set_seed,
    EXPERIMENT_DIR,
    CHECKPOINT_DIR
)

from preprocess import (
    load_datasets,
    prepare_catalog,
    prepare_queries
)

from split_data import create_validation_split

from weighted_tfidf import (
    prepare_weighted_catalog,
    CONFIGURATIONS
)

from tfidf_retrieval import WordTFIDFRetriever
from char_tfidf import CharTFIDFRetriever
from dense_retrieval import BertDenseRetriever

from hybrid_retrieval import (
    reciprocal_rank_fusion,
    candidate_union_recall
)

from evaluate import (
    evaluate_retrieval,
    print_results
)


# ==============================
# Configuration
# ==============================

DEVICE = "cuda"
CANDIDATE_K = 200
MAX_LENGTH = 256

MODEL_PATH = CHECKPOINT_DIR / "dual_encoder_v1"

CACHE_DIR = CHECKPOINT_DIR / "neural_fusion"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

FUSION_CONFIGS = {
    "A_equal": [1.0, 1.0, 1.0],
    "B_word_dominant": [2.0, 1.0, 1.0],
    "C_neural_dominant": [1.0, 1.0, 2.0],
    "D_strong_neural": [2.0, 1.0, 4.0],
    "E_balanced_hybrid": [2.0, 1.0, 3.0],
    "F_strong_lexical": [4.0, 2.0, 1.0],
    "G_word_bert": [1.0, 0.0, 1.0],
    "H_char_bert": [0.0, 1.0, 1.0],
    "I_lexical_reference": [2.0, 1.0, 0.0],
    "J_neural_reference": [0.0, 0.0, 1.0]
}

RRF_K_VALUES = [5, 10, 20, 30]


# ==============================
# Load fine-tuned BERT
# ==============================

class FineTunedRetriever(BertDenseRetriever):

    def __init__(self):

        print("Loading fine-tuned BERT...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            local_files_only=True
        )

        self.model = AutoModel.from_pretrained(
            MODEL_PATH,
            local_files_only=True,
            use_safetensors=True
        ).to(DEVICE)

        self.model.eval()

        print("Checkpoint:", MODEL_PATH)
        print("Device:", DEVICE)


# ==============================
# Save candidate rankings locally
# ==============================

def save_rankings(filename, query_ids, predictions):

    path = CACHE_DIR / filename

    output = {
        "query_ids": query_ids,
        "predictions": predictions
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f)

    print("Candidate rankings saved:", path)


# ==============================
# Main experiment
# ==============================

if __name__ == "__main__":

    set_seed()

    start_time = time.time()

    if not torch.cuda.is_available():
        raise RuntimeError("Run this experiment on AWS GPU.")

    print("===== LEXICAL + NEURAL FUSION =====")

    catalog, train, test = load_datasets()

    train_set, val_set = create_validation_split(train)

    val_ids, val_texts = prepare_queries(val_set)

    ground_truth = [
        q["item_id"] for q in val_set
    ]

    metadata_weights = CONFIGURATIONS[
        "E_title_dominant"
    ]

    item_ids, weighted_docs = prepare_weighted_catalog(
        catalog,
        metadata_weights
    )

    # ==============================
    # Model 1: Weighted Word TF-IDF
    # ==============================

    print("\n===== WORD TF-IDF =====")

    word_model = WordTFIDFRetriever()

    word_model.fit(item_ids, weighted_docs)

    word_predictions = word_model.retrieve(
        val_texts,
        top_k=CANDIDATE_K
    )

    word_results = evaluate_retrieval(
        word_predictions,
        ground_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    print_results(word_results)

    save_rankings(
        "val_word_candidates.json",
        val_ids,
        word_predictions
    )

    del word_model
    gc.collect()

    # ==============================
    # Model 2: Character TF-IDF
    # ==============================

    print("\n===== CHARACTER TF-IDF =====")

    char_model = CharTFIDFRetriever(
        ngram_range=(3, 5)
    )

    char_model.fit(item_ids, weighted_docs)

    char_predictions = char_model.retrieve(
        val_texts,
        top_k=CANDIDATE_K,
        batch_size=32
    )

    char_results = evaluate_retrieval(
        char_predictions,
        ground_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    print_results(char_results)

    save_rankings(
        "val_char_candidates.json",
        val_ids,
        char_predictions
    )

    del char_model
    del weighted_docs
    gc.collect()

    # ==============================
    # Model 3: Fine-tuned BERT
    # ==============================

    print("\n===== FINE-TUNED BERT =====")

    dense_item_ids, product_docs = prepare_catalog(
        catalog
    )

    assert item_ids == dense_item_ids

    neural_model = FineTunedRetriever()

    product_embeddings = neural_model.encode(
        product_docs,
        batch_size=32,
        max_length=MAX_LENGTH,
        description="Encoding product catalog"
    )

    query_embeddings = neural_model.encode(
        val_texts,
        batch_size=32,
        max_length=MAX_LENGTH,
        description="Encoding validation queries"
    )

    neural_predictions = neural_model.retrieve(
        item_ids,
        product_embeddings,
        query_embeddings,
        top_k=CANDIDATE_K
    )

    neural_results = evaluate_retrieval(
        neural_predictions,
        ground_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    print_results(neural_results)

    save_rankings(
        "val_neural_candidates.json",
        val_ids,
        neural_predictions
    )

    # Save embeddings for future experiments

    torch.save(
        {
            "item_ids": item_ids,
            "embeddings": product_embeddings
        },
        CACHE_DIR / "product_embeddings_v1.pt"
    )

    torch.save(
        {
            "query_ids": val_ids,
            "embeddings": query_embeddings
        },
        CACHE_DIR / "val_embeddings_v1.pt"
    )

    del neural_model
    del product_embeddings
    del query_embeddings

    gc.collect()
    torch.cuda.empty_cache()

    model_predictions = [
        word_predictions,
        char_predictions,
        neural_predictions
    ]

    # ==============================
    # Candidate union coverage
    # ==============================

    print("\n===== CANDIDATE UNION COVERAGE =====")

    coverage = {
        "word_char": candidate_union_recall(
            [word_predictions, char_predictions],
            ground_truth
        ),
        "word_neural": candidate_union_recall(
            [word_predictions, neural_predictions],
            ground_truth
        ),
        "char_neural": candidate_union_recall(
            [char_predictions, neural_predictions],
            ground_truth
        ),
        "all_models": candidate_union_recall(
            model_predictions,
            ground_truth
        )
    }

    for name, score in coverage.items():
        print(f"{name}: {score:.4f}")

    # ==============================
    # Fusion experiments
    # ==============================

    print("\n===== FUSION EXPERIMENTS =====")

    all_results = []

    for name, weights in FUSION_CONFIGS.items():

        for rrf_k in RRF_K_VALUES:

            predictions = reciprocal_rank_fusion(
                model_predictions,
                weights,
                rrf_k=rrf_k,
                top_k=200
            )

            results = evaluate_retrieval(
                predictions,
                ground_truth,
                ks=(1, 5, 10, 20, 50, 100, 200)
            )

            experiment = {
                "name": name,
                "weights": weights,
                "rrf_k": rrf_k,
                "metrics": results
            }

            all_results.append(experiment)

            print(
                f"{name:25s} | "
                f"k={rrf_k:2d} | "
                f"R@10: {results['Recall@10']:.4f} | "
                f"R@100: {results['Recall@100']:.4f} | "
                f"R@200: {results['Recall@200']:.4f}"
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

    print("Weighted Word TF-IDF:",
          word_results["Recall@10"])

    print("Character TF-IDF:",
          char_results["Recall@10"])

    print("Fine-tuned BERT:",
          neural_results["Recall@10"])

    print("Previous lexical ensemble: 0.4600")

    for result in ranked_results[:10]:

        print(
            f"{result['name']:25s} | "
            f"k={result['rrf_k']:2d} | "
            f"R@10: "
            f"{result['metrics']['Recall@10']:.4f} | "
            f"R@100: "
            f"{result['metrics']['Recall@100']:.4f} | "
            f"R@200: "
            f"{result['metrics']['Recall@200']:.4f}"
        )

    print("\nBest configuration:", best["name"])
    print("Best weights:", best["weights"])
    print("Best RRF k:", best["rrf_k"])

    print_results(best["metrics"])

    best_predictions = reciprocal_rank_fusion(
        model_predictions,
        best["weights"],
        rrf_k=best["rrf_k"],
        top_k=200
    )

    save_rankings(
        "val_best_fused_candidates.json",
        val_ids,
        best_predictions
    )

    elapsed = time.time() - start_time

    output = {
        "standalone_models": {
            "word_tfidf": word_results,
            "char_tfidf": char_results,
            "fine_tuned_bert": neural_results
        },
        "candidate_union_coverage": coverage,
        "candidate_k": CANDIDATE_K,
        "experiments": ranked_results,
        "best_configuration": best,
        "total_runtime_seconds": elapsed
    }

    output_path = (
        EXPERIMENT_DIR / "neural_fusion_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print(f"\nTotal runtime: {elapsed:.2f}s")
    print("Results saved:", output_path)

    print("\nNeural fusion experiments completed!")
