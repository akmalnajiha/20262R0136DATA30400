
import json
import time
import gc

from config import set_seed, EXPERIMENT_DIR

from preprocess import (
    load_datasets,
    clean_text,
    prepare_queries
)

from split_data import create_validation_split

from tfidf_retrieval import WordTFIDFRetriever

from evaluate import evaluate_retrieval, print_results


# ==============================
# Experimental configurations
# ==============================

CONFIGURATIONS = {
    "A_mild_weighting": {
        "title": 3,
        "store": 2,
        "features": 1,
        "description": 1
    },

    "B_strong_title": {
        "title": 5,
        "store": 2,
        "features": 1,
        "description": 1
    },

    "C_title_features": {
        "title": 5,
        "store": 2,
        "features": 2,
        "description": 1
    },

    "D_no_description": {
        "title": 5,
        "store": 2,
        "features": 2,
        "description": 0
    },

    "E_title_dominant": {
        "title": 10,
        "store": 3,
        "features": 1,
        "description": 1
    }
}


# ==============================
# Weighted product documents
# ==============================

def prepare_weighted_catalog(catalog, weights):

    item_ids = []
    documents = []

    for product in catalog:

        fields = []

        for field, weight in weights.items():

            text = clean_text(
                product.get(field, "")
            )

            if text and weight > 0:
                fields.extend([text] * weight)

        item_ids.append(product["item_id"])
        documents.append(" ".join(fields))

    return item_ids, documents


# ==============================
# Run experiments
# ==============================

if __name__ == "__main__":

    set_seed()

    print("===== WEIGHTED TF-IDF EXPERIMENTS =====")

    catalog, train, test = load_datasets()

    train_set, val_set = create_validation_split(train)

    val_ids, val_texts = prepare_queries(val_set)

    ground_truth = [
        query["item_id"]
        for query in val_set
    ]

    all_results = []

    for name, weights in CONFIGURATIONS.items():

        start_time = time.time()

        print("\n" + "=" * 60)
        print("Experiment:", name)
        print("Weights:", weights)
        print("=" * 60)

        item_ids, product_docs = (
            prepare_weighted_catalog(
                catalog,
                weights
            )
        )

        model = WordTFIDFRetriever()

        model.fit(
            item_ids,
            product_docs
        )

        predictions = model.retrieve(
            val_texts,
            top_k=100
        )

        results = evaluate_retrieval(
            predictions,
            ground_truth
        )

        print_results(results)

        elapsed = time.time() - start_time

        print(f"Runtime: {elapsed:.2f} seconds")

        experiment = {
            "name": name,
            "weights": weights,
            "metrics": results,
            "runtime_seconds": elapsed
        }

        all_results.append(experiment)

        # Save progress after every experiment
        output_path = (
            EXPERIMENT_DIR /
            "weighted_tfidf_results.json"
        )

        with open(
            output_path, "w", encoding="utf-8"
        ) as f:
            json.dump(all_results, f, indent=4)

        # Release memory before next experiment
        del model
        del product_docs
        del predictions

        gc.collect()

    # ==============================
    # Final ranking
    # ==============================

    ranked_results = sorted(
        all_results,
        key=lambda x: x["metrics"]["Recall@10"],
        reverse=True
    )

    baseline = 0.3905

    print("\n===== FINAL EXPERIMENT RANKING =====")
    print(f"{'Baseline':25s} | R@10: {baseline:.4f}")

    for result in ranked_results:

        score = result["metrics"]["Recall@10"]
        recall100 = result["metrics"]["Recall@100"]
        improvement = score - baseline

        print(
            f"{result['name']:25s} | "
            f"R@10: {score:.4f} | "
            f"R@100: {recall100:.4f} | "
            f"Change: {improvement:+.4f}"
        )

    best = ranked_results[0]

    print("\nBest weighted configuration:",
          best["name"])

    print("Best weights:", best["weights"])

    print("Best weighted Recall@10:",
          best["metrics"]["Recall@10"])

    print("\nAll experiments completed!")
