
import json
import time
import gc
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

from config import set_seed, EXPERIMENT_DIR

from preprocess import (
    load_datasets,
    prepare_catalog,
    prepare_queries
)

from weighted_tfidf import (
    prepare_weighted_catalog,
    CONFIGURATIONS
)

from split_data import create_validation_split

from tfidf_retrieval import WordTFIDFRetriever

from evaluate import evaluate_retrieval, print_results


# ==============================
# Character TF-IDF model
# ==============================

class CharTFIDFRetriever(WordTFIDFRetriever):

    def __init__(
        self,
        ngram_range=(3, 5),
        max_features=200000
    ):

        super().__init__()

        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            min_df=3,
            max_df=0.95,
            max_features=max_features,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32
        )


# ==============================
# Experiment configurations
# ==============================

CHAR_CONFIGS = [
    {
        "name": "char_3_5_unweighted",
        "ngram_range": (3, 5),
        "weighted": False
    },
    {
        "name": "char_3_5_weighted",
        "ngram_range": (3, 5),
        "weighted": True
    },
    {
        "name": "char_2_4_weighted",
        "ngram_range": (2, 4),
        "weighted": True
    }
]


# ==============================
# Validation experiments
# ==============================

if __name__ == "__main__":

    set_seed()

    print("===== CHARACTER TF-IDF EXPERIMENTS =====")

    catalog, train, test = load_datasets()

    train_set, val_set = create_validation_split(train)

    val_ids, val_texts = prepare_queries(val_set)

    ground_truth = [
        query["item_id"]
        for query in val_set
    ]

    best_weights = CONFIGURATIONS[
        "E_title_dominant"
    ]

    all_results = []

    for config in CHAR_CONFIGS:

        start_time = time.time()

        print("\n" + "=" * 60)
        print("Experiment:", config["name"])
        print("N-gram range:", config["ngram_range"])
        print("Weighted metadata:", config["weighted"])
        print("=" * 60)

        if config["weighted"]:

            item_ids, product_docs = (
                prepare_weighted_catalog(
                    catalog,
                    best_weights
                )
            )

        else:

            item_ids, product_docs = (
                prepare_catalog(catalog)
            )

        model = CharTFIDFRetriever(
            ngram_range=config["ngram_range"]
        )

        model.fit(
            item_ids,
            product_docs
        )

        predictions = model.retrieve(
            val_texts,
            top_k=100,
            batch_size=32
        )

        results = evaluate_retrieval(
            predictions,
            ground_truth
        )

        print_results(results)

        elapsed = time.time() - start_time

        print(f"Runtime: {elapsed:.2f} seconds")

        experiment = {
            "name": config["name"],
            "ngram_range": config["ngram_range"],
            "weighted": config["weighted"],
            "weights": (
                best_weights
                if config["weighted"]
                else None
            ),
            "metrics": results,
            "runtime_seconds": elapsed
        }

        all_results.append(experiment)

        output_path = (
            EXPERIMENT_DIR /
            "char_tfidf_results.json"
        )

        with open(
            output_path, "w", encoding="utf-8"
        ) as f:

            json.dump(all_results, f, indent=4)

        del model
        del product_docs
        del predictions

        gc.collect()

    # ==============================
    # Final comparison
    # ==============================

    ranked_results = sorted(
        all_results,
        key=lambda x: x["metrics"]["Recall@10"],
        reverse=True
    )

    print("\n===== FINAL EXPERIMENT RANKING =====")

    print("Word TF-IDF baseline: 0.3905")
    print("Weighted Word TF-IDF: 0.4380")

    for result in ranked_results:

        print(
            f"{result['name']:25s} | "
            f"R@10: {result['metrics']['Recall@10']:.4f} | "
            f"R@100: {result['metrics']['Recall@100']:.4f} | "
            f"Runtime: {result['runtime_seconds']:.2f}s"
        )

    best = ranked_results[0]

    print("\nBest character configuration:",
          best["name"])

    print("Best character Recall@10:",
          best["metrics"]["Recall@10"])

    print("\nAll character TF-IDF experiments completed!")
