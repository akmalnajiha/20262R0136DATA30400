
import json
import time
import gc
import re
from collections import Counter

import numpy as np

from sklearn.feature_extraction.text import CountVectorizer
from tqdm import tqdm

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

from evaluate import evaluate_retrieval, print_results


# ==============================
# Tokenization
# ==============================

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


# ==============================
# Sparse BM25 retriever
# ==============================

class BM25Retriever:

    def __init__(self, k1=1.5, b=0.75):

        self.k1 = k1
        self.b = b

        self.vectorizer = CountVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False,
            dtype=np.float32
        )

        self.item_ids = None
        self.bm25_matrix = None

    def fit(self, item_ids, documents):

        self.item_ids = np.asarray(item_ids)

        print("Building document-term matrix...")

        matrix = self.vectorizer.fit_transform(
            documents
        ).tocsr()

        n_docs = matrix.shape[0]

        # Document lengths
        doc_lengths = np.asarray(
            matrix.sum(axis=1)
        ).ravel()

        avg_length = doc_lengths.mean()

        # Document frequency
        df = np.bincount(
            matrix.indices,
            minlength=matrix.shape[1]
        )

        # Positive BM25 IDF
        idf = np.log1p(
            (n_docs - df + 0.5) /
            (df + 0.5)
        )

        normalization = self.k1 * (
            1 - self.b +
            self.b * doc_lengths / avg_length
        )

        row_ids = np.repeat(
            np.arange(n_docs),
            np.diff(matrix.indptr)
        )

        tf = matrix.data

        matrix.data = (
            idf[matrix.indices]
            * tf
            * (self.k1 + 1)
            / (tf + normalization[row_ids])
        ).astype(np.float32)

        self.bm25_matrix = matrix

        print("BM25 matrix shape:", matrix.shape)
        print("Vocabulary size:", matrix.shape[1])
        print("Average document length:", avg_length)

    def retrieve(
        self,
        query_texts,
        top_k=100,
        batch_size=64
    ):

        predictions = []

        product_transpose = self.bm25_matrix.T

        for start in tqdm(
            range(0, len(query_texts), batch_size),
            desc="BM25 retrieval"
        ):

            batch = query_texts[
                start:start + batch_size
            ]

            query_matrix = self.vectorizer.transform(
                batch
            )

            # Reduce excessive influence of
            # repeatedly mentioned query words
            query_matrix.data = np.log1p(
                query_matrix.data
            )

            scores = (
                query_matrix @ product_transpose
            ).toarray()

            for row in scores:

                indices = np.argpartition(
                    -row,
                    top_k - 1
                )[:top_k]

                indices = indices[
                    np.argsort(-row[indices])
                ]

                predictions.append(
                    self.item_ids[indices].tolist()
                )

        return predictions


# ==============================
# Experimental configurations
# ==============================

BM25_CONFIGS = [
    {
        "name": "A_bm25_standard",
        "k1": 1.5,
        "b": 0.75,
        "weighted": False
    },
    {
        "name": "B_bm25_weighted",
        "k1": 1.5,
        "b": 0.75,
        "weighted": True
    },
    {
        "name": "C_bm25_low_normalization",
        "k1": 1.5,
        "b": 0.25,
        "weighted": True
    },
    {
        "name": "D_bm25_high_saturation",
        "k1": 0.8,
        "b": 0.75,
        "weighted": True
    },
    {
        "name": "E_bm25_low_saturation",
        "k1": 2.0,
        "b": 0.75,
        "weighted": True
    }
]


# ==============================
# Validation experiments
# ==============================

if __name__ == "__main__":

    set_seed()

    print("===== BM25 EXPERIMENTS =====")

    catalog, train, test = load_datasets()

    train_set, val_set = create_validation_split(train)

    val_ids, val_texts = prepare_queries(val_set)

    ground_truth = [
        q["item_id"] for q in val_set
    ]

    best_weights = CONFIGURATIONS[
        "E_title_dominant"
    ]

    all_results = []

    for config in BM25_CONFIGS:

        start_time = time.time()

        print("\n" + "=" * 60)
        print("Experiment:", config["name"])
        print("Configuration:", config)
        print("=" * 60)

        if config["weighted"]:

            item_ids, documents = (
                prepare_weighted_catalog(
                    catalog,
                    best_weights
                )
            )

        else:

            item_ids, documents = prepare_catalog(
                catalog
            )

        model = BM25Retriever(
            k1=config["k1"],
            b=config["b"]
        )

        model.fit(item_ids, documents)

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

        print(f"Runtime: {elapsed:.2f}s")

        experiment = {
            **config,
            "weights": (
                best_weights
                if config["weighted"]
                else None
            ),
            "query_tf": "log1p",
            "metrics": results,
            "runtime_seconds": elapsed
        }

        all_results.append(experiment)

        output_path = (
            EXPERIMENT_DIR /
            "bm25_results.json"
        )

        with open(
            output_path, "w", encoding="utf-8"
        ) as f:

            json.dump(all_results, f, indent=4)

        del model
        del documents
        del predictions

        gc.collect()

    # Final ranking
    ranked_results = sorted(
        all_results,
        key=lambda x: x["metrics"]["Recall@10"],
        reverse=True
    )

    print("\n===== FINAL EXPERIMENT RANKING =====")

    print("Word TF-IDF baseline: 0.3905")
    print("Weighted Word TF-IDF: 0.4380")
    print("Best Character TF-IDF: 0.4160")

    for result in ranked_results:

        print(
            f"{result['name']:30s} | "
            f"R@10: {result['metrics']['Recall@10']:.4f} | "
            f"R@100: {result['metrics']['Recall@100']:.4f} | "
            f"Runtime: {result['runtime_seconds']:.2f}s"
        )

    best = ranked_results[0]

    print("\nBest BM25 configuration:", best["name"])
    print("Best BM25 Recall@10:",
          best["metrics"]["Recall@10"])

    print("\nAll BM25 experiments completed!")
