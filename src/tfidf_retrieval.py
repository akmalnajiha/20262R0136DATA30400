
import json
import time
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

from config import (
    set_seed,
    EXPERIMENT_DIR,
    BATCH_SIZE
)

from preprocess import (
    load_datasets,
    prepare_catalog,
    prepare_queries
)

from split_data import create_validation_split

from evaluate import (
    evaluate_retrieval,
    print_results
)


# ==============================
# Word TF-IDF retrieval model
# ==============================

class WordTFIDFRetriever:

    def __init__(self):

        self.vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=200000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32
        )

        self.item_ids = None
        self.product_matrix = None

    def fit(self, item_ids, product_documents):

        self.item_ids = np.asarray(item_ids)

        print("\nFitting TF-IDF vectorizer...")

        self.product_matrix = (
            self.vectorizer.fit_transform(
                product_documents
            )
        )

        print("Product matrix shape:",
              self.product_matrix.shape)

        print("Vocabulary size:",
              len(self.vectorizer.vocabulary_))

        print("Nonzero elements:",
              self.product_matrix.nnz)

    def retrieve(
        self,
        query_texts,
        top_k=100,
        batch_size=BATCH_SIZE
    ):

        all_predictions = []

        product_transpose = self.product_matrix.T

        for start in tqdm(
            range(0, len(query_texts), batch_size),
            desc="Retrieving products"
        ):

            batch = query_texts[
                start:start + batch_size
            ]

            query_matrix = (
                self.vectorizer.transform(batch)
            )

            # Cosine similarity between queries
            # and all catalog products
            scores = (
                query_matrix @ product_transpose
            ).toarray()

            for row in scores:

                # Select top K candidate products
                top_indices = np.argpartition(
                    -row,
                    top_k - 1
                )[:top_k]

                # Sort candidates by similarity
                top_indices = top_indices[
                    np.argsort(-row[top_indices])
                ]

                predicted_ids = (
                    self.item_ids[top_indices].tolist()
                )

                all_predictions.append(predicted_ids)

        return all_predictions


# ==============================
# Validation experiment
# ==============================

if __name__ == "__main__":

    set_seed()

    start_time = time.time()

    print("===== WORD TF-IDF BASELINE =====")

    print("\nLoading datasets...")

    catalog, train, test = load_datasets()

    train_set, val_set = (
        create_validation_split(train)
    )

    print("Catalog products:", len(catalog))
    print("Training queries:", len(train_set))
    print("Validation queries:", len(val_set))

    print("\nPreparing product documents...")

    item_ids, product_docs = prepare_catalog(catalog)

    print("Preparing validation queries...")

    val_query_ids, val_texts = (
        prepare_queries(val_set)
    )

    ground_truth = [
        query["item_id"]
        for query in val_set
    ]

    # Initialize and fit model
    model = WordTFIDFRetriever()

    model.fit(
        item_ids,
        product_docs
    )

    # Retrieve top 100 candidates
    predictions = model.retrieve(
        val_texts,
        top_k=100
    )

    # Evaluate performance
    results = evaluate_retrieval(
        predictions,
        ground_truth
    )

    print_results(results)

    elapsed = time.time() - start_time

    print(f"\nTotal runtime: {elapsed:.2f} seconds")

    # Save aggregate experiment results
    experiment = {
        "model": "word_tfidf",
        "ngram_range": [1, 2],
        "min_df": 2,
        "max_df": 0.95,
        "max_features": 200000,
        "sublinear_tf": True,
        "validation_queries": len(val_set),
        "metrics": results,
        "runtime_seconds": elapsed
    }

    output_path = (
        EXPERIMENT_DIR / "word_tfidf_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(experiment, f, indent=4)

    print("\nResults saved to:", output_path)

    print("\nWord TF-IDF experiment completed!")
