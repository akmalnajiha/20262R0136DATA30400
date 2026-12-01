
import os
import json
import time
import gc

import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

from config import (
    set_seed,
    EXPERIMENT_DIR,
    CHECKPOINT_DIR
)

from preprocess import (
    load_datasets,
    clean_text,
    prepare_catalog,
    prepare_queries
)

from split_data import create_validation_split

from evaluate import (
    evaluate_retrieval,
    print_results
)


# ==============================
# Configuration
# ==============================

MODEL_NAME = "google-bert/bert-base-uncased"

MAX_LENGTH = 512
ENCODE_BATCH_SIZE = 32
RETRIEVAL_BATCH_SIZE = 128
CANDIDATE_K = 200

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

CACHE_DIR = CHECKPOINT_DIR / "bert_baseline"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ==============================
# BERT dense encoder
# ==============================

class BertDenseRetriever:

    def __init__(self):

        print("Loading pretrained BERT...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            local_files_only=True
        )

        self.model = AutoModel.from_pretrained(
            MODEL_NAME,
            use_safetensors=True,
            local_files_only=True
        )

        self.model = self.model.to(DEVICE)
        self.model.eval()

        print("Device:", DEVICE)

    @torch.inference_mode()
    def encode(
        self,
        texts,
        batch_size=ENCODE_BATCH_SIZE,
        max_length=MAX_LENGTH,
        description="Encoding"
    ):

        all_embeddings = []

        for start in tqdm(
            range(0, len(texts), batch_size),
            desc=description
        ):

            batch = texts[start:start + batch_size]

            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            ).to(DEVICE)

            with torch.autocast(
                device_type=DEVICE,
                dtype=torch.float16,
                enabled=(DEVICE == "cuda")
            ):

                outputs = self.model(**inputs)

            # Attention-mask-aware mean pooling
            hidden = outputs.last_hidden_state.float()

            mask = inputs["attention_mask"]
            mask = mask.unsqueeze(-1).float()

            pooled = (
                (hidden * mask).sum(dim=1)
                / mask.sum(dim=1).clamp(min=1e-9)
            )

            # Normalize for cosine similarity
            pooled = F.normalize(
                pooled,
                p=2,
                dim=1
            )

            all_embeddings.append(
                pooled.cpu()
            )

        return torch.cat(
            all_embeddings,
            dim=0
        )

    def encode_individual_reviews(self, dataset):

        review_texts = []

        for query in dataset:

            for review in query["reviews"]:

                review_texts.append(
                    clean_text(review.get("text", ""))
                )

        embeddings = self.encode(
            review_texts,
            description="Encoding individual reviews"
        )

        embeddings = embeddings.reshape(
            len(dataset),
            5,
            -1
        )

        # Average normalized review embeddings
        embeddings = embeddings.mean(dim=1)

        return F.normalize(
            embeddings,
            p=2,
            dim=1
        )

    @torch.inference_mode()
    def retrieve(
        self,
        item_ids,
        product_embeddings,
        query_embeddings,
        top_k=CANDIDATE_K
    ):

        item_ids = np.asarray(item_ids)

        product_embeddings = (
            product_embeddings.to(DEVICE)
        )

        predictions = []

        for start in tqdm(
            range(
                0,
                len(query_embeddings),
                RETRIEVAL_BATCH_SIZE
            ),
            desc="Dense retrieval"
        ):

            batch = query_embeddings[
                start:start + RETRIEVAL_BATCH_SIZE
            ].to(DEVICE)

            scores = (
                batch @ product_embeddings.T
            )

            indices = torch.topk(
                scores,
                k=top_k,
                dim=1
            ).indices.cpu().numpy()

            predictions.extend(
                item_ids[indices].tolist()
            )

        return predictions


# ==============================
# Embedding cache
# ==============================

def load_or_encode(path, encode_function):

    if path.exists():

        print("Loading cached embeddings:", path.name)

        return torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

    embeddings = encode_function()

    torch.save(embeddings, path)

    print("Embeddings saved:", path)

    return embeddings


# ==============================
# Main validation experiment
# ==============================

if __name__ == "__main__":

    set_seed()

    total_start = time.time()

    print("===== PRETRAINED BERT DENSE RETRIEVAL =====")

    print("Device:", DEVICE)

    if DEVICE != "cuda":
        raise RuntimeError(
            "GPU not available. Run this script on AWS."
        )

    catalog, train, test = load_datasets()

    train_set, val_set = (
        create_validation_split(train)
    )

    item_ids, product_docs = prepare_catalog(catalog)

    val_ids, val_texts = prepare_queries(val_set)

    ground_truth = [
        q["item_id"] for q in val_set
    ]

    model = BertDenseRetriever()

    # ==============================
    # Product embeddings: full metadata
    # ==============================

    print("\n===== FULL PRODUCT EMBEDDINGS =====")

    product_full = load_or_encode(
        CACHE_DIR / "products_full.pt",
        lambda: model.encode(
            product_docs,
            description="Encoding full product metadata"
        )
    )

    print("Product embedding shape:",
          product_full.shape)

    # ==============================
    # Query embeddings: combined reviews
    # ==============================

    print("\n===== COMBINED REVIEW EMBEDDINGS =====")

    query_combined = load_or_encode(
        CACHE_DIR / "queries_combined_seed42.pt",
        lambda: model.encode(
            val_texts,
            description="Encoding combined reviews"
        )
    )

    # ==============================
    # Query embeddings: individual reviews
    # ==============================

    print("\n===== INDIVIDUAL REVIEW EMBEDDINGS =====")

    query_individual = load_or_encode(
        CACHE_DIR / "queries_individual_seed42.pt",
        lambda: model.encode_individual_reviews(
            val_set
        )
    )

    all_results = []

    # ==============================
    # Experiments A and B
    # ==============================

    configurations = [
        (
            "A_full_combined",
            query_combined
        ),
        (
            "B_full_individual",
            query_individual
        )
    ]

    for name, query_embeddings in configurations:

        print("\n===== EXPERIMENT:", name, "=====")

        start = time.time()

        predictions = model.retrieve(
            item_ids,
            product_full,
            query_embeddings
        )

        results = evaluate_retrieval(
            predictions,
            ground_truth,
            ks=(1, 5, 10, 20, 50, 100, 200)
        )

        print_results(results)

        all_results.append({
            "name": name,
            "metrics": results,
            "retrieval_runtime_seconds":
                time.time() - start
        })

        del predictions

        torch.cuda.empty_cache()

    del product_full
    gc.collect()

    # ==============================
    # Product embeddings: title and store
    # ==============================

    print("\n===== TITLE AND STORE EMBEDDINGS =====")

    short_documents = [
        " ".join([
            clean_text(p.get("title", "")),
            clean_text(p.get("store", ""))
        ]).strip()
        for p in catalog
    ]

    product_short = load_or_encode(
        CACHE_DIR / "products_title_store.pt",
        lambda: model.encode(
            short_documents,
            description="Encoding title and store"
        )
    )

    # ==============================
    # Experiment C
    # ==============================

    print("\n===== EXPERIMENT: C_short_individual =====")

    start = time.time()

    predictions = model.retrieve(
        item_ids,
        product_short,
        query_individual
    )

    results = evaluate_retrieval(
        predictions,
        ground_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    print_results(results)

    all_results.append({
        "name": "C_short_individual",
        "metrics": results,
        "retrieval_runtime_seconds":
            time.time() - start
    })

    # ==============================
    # Final ranking
    # ==============================

    ranked_results = sorted(
        all_results,
        key=lambda x: x["metrics"]["Recall@10"],
        reverse=True
    )

    print("\n===== FINAL EXPERIMENT RANKING =====")

    print("Hybrid lexical retrieval: 0.4600")

    for result in ranked_results:

        metrics = result["metrics"]

        print(
            f"{result['name']:25s} | "
            f"R@10: {metrics['Recall@10']:.4f} | "
            f"R@100: {metrics['Recall@100']:.4f} | "
            f"R@200: {metrics['Recall@200']:.4f}"
        )

    best = ranked_results[0]

    print("\nBest configuration:", best["name"])

    print_results(best["metrics"])

    elapsed = time.time() - total_start

    print(f"\nTotal runtime: {elapsed:.2f}s")

    output = {
        "model": MODEL_NAME,
        "fine_tuned": False,
        "pooling": "mean",
        "max_length": MAX_LENGTH,
        "encode_batch_size": ENCODE_BATCH_SIZE,
        "candidate_k": CANDIDATE_K,
        "experiments": ranked_results,
        "best_configuration": best,
        "total_runtime_seconds": elapsed
    }

    output_path = (
        EXPERIMENT_DIR /
        "dense_retrieval_results.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(output, f, indent=4)

    print("\nResults saved:", output_path)

    print("\nAll dense retrieval experiments completed!")

