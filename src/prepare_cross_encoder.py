
import json
import time
import argparse
import random

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from config import (
    set_seed,
    CHECKPOINT_DIR,
    EXPERIMENT_DIR
)

from preprocess import (
    load_datasets,
    prepare_catalog,
    build_query_text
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

SEED = 42

NEGATIVES_PER_QUERY = 7

VALIDATION_TOP_K = 100

MAX_LENGTH = 384

MODEL_PATH = (
    CHECKPOINT_DIR / "dual_encoder_v1"
)

OUTPUT_DIR = (
    CHECKPOINT_DIR / "cross_encoder_data"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==============================
# Negative sampling
# ==============================

def sample_negatives(
    ranking,
    positive_id,
    rng
):

    candidates = list(
        dict.fromkeys(ranking)
    )

    candidates = [
        item_id
        for item_id in candidates
        if item_id != positive_id
    ]

    selected = []

    # Sample from different difficulty levels.
    # These ranges refer to the ranking
    # after removing the positive product.

    buckets = [
        (candidates[:10], 3),
        (candidates[10:50], 2),
        (candidates[50:100], 1),
        (candidates[100:200], 1)
    ]

    for bucket, count in buckets:

        selected.extend(
            rng.sample(
                bucket,
                min(count, len(bucket))
            )
        )

    # Fill missing slots if necessary.

    remaining = [
        item_id
        for item_id in candidates
        if item_id not in selected
    ]

    needed = (
        NEGATIVES_PER_QUERY
        - len(selected)
    )

    if needed > 0:

        selected.extend(
            rng.sample(
                remaining,
                needed
            )
        )

    assert len(selected) == (
        NEGATIVES_PER_QUERY
    )

    assert len(set(selected)) == len(
        selected
    )

    assert positive_id not in selected

    return selected


# ==============================
# GPU smoke test
# ==============================

def run_smoke_test(
    training_pairs,
    query_lookup,
    product_lookup
):

    print("\n===== CROSS-ENCODER GPU TEST =====")

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_PATH,
            num_labels=2,
            local_files_only=True,
            use_safetensors=True
        )
        .to("cuda")
    )

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5
    )

    rng = random.Random(SEED)

    sampled_pairs = rng.sample(
        training_pairs,
        32
    )

    use_bf16 = (
        torch.cuda.is_bf16_supported()
    )

    print("GPU:", torch.cuda.get_device_name(0))

    print("BF16:", use_bf16)

    print("Maximum tokens:", MAX_LENGTH)

    torch.cuda.reset_peak_memory_stats()

    # Four small training batches

    for start in range(0, 32, 8):

        batch = sampled_pairs[
            start:start + 8
        ]

        queries = [
            query_lookup[p["query_id"]]
            for p in batch
        ]

        products = [
            product_lookup[p["item_id"]]
            for p in batch
        ]

        labels = torch.tensor(
            [p["label"] for p in batch],
            dtype=torch.long,
            device="cuda"
        )

        inputs = tokenizer(
            queries,
            products,
            padding=True,
            truncation="longest_first",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        ).to("cuda")

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16
        ):

            outputs = model(
                **inputs,
                labels=labels
            )

            loss = outputs.loss

        assert torch.isfinite(loss).item()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        print(
            f"Batch {start // 8 + 1}/4 | "
            f"Loss: {loss.item():.4f} | "
            f"Input shape: "
            f"{tuple(inputs['input_ids'].shape)}"
        )

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    print(
        "\nPeak GPU memory:",
        round(peak_memory, 2),
        "GiB"
    )

    print(
        "Cross-encoder smoke test successful!"
    )

    # Smoke test weights are deliberately
    # not saved or used in full training.


# ==============================
# Main
# ==============================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    set_seed()

    rng = random.Random(SEED)

    start_time = time.time()

    print("===== CROSS-ENCODER PREPARATION =====")

    catalog, train, test = load_datasets()

    train_set, val_set = (
        create_validation_split(train)
    )

    train_ids = [
        q["query_id"] for q in train_set
    ]

    val_ids = [
        q["query_id"] for q in val_set
    ]

    assert len(train_ids) == 18000
    assert len(val_ids) == 2000

    assert set(train_ids).isdisjoint(
        val_ids
    )

    catalog_ids, product_docs = (
        prepare_catalog(catalog)
    )

    product_lookup = dict(
        zip(catalog_ids, product_docs)
    )

    # ==============================
    # Load training OOF rankings
    # ==============================

    train_rankings = align_predictions(
        load_json(
            CHECKPOINT_DIR
            / "reranker_candidates"
            / "train_fused_candidates.json"
        ),
        train_ids
    )

    training_pairs = []

    negative_ranks = []

    positive_in_top200 = 0

    for query, ranking in zip(
        train_set,
        train_rankings
    ):

        qid = query["query_id"]

        positive_id = query["item_id"]

        assert positive_id in product_lookup

        if positive_id in ranking:

            positive_in_top200 += 1

        negatives = sample_negatives(
            ranking,
            positive_id,
            rng
        )

        # Include the true training positive
        # even when retrieval missed it.

        training_pairs.append({
            "query_id": qid,
            "item_id": positive_id,
            "label": 1
        })

        rank_lookup = {
            item_id: rank
            for rank, item_id in enumerate(
                ranking,
                start=1
            )
        }

        for item_id in negatives:

            assert item_id in product_lookup

            training_pairs.append({
                "query_id": qid,
                "item_id": item_id,
                "label": 0
            })

            negative_ranks.append(
                rank_lookup[item_id]
            )

    assert len(training_pairs) == (
        len(train_set) * 8
    )

    # Shuffle individual training pairs

    rng.shuffle(training_pairs)

    positive_count = sum(
        p["label"] for p in training_pairs
    )

    negative_count = (
        len(training_pairs)
        - positive_count
    )

    assert positive_count == 18000
    assert negative_count == 126000

    # ==============================
    # Validation candidate preparation
    # ==============================

    val_rankings = align_predictions(
        load_json(
            CHECKPOINT_DIR
            / "lightgbm_reranker"
            / "best_val_predictions.json"
        ),
        val_ids
    )

    validation_candidates = []

    validation_hits = 0

    for query, ranking in zip(
        val_set,
        val_rankings
    ):

        candidates = ranking[
            :VALIDATION_TOP_K
        ]

        assert len(candidates) == (
            VALIDATION_TOP_K
        )

        assert len(set(candidates)) == (
            VALIDATION_TOP_K
        )

        assert all(
            item_id in product_lookup
            for item_id in candidates
        )

        # Never insert missing validation
        # positives into the candidate list.

        if query["item_id"] in candidates:

            validation_hits += 1

        validation_candidates.append({
            "query_id": query["query_id"],
            "candidates": candidates
        })

    validation_coverage = (
        validation_hits / len(val_set)
    )



    assert 0.0 <= validation_coverage <= 1.0

    print(
        f"Validation candidate coverage: "
        f"{validation_coverage:.4f} "
        f"({validation_hits}/{len(val_set)})"
    )

    # ==============================
    # Save training and validation data
    # ==============================

    save_json(
        OUTPUT_DIR / "training_pairs.json",
        training_pairs
    )

    save_json(
        OUTPUT_DIR / "validation_candidates.json",
        validation_candidates
    )

    # ==============================
    # Summary
    # ==============================

    results = {
        "seed": SEED,

        "training_queries": len(train_set),

        "validation_queries": len(val_set),

        "training_pairs": len(training_pairs),

        "positive_pairs": positive_count,

        "negative_pairs": negative_count,

        "negatives_per_query":
            NEGATIVES_PER_QUERY,

        "mean_sampled_negative_rank":
            sum(negative_ranks)
            / len(negative_ranks),

        "training_positive_top200_coverage":
            positive_in_top200 / len(train_set),

        "validation_top_k":
            VALIDATION_TOP_K,

        "validation_candidate_pairs":
            sum(
                len(q["candidates"])
                for q in validation_candidates
            ),

        "validation_candidate_coverage":
            validation_coverage,

        "max_length": MAX_LENGTH,

        "runtime_seconds":
            time.time() - start_time
    }

    save_json(
        EXPERIMENT_DIR
        / "cross_encoder_preparation_results.json",
        results
    )

    print("\n===== FINAL PREPARATION SUMMARY =====")

    for key, value in results.items():

        print(f"{key}: {value}")

    # ==============================
    # Optional GPU smoke test
    # ==============================

    if args.smoke_test:

        query_lookup = {
            q["query_id"]:
                build_query_text(q)
            for q in train_set
        }

        run_smoke_test(
            training_pairs,
            query_lookup,
            product_lookup
        )

    print(
        "\nCross-encoder preparation completed!"
    )
