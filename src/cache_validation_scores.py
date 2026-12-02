
import argparse
import hashlib
import signal
import time

import numpy as np
import torch

from config import SEED, set_seed, CHECKPOINT_DIR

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

from evaluate import evaluate_retrieval

from rerank_test import (
    load_cross_encoder,
    score_cross_encoder,
    blend_cross_encoder,
    validate_predictions,
    MAX_LENGTH,
    EVAL_BATCH_SIZE,
    RRF_K
)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    set_seed(SEED)

    # Restore normal interruption behavior.
    signal.signal(
        signal.SIGINT,
        signal.default_int_handler
    )

    signal.signal(
        signal.SIGTERM,
        signal.SIG_DFL
    )

    start_time = time.time()

    print("===== VALIDATION SCORE CACHING =====")

    if args.smoke_test:

        output_dir = (
            CHECKPOINT_DIR
            / "improvement_experiments"
            / "validation_cache_smoke"
        )

        print("SMOKE TEST MODE")

    else:

        output_dir = (
            CHECKPOINT_DIR
            / "improvement_experiments"
            / "validation_cache"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if (output_dir / "metadata.json").exists():

        raise RuntimeError(
            "A completed validation cache "
            "already exists. Preserve it."
        )

    # ==============================
    # Recreate original split
    # ==============================

    catalog, train, test = load_datasets()

    train_set, val_set = (
        create_validation_split(train)
    )

    assert len(train_set) == 18000
    assert len(val_set) == 2000

    original_val_ids = [
        q["query_id"]
        for q in val_set
    ]

    train_ids = {
        q["query_id"]
        for q in train_set
    }

    assert train_ids.isdisjoint(
        original_val_ids
    )

    # ==============================
    # Load original rankings
    # ==============================

    baseline_path = (
        CHECKPOINT_DIR
        / "lightgbm_reranker"
        / "best_val_predictions.json"
    )

    candidate_path = (
        CHECKPOINT_DIR
        / "cross_encoder_data"
        / "validation_candidates.json"
    )

    reference_path = (
        CHECKPOINT_DIR
        / "cross_encoder"
        / "best_val_predictions.json"
    )

    model_path = (
        CHECKPOINT_DIR
        / "cross_encoder"
        / "best_model.pt"
    )

    baseline_rankings = align_predictions(
        load_json(baseline_path),
        original_val_ids
    )

    reference_rankings = align_predictions(
        load_json(reference_path),
        original_val_ids
    )

    saved_candidates = load_json(
        candidate_path
    )

    candidate_lookup = {
        q["query_id"]: q["candidates"]
        for q in saved_candidates
    }

    assert len(saved_candidates) == 2000
    assert len(candidate_lookup) == 2000

    assert set(candidate_lookup) == set(
        original_val_ids
    )

    for qid, ranking in zip(
        original_val_ids,
        baseline_rankings
    ):

        assert len(ranking) == 200

        assert (
            candidate_lookup[qid]
            == ranking[:100]
        )

    print(
        "Original validation candidates: MATCH"
    )

    # ==============================
    # Smoke test subset
    # ==============================

    if args.smoke_test:

        val_set = val_set[:20]

        baseline_rankings = (
            baseline_rankings[:20]
        )

        reference_rankings = (
            reference_rankings[:20]
        )

    val_ids = [
        q["query_id"]
        for q in val_set
    ]

    val_truth = [
        q["item_id"]
        for q in val_set
    ]

    query_lookup = {
        q["query_id"]: build_query_text(q)
        for q in val_set
    }

    catalog_ids, product_docs = (
        prepare_catalog(catalog)
    )

    product_lookup = dict(
        zip(catalog_ids, product_docs)
    )

    validate_predictions(
        baseline_rankings,
        val_ids,
        catalog_ids
    )

    print("Validation queries:", len(val_ids))

    print(
        "Scoring pairs:",
        len(val_ids) * 100
    )

    # ==============================
    # Load existing model
    # ==============================

    model, tokenizer, best_config = (
        load_cross_encoder()
    )

    assert best_config["epoch"] == 2

    expected_recall = float(
        best_config["metrics"]["Recall@10"]
    )

    weight = float(
        best_config["cross_encoder_weight"]
    )

    assert np.isclose(
        expected_recall,
        0.6725
    )

    assert np.isclose(weight, 0.4)

    # ==============================
    # Score validation pairs
    # ==============================

    scores = score_cross_encoder(
        model=model,
        tokenizer=tokenizer,
        query_ids=val_ids,
        rankings=baseline_rankings,
        query_lookup=query_lookup,
        product_lookup=product_lookup,
        output_dir=output_dir
    )

    assert scores.shape == (
        len(val_ids),
        100
    )

    assert np.isfinite(scores).all()

    # ==============================
    # Reproduce original E00 ranking
    # ==============================

    predictions = blend_cross_encoder(
        scores,
        baseline_rankings,
        weight
    )

    validate_predictions(
        predictions,
        val_ids,
        catalog_ids
    )

    metrics = evaluate_retrieval(
        predictions,
        val_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    baseline_metrics = evaluate_retrieval(
        baseline_rankings,
        val_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    exact_matches = sum(
        current == reference
        for current, reference in zip(
            predictions,
            reference_rankings
        )
    )

    top10_matches = sum(
        current[:10] == reference[:10]
        for current, reference in zip(
            predictions,
            reference_rankings
        )
    )

    print("\n===== REPRODUCIBILITY CHECK =====")

    print(
        "Exact ranking matches:",
        f"{exact_matches}/{len(val_ids)}"
    )

    print(
        "Top-10 ranking matches:",
        f"{top10_matches}/{len(val_ids)}"
    )

    print(
        "LightGBM Recall@10:",
        baseline_metrics["Recall@10"]
    )

    print(
        "Cross-encoder Recall@10:",
        metrics["Recall@10"]
    )

    if not args.smoke_test:

        assert np.isclose(
            baseline_metrics["Recall@10"],
            0.6215
        ), "LightGBM baseline mismatch"

        assert np.isclose(
            metrics["Recall@10"],
            expected_recall
        ), "E00 Recall@10 mismatch"

    if exact_matches != len(val_ids):

        print(
            "WARNING: Some rankings differ "
            "from the saved E00 predictions."
        )

    else:

        print(
            "Original E00 rankings: EXACT MATCH"
        )

    # ==============================
    # Save reusable validation data
    # ==============================

    save_json(
        output_dir / "baseline_rankings.json",
        {
            "query_ids": val_ids,
            "predictions": baseline_rankings
        }
    )

    save_json(
        output_dir / "validation_ground_truth.json",
        {
            "query_ids": val_ids,
            "item_ids": val_truth
        }
    )

    save_json(
        output_dir / "reproduced_predictions.json",
        {
            "query_ids": val_ids,
            "predictions": predictions
        }
    )

    elapsed = time.time() - start_time

    metadata = {
        "complete": True,
        "experiment": "E00_validation_cache",
        "seed": SEED,
        "smoke_test": args.smoke_test,
        "query_count": len(val_ids),
        "candidate_count": 100,
        "score_shape": list(scores.shape),
        "score_type": "positive_class_log_odds",
        "model_epoch": best_config["epoch"],
        "max_length": MAX_LENGTH,
        "batch_size": EVAL_BATCH_SIZE,
        "bf16": torch.cuda.is_bf16_supported(),
        "rrf_k": RRF_K,
        "cross_encoder_weight": weight,
        "baseline_weight": 1.0 - weight,
        "baseline_metrics": baseline_metrics,
        "reproduced_metrics": metrics,
        "exact_ranking_matches": exact_matches,
        "top10_ranking_matches": top10_matches,
        "model_sha256": sha256_file(model_path),
        "baseline_sha256": sha256_file(
            baseline_path
        ),
        "candidate_sha256": sha256_file(
            candidate_path
        ),
        "score_sha256": sha256_file(
            output_dir / "cross_encoder_scores.npy"
        ),
        "runtime_seconds": elapsed
    }

    save_json(
        output_dir / "metadata.json",
        metadata
    )

    print("\n===== FINAL CACHE SUMMARY =====")

    print("Queries:", len(val_ids))
    print("Score matrix:", scores.shape)
    print("Model epoch:", best_config["epoch"])
    print("RRF k:", RRF_K)
    print("Cross-encoder weight:", weight)

    print(
        "Recall@10:",
        metrics["Recall@10"]
    )

    print(
        "Runtime:",
        round(elapsed, 2),
        "seconds"
    )

    print("Output directory:", output_dir)

    print(
        "\nVALIDATION SCORE CACHING COMPLETED!"
    )


if __name__ == "__main__":
    main()
