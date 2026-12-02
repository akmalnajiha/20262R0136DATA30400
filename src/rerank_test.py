
import argparse
import gc
import time

import numpy as np
import lightgbm as lgb
import torch

from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from config import (
    SEED,
    set_seed,
    CHECKPOINT_DIR
)

from preprocess import (
    load_datasets,
    prepare_catalog,
    build_query_text
)

from generate_training_candidates import (
    load_json,
    save_json,
    align_predictions
)

from extract_reranker_features import (
    FEATURE_NAMES,
    N_FEATURES
)

from train_reranker import (
    normalize_scores,
    scores_to_predictions,
    THREADS
)

from train_cross_encoder import (
    tokenize_pairs,
    MODEL_PATH,
    MAX_LENGTH,
    EVAL_BATCH_SIZE,
    RRF_K
)


# ==============================
# Configuration
# ==============================

LIGHTGBM_DIR = (
    CHECKPOINT_DIR / "lightgbm_reranker"
)

CROSS_ENCODER_DIR = (
    CHECKPOINT_DIR / "cross_encoder"
)

TOP_K = 200

CROSS_ENCODER_TOP_K = 100

DEVICE = "cuda"


# ==============================
# Ranking validation
# ==============================

def validate_predictions(
    predictions,
    query_ids,
    catalog_ids,
    top_k=TOP_K
):

    valid_ids = set(catalog_ids)

    assert len(predictions) == len(query_ids)

    assert len(set(query_ids)) == len(query_ids)

    for ranking in predictions:

        assert len(ranking) == top_k

        assert len(set(ranking)) == top_k

        assert all(
            item_id in valid_ids
            for item_id in ranking
        )


def save_predictions(
    path,
    query_ids,
    predictions,
    catalog_ids
):

    validate_predictions(
        predictions,
        query_ids,
        catalog_ids
    )

    save_json(
        path,
        {
            "query_ids": query_ids,
            "predictions": predictions
        }
    )

    print("Saved:", path)


# ==============================
# Load test feature arrays
# ==============================

def load_test_features(feature_dir):

    metadata = load_json(
        feature_dir / "metadata.json"
    )

    assert metadata["complete"]

    assert metadata["feature_names"] == (
        FEATURE_NAMES
    )

    assert metadata["feature_count"] == (
        N_FEATURES
    )

    X = np.load(
        feature_dir / "features.npy",
        mmap_mode="r"
    )

    groups = np.load(
        feature_dir / "groups.npy"
    )

    product_indices = np.load(
        feature_dir / "product_indices.npy",
        mmap_mode="r"
    )

    catalog_ids = load_json(
        feature_dir / "catalog_ids.json"
    )

    query_ids = metadata["query_ids"]

    offsets = np.concatenate([
        np.array([0], dtype=np.int64),
        np.cumsum(groups, dtype=np.int64)
    ])

    assert X.shape[1] == N_FEATURES

    assert len(X) == len(product_indices)

    assert offsets[-1] == len(X)

    assert len(groups) == len(query_ids)

    assert np.all(groups >= TOP_K)

    assert len(catalog_ids) == 50000

    assert len(set(catalog_ids)) == 50000

    assert product_indices.min() >= 0

    assert product_indices.max() < len(
        catalog_ids
    )

    print("Test feature matrix:", X.shape)

    print("Query groups:", len(groups))

    print("Candidate pairs:", len(X))

    return {
        "X": X,
        "groups": groups,
        "offsets": offsets,
        "product_indices": product_indices,
        "metadata": metadata,
        "catalog_ids": catalog_ids
    }


# ==============================
# LightGBM inference
# ==============================

def run_lightgbm(
    feature_dir,
    output_dir
):

    start_time = time.time()

    print("\n===== LIGHTGBM TEST INFERENCE =====")

    data = load_test_features(
        feature_dir
    )

    X = data["X"]

    offsets = data["offsets"]

    catalog_ids = data["catalog_ids"]

    query_ids = data["metadata"]["query_ids"]

    best_config = load_json(
        LIGHTGBM_DIR
        / "best_configuration.json"
    )

    print("Best configuration:", best_config)

    rrf_column = FEATURE_NAMES.index(
        "rrf_score"
    )

    rrf_scores = np.asarray(
        X[:, rrf_column],
        dtype=np.float32
    )

    normalized_rrf = normalize_scores(
        rrf_scores,
        offsets
    )

    model_file = best_config["model_file"]

    if model_file is None:

        print("Using RRF fallback.")

        combined_scores = rrf_scores

    else:

        model_path = (
            LIGHTGBM_DIR / model_file
        )

        assert model_path.exists()

        booster = lgb.Booster(
            model_file=str(model_path)
        )

        assert booster.num_feature() == (
            N_FEATURES
        )

        assert booster.feature_name() == (
            FEATURE_NAMES
        )

        print("Loaded model:", model_path)

        print(
            "Number of trees:",
            booster.num_trees()
        )

        raw_scores = np.empty(
            len(X),
            dtype=np.float32
        )

        prediction_batch_size = 100000

        for start in tqdm(
            range(
                0,
                len(X),
                prediction_batch_size
            ),
            desc="LightGBM prediction"
        ):

            end = min(
                start + prediction_batch_size,
                len(X)
            )

            raw_scores[start:end] = (
                booster.predict(
                    X[start:end],
                    num_threads=THREADS
                ).astype(np.float32)
            )

        assert np.isfinite(raw_scores).all()

        np.save(
            output_dir
            / "lightgbm_raw_scores.npy",
            raw_scores
        )

        # Pure LightGBM ranking.

        pure_predictions = (
            scores_to_predictions(
                raw_scores,
                data,
                catalog_ids,
                top_k=TOP_K
            )
        )

        save_predictions(
            output_dir
            / "test_lightgbm_pure.json",
            query_ids,
            pure_predictions,
            catalog_ids
        )

        del pure_predictions

        # Reuse training normalization.

        normalized_lgb = normalize_scores(
            raw_scores,
            offsets
        )

        lgb_weight = float(
            best_config["lightgbm_weight"]
        )

        rrf_weight = float(
            best_config["rrf_weight"]
        )

        assert 0.0 <= lgb_weight <= 1.0

        assert 0.0 <= rrf_weight <= 1.0

        assert np.isclose(
            lgb_weight + rrf_weight,
            1.0
        )

        print("LightGBM weight:", lgb_weight)

        print("RRF weight:", rrf_weight)

        combined_scores = (
            lgb_weight * normalized_lgb
            + rrf_weight * normalized_rrf
        )

        del normalized_lgb
        del raw_scores
        del booster

    assert np.isfinite(
        combined_scores
    ).all()

    np.save(
        output_dir
        / "lightgbm_combined_scores.npy",
        combined_scores
    )

    predictions = scores_to_predictions(
        combined_scores,
        data,
        catalog_ids,
        top_k=TOP_K
    )

    save_predictions(
        output_dir
        / "test_lightgbm_candidates.json",
        query_ids,
        predictions,
        catalog_ids
    )

    save_json(
        output_dir
        / "lightgbm_configuration.json",
        best_config
    )

    elapsed = time.time() - start_time

    print(
        "LightGBM runtime:",
        round(elapsed, 2),
        "seconds"
    )

    del data
    del X
    del combined_scores
    del normalized_rrf
    del rrf_scores

    gc.collect()

    return {
        "query_ids": query_ids,
        "predictions": predictions,
        "catalog_ids": catalog_ids,
        "configuration": best_config,
        "runtime_seconds": elapsed
    }


# ==============================
# Load cross-encoder
# ==============================

def load_cross_encoder():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "Cross-encoder inference requires GPU."
        )

    best_config = load_json(
        CROSS_ENCODER_DIR
        / "best_configuration.json"
    )

    checkpoint_path = (
        CROSS_ENCODER_DIR
        / "best_model.pt"
    )

    assert checkpoint_path.exists()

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
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["epoch"] == (
        best_config["epoch"]
    )

    checkpoint_config = checkpoint[
        "configuration"
    ]

    for key in [
        "cross_encoder_weight",
        "baseline_weight",
        "metrics"
    ]:

        assert checkpoint_config[key] == (
            best_config[key]
        )

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    del checkpoint

    model = model.to(DEVICE)

    model.eval()

    print("Cross-encoder model loaded.")

    print("Best epoch:", best_config["epoch"])

    print(
        "Cross-encoder weight:",
        best_config["cross_encoder_weight"]
    )

    print(
        "Baseline weight:",
        best_config["baseline_weight"]
    )

    print(
        "Validation Recall@10:",
        best_config["metrics"]["Recall@10"]
    )

    return model, tokenizer, best_config


# ==============================
# Cross-encoder pair scoring
# ==============================

@torch.inference_mode()
def score_cross_encoder(
    model,
    tokenizer,
    query_ids,
    rankings,
    query_lookup,
    product_lookup,
    output_dir
):

    use_bf16 = (
        torch.cuda.is_bf16_supported()
    )

    print("BF16:", use_bf16)

    print("Maximum length:", MAX_LENGTH)

    print("Evaluation batch size:", EVAL_BATCH_SIZE)

    candidate_lists = [
        ranking[:CROSS_ENCODER_TOP_K]
        for ranking in rankings
    ]

    total_pairs = (
        len(query_ids)
        * CROSS_ENCODER_TOP_K
    )

    print("Total scoring pairs:", total_pairs)

    temporary_score_path = (
        output_dir
        / "cross_encoder_scores.tmp.npy"
    )

    all_scores = np.lib.format.open_memmap(
        temporary_score_path,
        mode="w+",
        dtype=np.float32,
        shape=(
            len(query_ids),
            CROSS_ENCODER_TOP_K
        )
    )

    flat_scores = all_scores.reshape(-1)

    # Convert flat positions into query
    # and product IDs without constructing
    # millions of dictionaries in memory.

    for start in tqdm(
        range(
            0,
            total_pairs,
            EVAL_BATCH_SIZE
        ),
        desc="Cross-encoder test scoring"
    ):

        end = min(
            start + EVAL_BATCH_SIZE,
            total_pairs
        )

        batch = []

        for position in range(start, end):

            query_index = (
                position // CROSS_ENCODER_TOP_K
            )

            candidate_index = (
                position % CROSS_ENCODER_TOP_K
            )

            batch.append({
                "query_id":
                    query_ids[query_index],

                "item_id":
                    candidate_lists[query_index][
                        candidate_index
                    ]
            })

        inputs = tokenize_pairs(
            tokenizer,
            batch,
            query_lookup,
            product_lookup
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16
        ):

            logits = model(
                **inputs
            ).logits.float()

        # Exactly the same scoring formula
        # used during validation.

        scores = (
            logits[:, 1] - logits[:, 0]
        )

        batch_scores = (
            scores.cpu().numpy()
        )

        assert np.isfinite(
            batch_scores
        ).all()

        flat_scores[start:end] = batch_scores

    all_scores.flush()

    del flat_scores
    del all_scores

    final_score_path = (
        output_dir
        / "cross_encoder_scores.npy"
    )

    temporary_score_path.replace(
        final_score_path
    )

    save_json(
        output_dir
        / "cross_encoder_scored_candidates.json",
        {
            "query_ids": query_ids,
            "predictions": candidate_lists
        }
    )

    print(
        "Cross-encoder scores saved:",
        final_score_path
    )

    return np.load(
        final_score_path,
        mmap_mode="r"
    )


# ==============================
# Cross-encoder rank blending
# ==============================

def blend_cross_encoder(
    all_scores,
    baseline_predictions,
    cross_encoder_weight
):

    predictions = []

    assert len(all_scores) == len(
        baseline_predictions
    )

    for i, ranking in enumerate(
        baseline_predictions
    ):

        candidates = ranking[
            :CROSS_ENCODER_TOP_K
        ]

        scores = all_scores[i]

        size = len(candidates)

        assert len(scores) == size

        cross_order = np.argsort(
            -scores,
            kind="stable"
        )

        cross_ranks = np.empty(
            size,
            dtype=np.int32
        )

        cross_ranks[cross_order] = (
            np.arange(1, size + 1)
        )

        baseline_ranks = np.arange(
            1,
            size + 1
        )

        # Same reciprocal rank blending
        # formula as validation.

        combined = (

            cross_encoder_weight
            / (RRF_K + cross_ranks)

            +

            (1.0 - cross_encoder_weight)
            / (RRF_K + baseline_ranks)

        )

        order = np.argsort(
            -combined,
            kind="stable"
        )

        reranked = [
            candidates[j]
            for j in order
        ]

        # Preserve the original candidates
        # outside the top 100.

        tail = ranking[size:]

        final_ranking = reranked + tail

        assert len(final_ranking) == TOP_K

        assert len(set(final_ranking)) == (
            TOP_K
        )

        predictions.append(
            final_ranking
        )

    return predictions


# ==============================
# Cross-encoder inference
# ==============================

def run_cross_encoder(
    baseline,
    output_dir,
    smoke_test=False
):

    start_time = time.time()

    print("\n===== CROSS-ENCODER TEST INFERENCE =====")

    query_ids = baseline["query_ids"]

    baseline_predictions = (
        baseline["predictions"]
    )

    catalog_ids = baseline["catalog_ids"]

    catalog, train, test = load_datasets()

    if smoke_test:

        test = test[:20]

    expected_query_ids = [
        q["query_id"] for q in test
    ]

    assert expected_query_ids == query_ids

    loaded_catalog_ids, product_docs = (
        prepare_catalog(catalog)
    )

    assert loaded_catalog_ids == catalog_ids

    product_lookup = dict(
        zip(
            loaded_catalog_ids,
            product_docs
        )
    )

    query_lookup = {
        q["query_id"]: build_query_text(q)
        for q in test
    }

    del catalog
    del train
    del test
    del product_docs

    gc.collect()

    model, tokenizer, best_config = (
        load_cross_encoder()
    )

    scores = score_cross_encoder(
        model=model,
        tokenizer=tokenizer,
        query_ids=query_ids,
        rankings=baseline_predictions,
        query_lookup=query_lookup,
        product_lookup=product_lookup,
        output_dir=output_dir
    )

    cross_weight = float(
        best_config["cross_encoder_weight"]
    )

    assert 0.0 <= cross_weight <= 1.0

    predictions = blend_cross_encoder(
        scores,
        baseline_predictions,
        cross_weight
    )

    save_predictions(
        output_dir
        / "test_cross_encoder_candidates.json",
        query_ids,
        predictions,
        catalog_ids
    )

    save_json(
        output_dir
        / "cross_encoder_configuration.json",
        best_config
    )

    del model
    del tokenizer
    del scores

    gc.collect()

    torch.cuda.empty_cache()

    elapsed = time.time() - start_time

    print(
        "Cross-encoder runtime:",
        round(elapsed, 2),
        "seconds"
    )

    return {
        "query_ids": query_ids,
        "predictions": predictions,
        "configuration": best_config,
        "runtime_seconds": elapsed
    }


# ==============================
# Main pipeline
# ==============================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    parser.add_argument(
        "--method",
        choices=[
            "lightgbm",
            "cross_encoder",
            "all"
        ],
        default="all"
    )

    args = parser.parse_args()

    set_seed(SEED)

    start_time = time.time()

    print("===== TEST RERANKING PIPELINE =====")

    if args.smoke_test:

        feature_dir = (
            CHECKPOINT_DIR
            / "test_features_smoke"
        )

        output_dir = (
            CHECKPOINT_DIR
            / "test_reranking_smoke"
        )

        print("SMOKE TEST MODE")

    else:

        feature_dir = (
            CHECKPOINT_DIR
            / "test_features"
        )

        output_dir = (
            CHECKPOINT_DIR
            / "test_reranking"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==========================
    # LightGBM stage
    # ==========================

    if args.method in [
        "lightgbm",
        "all"
    ]:

        baseline = run_lightgbm(
            feature_dir,
            output_dir
        )

    else:

        # Reuse previously generated
        # LightGBM predictions.

        saved = load_json(
            output_dir
            / "test_lightgbm_candidates.json"
        )

        metadata = load_json(
            feature_dir / "metadata.json"
        )

        query_ids = metadata["query_ids"]

        catalog_ids = load_json(
            feature_dir / "catalog_ids.json"
        )

        predictions = align_predictions(
            saved,
            query_ids
        )

        validate_predictions(
            predictions,
            query_ids,
            catalog_ids
        )

        baseline = {
            "query_ids": query_ids,
            "predictions": predictions,
            "catalog_ids": catalog_ids,
            "configuration": load_json(
                output_dir
                / "lightgbm_configuration.json"
            )
        }

    # ==========================
    # Cross-encoder stage
    # ==========================

    cross_result = None

    if args.method in [
        "cross_encoder",
        "all"
    ]:

        cross_result = run_cross_encoder(
            baseline,
            output_dir,
            smoke_test=args.smoke_test
        )

    # ==========================
    # Final model selection
    # ==========================

    final_predictions = (
        baseline["predictions"]
    )

    final_method = "lightgbm"

    baseline_recall = baseline[
        "configuration"
    ]["metrics"]["Recall@10"]

    final_recall = baseline_recall

    if cross_result is not None:

        cross_recall = cross_result[
            "configuration"
        ]["metrics"]["Recall@10"]

        cross_weight = cross_result[
            "configuration"
        ]["cross_encoder_weight"]

        if (
            cross_recall > baseline_recall
            and cross_weight > 0.0
        ):

            final_predictions = (
                cross_result["predictions"]
            )

            final_method = "cross_encoder"

            final_recall = cross_recall

    save_predictions(
        output_dir
        / "test_final_candidates.json",
        baseline["query_ids"],
        final_predictions,
        baseline["catalog_ids"]
    )

    elapsed = time.time() - start_time

    summary = {
        "seed": SEED,
        "smoke_test": args.smoke_test,
        "requested_method": args.method,
        "test_queries": len(
            baseline["query_ids"]
        ),
        "lightgbm_configuration":
            baseline["configuration"],
        "cross_encoder_configuration": (
            cross_result["configuration"]
            if cross_result is not None
            else None
        ),
        "selected_final_method": final_method,
        "selected_validation_recall_at_10":
            final_recall,
        "runtime_seconds": elapsed
    }

    save_json(
        output_dir
        / "test_reranking_results.json",
        summary
    )

    print("\n===== FINAL RERANKING SUMMARY =====")

    print(
        "Test queries:",
        len(baseline["query_ids"])
    )

    print(
        "LightGBM validation Recall@10:",
        baseline_recall
    )

    if cross_result is not None:

        print(
            "Cross-encoder validation Recall@10:",
            cross_result["configuration"][
                "metrics"
            ]["Recall@10"]
        )

    print("Selected method:", final_method)

    print(
        "Selected validation Recall@10:",
        final_recall
    )

    print(
        "Runtime:",
        round(elapsed, 2),
        "seconds"
    )

    print("\nTEST RERANKING COMPLETED!")


if __name__ == "__main__":
    main()
