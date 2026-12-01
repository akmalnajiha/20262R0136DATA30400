
import json
import time
import gc
import os
import argparse

import numpy as np
import lightgbm as lgb

from config import (
    set_seed,
    CHECKPOINT_DIR,
    EXPERIMENT_DIR
)

from preprocess import load_datasets
from split_data import create_validation_split

from evaluate import (
    evaluate_retrieval,
    print_results
)


# ==============================
# Configuration
# ==============================

SEED = 42

FEATURE_DIR = (
    CHECKPOINT_DIR / "reranker_features"
)

OUTPUT_DIR = (
    CHECKPOINT_DIR / "lightgbm_reranker"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

THREADS = min(8, os.cpu_count() or 1)

EVAL_K = (1, 5, 10, 20, 50, 100, 200)

BLEND_WEIGHTS = [
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0
]

CONFIGURATIONS = {

    "A_conservative": {
        "num_leaves": 31,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "min_child_samples": 100
    },

    "B_balanced": {
        "num_leaves": 63,
        "learning_rate": 0.05,
        "n_estimators": 700,
        "min_child_samples": 100
    },

    "C_complex": {
        "num_leaves": 127,
        "learning_rate": 0.03,
        "n_estimators": 1000,
        "min_child_samples": 150
    }
}


# ==============================
# JSON utilities
# ==============================

def load_json(path):

    with open(path, encoding="utf-8") as f:

        return json.load(f)


def save_json(path, data):

    temporary_path = path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(data, f, indent=4)

    temporary_path.replace(path)


# ==============================
# Load feature arrays
# ==============================

def load_split(split_name):

    directory = FEATURE_DIR / split_name

    metadata = load_json(
        directory / "metadata.json"
    )

    assert metadata["complete"]

    X = np.load(
        directory / "features.npy",
        mmap_mode="r"
    )

    y = np.load(
        directory / "labels.npy",
        mmap_mode="r"
    )

    groups = np.load(
        directory / "groups.npy"
    )

    product_indices = np.load(
        directory / "product_indices.npy",
        mmap_mode="r"
    )

    offsets = np.concatenate([
        np.array([0], dtype=np.int64),
        np.cumsum(groups, dtype=np.int64)
    ])

    assert X.shape[0] == len(y)

    assert X.shape[1] == len(
        metadata["feature_names"]
    )

    assert len(y) == len(product_indices)

    assert offsets[-1] == len(y)

    assert len(groups) == len(
        metadata["query_ids"]
    )

    assert np.all(groups > 0)

    return {
        "X": X,
        "y": y,
        "groups": groups,
        "offsets": offsets,
        "product_indices": product_indices,
        "metadata": metadata
    }


# ==============================
# Remove training groups without
# a positive candidate
# ==============================

def prepare_training_data(data):

    X = data["X"]
    y = data["y"]

    groups = data["groups"]
    offsets = data["offsets"]

    keep = np.zeros(
        len(y),
        dtype=bool
    )

    kept_groups = []

    missing_groups = 0

    for i, group_size in enumerate(groups):

        start = offsets[i]
        end = offsets[i + 1]

        positives = int(
            y[start:end].sum()
        )

        assert positives <= 1

        if positives == 1:

            keep[start:end] = True

            kept_groups.append(
                int(group_size)
            )

        else:

            missing_groups += 1

    X_train = np.ascontiguousarray(
        X[keep],
        dtype=np.float32
    )

    y_train = np.asarray(
        y[keep],
        dtype=np.int32
    )

    train_groups = np.asarray(
        kept_groups,
        dtype=np.int32
    )

    assert train_groups.sum() == len(y_train)

    assert y_train.sum() == len(train_groups)

    print("\n===== TRAINING DATA =====")

    print(
        "Original query groups:",
        len(groups)
    )

    print(
        "Retained query groups:",
        len(train_groups)
    )

    print(
        "Excluded query groups:",
        missing_groups
    )

    print(
        "Training rows:",
        f"{len(y_train):,}"
    )

    print(
        "Positive labels:",
        int(y_train.sum())
    )

    return (
        X_train,
        y_train,
        train_groups
    )


# ==============================
# Convert scores to predictions
# ==============================

def scores_to_predictions(
    scores,
    data,
    catalog_ids,
    top_k=200
):

    predictions = []

    offsets = data["offsets"]

    product_indices = data[
        "product_indices"
    ]

    for i in range(len(data["groups"])):

        start = offsets[i]
        end = offsets[i + 1]

        group_scores = scores[
            start:end
        ]

        order = np.argsort(
            -group_scores,
            kind="stable"
        )[:top_k]

        indices = product_indices[
            start:end
        ][order]

        predictions.append([
            catalog_ids[int(index)]
            for index in indices
        ])

    return predictions


# ==============================
# Per-query score normalization
# ==============================

def normalize_scores(scores, offsets):

    normalized = np.zeros(
        len(scores),
        dtype=np.float32
    )

    for i in range(len(offsets) - 1):

        start = offsets[i]
        end = offsets[i + 1]

        values = scores[start:end]

        minimum = values.min()
        maximum = values.max()

        difference = maximum - minimum

        if difference > 1e-8:

            normalized[start:end] = (
                values - minimum
            ) / difference

    return normalized


# ==============================
# Evaluate ranking scores
# ==============================

def evaluate_scores(
    scores,
    data,
    catalog_ids,
    ground_truth
):

    predictions = scores_to_predictions(
        scores,
        data,
        catalog_ids
    )

    metrics = evaluate_retrieval(
        predictions,
        ground_truth,
        ks=EVAL_K
    )

    return metrics, predictions


# ==============================
# Train one LambdaRank model
# ==============================

def train_ranker(
    name,
    parameters,
    X_train,
    y_train,
    train_groups,
    val_data,
    feature_names
):

    print(
        f"\n===== TRAINING {name} ====="
    )

    model = lgb.LGBMRanker(
        objective="lambdarank",

        metric="ndcg",

        lambdarank_truncation_level=13,
        lambdarank_norm=True,

        max_bin=127,

        colsample_bytree=0.9,

        reg_alpha=0.1,
        reg_lambda=1.0,

        random_state=SEED,

        deterministic=True,
        force_col_wise=True,

        n_jobs=THREADS,

        verbosity=-1,

        **parameters
    )

    model.fit(
        X_train,
        y_train,

        group=train_groups,

        eval_set=[
            (
                val_data["X"],
                val_data["y"]
            )
        ],

        eval_group=[
            val_data["groups"]
        ],

        eval_names=["validation"],

        eval_at=[10],

        feature_name=feature_names,

        callbacks=[
            lgb.early_stopping(
                stopping_rounds=50,
                first_metric_only=True
            ),

            lgb.log_evaluation(
                period=25
            )
        ]
    )

    return model


# ==============================
# Main experiment
# ==============================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        choices=[
            "all",
            *CONFIGURATIONS.keys()
        ],
        default="all"
    )

    args = parser.parse_args()

    set_seed()

    total_start = time.time()

    print("===== LIGHTGBM RERANKER =====")

    print("LightGBM:", lgb.__version__)
    print("CPU threads:", THREADS)

    catalog_ids = load_json(
        FEATURE_DIR / "catalog_ids.json"
    )

    assert len(catalog_ids) == 50000

    assert len(set(catalog_ids)) == 50000

    train_data = load_split("train")

    val_data = load_split(
        "validation"
    )

    feature_names = train_data[
        "metadata"
    ]["feature_names"]

    assert feature_names == val_data[
        "metadata"
    ]["feature_names"]

    assert len(feature_names) == 34

    assert len(train_data["groups"]) == 18000

    assert len(val_data["groups"]) == 2000

    train_query_ids = train_data[
        "metadata"
    ]["query_ids"]

    val_query_ids = val_data[
        "metadata"
    ]["query_ids"]

    assert set(train_query_ids).isdisjoint(
        val_query_ids
    )

    # Load ground truth in correct query order

    catalog, train, test = load_datasets()

    train_set, val_set = (
        create_validation_split(train)
    )

    expected_val_ids = [
        q["query_id"] for q in val_set
    ]

    expected_train_ids = [
        q["query_id"] for q in train_set
    ]

    assert val_query_ids == expected_val_ids

    assert train_query_ids == expected_train_ids

    ground_truth = [
        q["item_id"] for q in val_set
    ]

    # Verify saved labels against product IDs

    for i, truth in enumerate(ground_truth):

        start = val_data["offsets"][i]
        end = val_data["offsets"][i + 1]

        indices = val_data[
            "product_indices"
        ][start:end]

        expected_labels = np.asarray([
            int(catalog_ids[int(j)] == truth)
            for j in indices
        ], dtype=np.uint8)

        assert np.array_equal(
            expected_labels,
            val_data["y"][start:end]
        )

    del catalog, train, test
    del train_set, val_set

    gc.collect()

    # ==============================
    # Prepare training groups
    # ==============================

    (
        X_train,
        y_train,
        train_groups
    ) = prepare_training_data(
        train_data
    )

    del train_data
    gc.collect()

    # ==============================
    # Reconstruct RRF baseline
    # ==============================

    print("\n===== RRF BASELINE =====")

    rrf_column = feature_names.index(
        "rrf_score"
    )

    rrf_scores = np.asarray(
        val_data["X"][:, rrf_column]
    )

    rrf_results, _ = evaluate_scores(
        rrf_scores,
        val_data,
        catalog_ids,
        ground_truth
    )

    print_results(rrf_results)

    if abs(
        rrf_results["Recall@10"] - 0.58
    ) > 0.005:

        raise RuntimeError(
            "RRF baseline differs unexpectedly. "
            "Check feature alignment."
        )

    normalized_rrf = normalize_scores(
        rrf_scores,
        val_data["offsets"]
    )

    all_results = []

    # Keep RRF as a safe fallback

    best_result = {
        "configuration": "rrf_baseline",
        "lightgbm_weight": 0.0,
        "metrics": rrf_results,
        "model_file": None
    }

    selected_configs = (
        CONFIGURATIONS
        if args.config == "all"
        else {
            args.config:
                CONFIGURATIONS[args.config]
        }
    )

    # ==============================
    # Run configurations
    # ==============================

    for name, parameters in (
        selected_configs.items()
    ):

        start = time.time()

        model = train_ranker(
            name,
            parameters,
            X_train,
            y_train,
            train_groups,
            val_data,
            feature_names
        )

        best_iteration = (
            model.best_iteration_
        )

        print(
            "Best iteration:",
            best_iteration
        )

        scores = model.predict(
            val_data["X"],
            num_iteration=best_iteration
        ).astype(np.float32)

        assert np.isfinite(scores).all()

        # Save model

        model_path = (
            OUTPUT_DIR / f"{name}.txt"
        )

        model.booster_.save_model(
            str(model_path),
            num_iteration=best_iteration
        )

        np.save(
            OUTPUT_DIR / f"{name}_val_scores.npy",
            scores
        )

        # Evaluate pure LightGBM ranking

        print(
            "\n===== PURE LIGHTGBM ====="
        )

        pure_results, _ = evaluate_scores(
            scores,
            val_data,
            catalog_ids,
            ground_truth
        )

        print_results(pure_results)

        # Feature importance

        importances = (
            model.booster_.feature_importance(
                importance_type="gain",
                iteration=best_iteration
            )
        )

        feature_importance = sorted(
            [
                {
                    "feature": feature,
                    "gain": float(gain)
                }
                for feature, gain in zip(
                    feature_names,
                    importances
                )
            ],
            key=lambda x: x["gain"],
            reverse=True
        )

        print(
            "\n===== TOP 10 FEATURES ====="
        )

        for feature in feature_importance[:10]:

            print(
                f"{feature['feature']:25s} | "
                f"{feature['gain']:.2f}"
            )

        # ==============================
        # Blend with RRF
        # ==============================

        print("\n===== BLENDING EXPERIMENTS =====")

        normalized_lgb = normalize_scores(
            scores,
            val_data["offsets"]
        )

        blend_results = []

        for weight in BLEND_WEIGHTS:

            combined_scores = (

                weight * normalized_lgb

                +

                (1.0 - weight)
                * normalized_rrf

            )

            results, predictions = (
                evaluate_scores(
                    combined_scores,
                    val_data,
                    catalog_ids,
                    ground_truth
                )
            )

            result = {
                "configuration": name,
                "lightgbm_weight": weight,
                "rrf_weight": round(
                    1.0 - weight,
                    2
                ),
                "metrics": results,
                "model_file": model_path.name
            }

            blend_results.append(result)

            print(
                f"LGB={weight:.1f} | "
                f"RRF={1-weight:.1f} | "
                f"R@10: "
                f"{results['Recall@10']:.4f} | "
                f"R@100: "
                f"{results['Recall@100']:.4f} | "
                f"R@200: "
                f"{results['Recall@200']:.4f}"
            )

            if (
                results["Recall@10"]
                >
                best_result["metrics"]["Recall@10"]
            ):

                best_result = result.copy()

                save_json(
                    OUTPUT_DIR
                    / "best_val_predictions.json",
                    {
                        "query_ids": val_query_ids,
                        "predictions": predictions
                    }
                )

                save_json(
                    OUTPUT_DIR
                    / "best_configuration.json",
                    best_result
                )

        ranked_blends = sorted(
            blend_results,
            key=lambda x:
                x["metrics"]["Recall@10"],
            reverse=True
        )

        elapsed = time.time() - start

        experiment = {
            "configuration": name,
            "parameters": parameters,
            "best_iteration": best_iteration,
            "pure_lightgbm_metrics": pure_results,
            "feature_importance": feature_importance,
            "blend_results": ranked_blends,
            "best_blend": ranked_blends[0],
            "runtime_seconds": elapsed
        }

        all_results.append(experiment)

        save_json(
            OUTPUT_DIR / f"{name}_results.json",
            experiment
        )

        print(
            "\nBest blend for",
            name,
            ":",
            ranked_blends[0]
        )

        print(
            "Runtime:",
            round(elapsed, 2),
            "seconds"
        )

        del model
        del scores
        del normalized_lgb

        gc.collect()

    # ==============================
    # Final summary
    # ==============================

    print("\n===== FINAL RERANKER SUMMARY =====")

    print(
        "Original AWS baseline: 0.3935"
    )

    print(
        "Fine-tuned BERT: 0.4710"
    )

    print(
        "RRF fusion:",
        rrf_results["Recall@10"]
    )

    for experiment in all_results:

        pure = experiment[
            "pure_lightgbm_metrics"
        ]

        blend = experiment["best_blend"]

        print(
            f"{experiment['configuration']:20s} | "
            f"Pure R@10: "
            f"{pure['Recall@10']:.4f} | "
            f"Best blend R@10: "
            f"{blend['metrics']['Recall@10']:.4f} | "
            f"LGB weight: "
            f"{blend['lightgbm_weight']:.1f}"
        )

    # Save RRF fallback if no model improves it

    if best_result["model_file"] is None:

        predictions = scores_to_predictions(
            rrf_scores,
            val_data,
            catalog_ids
        )

        save_json(
            OUTPUT_DIR
            / "best_val_predictions.json",
            {
                "query_ids": val_query_ids,
                "predictions": predictions
            }
        )

    save_json(
        OUTPUT_DIR / "best_configuration.json",
        best_result
    )

    print("\nBest configuration:")

    print(json.dumps(
        best_result,
        indent=4
    ))

    print_results(
        best_result["metrics"]
    )

    total_runtime = (
        time.time() - total_start
    )

    output = {
        "seed": SEED,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "training_queries": len(train_groups),
        "training_candidate_pairs": len(y_train),
        "validation_queries": len(val_query_ids),
        "rrf_baseline": rrf_results,
        "experiments": all_results,
        "best_configuration": best_result,
        "total_runtime_seconds": total_runtime
    }

    result_name = (
        "lightgbm_reranker_results.json"
        if args.config == "all"
        else f"lightgbm_{args.config}_results.json"
    )

    save_json(
        EXPERIMENT_DIR / result_name,
        output
    )

    print(
        "\nTotal runtime:",
        round(total_runtime, 2),
        "seconds"
    )

    print("\nLightGBM reranking completed!")
