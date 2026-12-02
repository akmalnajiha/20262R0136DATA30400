
import time
import numpy as np

from config import SEED, CHECKPOINT_DIR, set_seed

from generate_training_candidates import (
    load_json,
    save_json,
    align_predictions
)

from optimize_rank_fusion import (
    calculate_ranks,
    fused_order,
    get_hits,
    summarize
)

from optimize_score_fusion import (
    normalize_matrix,
    sha256_file
)


ROOT = CHECKPOINT_DIR / "improvement_experiments"

CACHE_DIR = ROOT / "validation_cache"

RRF_DIR = ROOT / "E01_E02_rank_fusion"

SCORE_DIR = ROOT / "E03_score_fusion"

OUTPUT_DIR = ROOT / "E04_adaptive_fusion"


BASE_WEIGHTS = [
    0.35, 0.38, 0.40, 0.43,
    0.45, 0.48, 0.50
]

STRENGTHS = [
    0.025, 0.05, 0.075,
    0.10, 0.15, 0.20, 0.30
]

RRF_VALUES = [10, 15, 20]

CONFIDENCE_METHODS = [
    "top1_margin",
    "top5_margin",
    "entropy",
    "combined"
]

GATES = [
    "none",
    "disagreement"
]


# ==============================
# Confidence estimation
# ==============================

def standardize(scores):

    scores = np.asarray(
        scores,
        dtype=np.float64
    )

    return (
        scores
        - scores.mean(
            axis=1,
            keepdims=True
        )
    ) / np.maximum(
        scores.std(
            axis=1,
            keepdims=True
        ),
        1e-8
    )


def confidence_features(scores):

    standardized = standardize(scores)

    ordered = np.sort(
        standardized,
        axis=1
    )[:, ::-1]

    top1_margin = (
        ordered[:, 0]
        - ordered[:, 1]
    )

    top5_margin = (
        ordered[:, 0]
        - ordered[:, 4]
    )

    probabilities = normalize_matrix(
        scores,
        "softmax",
        temperature=1.0
    )

    entropy = -np.sum(
        probabilities
        * np.log(
            np.maximum(
                probabilities,
                1e-12
            )
        ),
        axis=1
    )

    entropy_confidence = (
        1.0
        - entropy
        / np.log(scores.shape[1])
    )

    return {
        "top1_margin": top1_margin,
        "top5_margin": top5_margin,
        "entropy": entropy_confidence
    }


def confidence_signals(
    ce_scores,
    lgb_scores
):

    ce_features = confidence_features(
        ce_scores
    )

    lgb_features = confidence_features(
        lgb_scores
    )

    signals = {}

    for method in [
        "top1_margin",
        "top5_margin",
        "entropy"
    ]:

        ce = ce_features[method]

        lgb = lgb_features[method]

        # Relative confidence difference.
        # Bounded between -1 and 1.

        signals[method] = (
            ce - lgb
        ) / (
            np.abs(ce)
            + np.abs(lgb)
            + 1e-8
        )

    signals["combined"] = (
        signals["top1_margin"]
        + signals["top5_margin"]
        + signals["entropy"]
    ) / 3.0

    return signals


def calculate_agreement(
    ce_ranks,
    baseline_ranks
):

    ce_top10 = ce_ranks <= 10

    baseline_top10 = (
        baseline_ranks <= 10
    )

    overlap = np.sum(
        ce_top10 & baseline_top10,
        axis=1
    ) / 10.0

    return overlap


# ==============================
# Adaptive ranking
# ==============================

def adaptive_weights(
    signal,
    agreement,
    base_weight,
    strength,
    gate
):

    adjustment = strength * signal

    if gate == "disagreement":

        adjustment *= (
            1.0 - agreement
        )

    elif gate != "none":

        raise ValueError(
            f"Unknown gate: {gate}"
        )

    return np.clip(
        base_weight + adjustment,
        0.0,
        1.0
    )


def adaptive_order(
    ce_ranks,
    baseline_ranks,
    weights,
    rrf_k
):

    weights = np.asarray(
        weights
    ).reshape(-1, 1)

    combined = (
        weights
        / (rrf_k + ce_ranks)
        +
        (1.0 - weights)
        / (rrf_k + baseline_ranks)
    )

    return np.argsort(
        -combined,
        axis=1,
        kind="stable"
    )


def apply_adaptive_configuration(
    ce_scores,
    lgb_scores,
    configuration
):

    ce_ranks = calculate_ranks(
        ce_scores
    )

    baseline_ranks = np.arange(
        1,
        ce_scores.shape[1] + 1
    )

    signals = confidence_signals(
        ce_scores,
        lgb_scores
    )

    agreement = calculate_agreement(
        ce_ranks,
        baseline_ranks
    )

    weights = adaptive_weights(
        signals[
            configuration["confidence_method"]
        ],
        agreement,
        configuration["base_weight"],
        configuration["strength"],
        configuration["gate"]
    )

    order = adaptive_order(
        ce_ranks,
        baseline_ranks,
        weights,
        configuration["rrf_k"]
    )

    return order, weights


def reconstruct_predictions(
    rankings,
    order
):

    return [
        [
            ranking[int(j)]
            for j in row
        ] + ranking[100:]
        for ranking, row in zip(
            rankings,
            order
        )
    ]


# ==============================
# Main experiment
# ==============================

def main():

    set_seed(SEED)

    start_time = time.time()

    print("===== E04 ADAPTIVE FUSION =====")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = load_json(
        CACHE_DIR / "metadata.json"
    )

    assert metadata["complete"]
    assert not metadata["smoke_test"]

    score_path = (
        CACHE_DIR
        / "cross_encoder_scores.npy"
    )

    assert sha256_file(score_path) == (
        metadata["score_sha256"]
    )

    assert sha256_file(
        CHECKPOINT_DIR
        / "lightgbm_reranker"
        / "best_val_predictions.json"
    ) == metadata["baseline_sha256"]

    ce_scores = np.load(score_path)

    lgb_scores = np.load(
        SCORE_DIR
        / "aligned_lightgbm_combined.npy"
    )

    baseline = load_json(
        CACHE_DIR
        / "baseline_rankings.json"
    )

    truth = load_json(
        CACHE_DIR
        / "validation_ground_truth.json"
    )

    candidates = load_json(
        CACHE_DIR
        / "cross_encoder_scored_candidates.json"
    )

    query_ids = baseline["query_ids"]

    rankings = baseline["predictions"]

    targets = truth["item_ids"]

    assert query_ids == truth["query_ids"]

    assert query_ids == (
        candidates["query_ids"]
    )

    assert len(query_ids) == 2000

    assert len(set(query_ids)) == 2000

    assert len(rankings) == 2000

    assert len(targets) == 2000

    assert len(
        candidates["predictions"]
    ) == 2000

    assert ce_scores.shape == (2000, 100)

    assert lgb_scores.shape == (
        ce_scores.shape
    )

    assert np.isfinite(ce_scores).all()

    assert np.isfinite(lgb_scores).all()

    assert all(
        len(ranking) == 200
        and len(set(ranking)) == 200
        for ranking in rankings
    )

    assert all(
        ranking[:100] == scored
        for ranking, scored in zip(
            rankings,
            candidates["predictions"]
        )
    )

    # LightGBM scores should follow
    # the original descending ranking.

    assert np.all(
        np.diff(
            lgb_scores,
            axis=1
        ) <= 1e-7
    )

    target_positions = np.array([
        ranking[:100].index(target)
        if target in ranking[:100]
        else -1
        for ranking, target in zip(
            rankings,
            targets
        )
    ], dtype=np.int32)

    ce_ranks = calculate_ranks(
        ce_scores
    )

    baseline_ranks = np.arange(
        1, 101,
        dtype=np.int32
    )

    # ==============================
    # Reference E01-E02 model
    # ==============================

    rrf_config = load_json(
        RRF_DIR
        / "best_configuration.json"
    )

    reference_order = fused_order(
        ce_ranks,
        baseline_ranks,
        rrf_config[
            "cross_encoder_weight"
        ],
        rrf_config["rrf_k"]
    )

    reference_hits = get_hits(
        reference_order,
        target_positions
    )

    reference_recall = float(
        reference_hits.mean()
    )

    assert np.isclose(
        reference_recall,
        rrf_config["metrics"]["Recall@10"]
    )

    reference_predictions = (
        reconstruct_predictions(
            rankings,
            reference_order
        )
    )

    assert reference_predictions == (
        align_predictions(
            load_json(
                RRF_DIR
                / "best_val_predictions.json"
            ),
            query_ids
        )
    )

    print(
        "E01-E02 reproducibility: EXACT MATCH"
    )

    print(
        "E01-E02 Recall@10:",
        reference_recall
    )

    e03_config = load_json(
        SCORE_DIR
        / "best_configuration.json"
    )

    e03_recall = e03_config[
        "metrics"
    ]["Recall@10"]

    print("E03 Recall@10:", e03_recall)

    # ==============================
    # Calculate confidence signals
    # ==============================

    signals = confidence_signals(
        ce_scores,
        lgb_scores
    )

    agreement = calculate_agreement(
        ce_ranks,
        baseline_ranks
    )

    print(
        "Mean top-10 agreement:",
        round(float(agreement.mean()), 4)
    )

    for method, signal in signals.items():

        print(
            method,
            "signal percentiles:",
            np.round(
                np.percentile(
                    signal,
                    [10, 25, 50, 75, 90]
                ),
                4
            ).tolist()
        )

    # ==============================
    # Register static fallback
    # ==============================

    results = [{
        "method": "static_rrf",
        "rrf_k": rrf_config["rrf_k"],
        "cross_encoder_weight": (
            rrf_config[
                "cross_encoder_weight"
            ]
        ),
        "metrics": summarize(
            reference_order,
            target_positions
        )
    }]

    hit_results = [reference_hits]

    best_result = results[0]

    best_order = reference_order.copy()

    best_weights = np.full(
        len(query_ids),
        rrf_config[
            "cross_encoder_weight"
        ]
    )

    # ==============================
    # Adaptive parameter search
    # ==============================

    for method in CONFIDENCE_METHODS:

        best_method_recall = -1.0

        for gate in GATES:

            for k in RRF_VALUES:

                for base_weight in BASE_WEIGHTS:

                    for strength in STRENGTHS:

                        weights = adaptive_weights(
                            signals[method],
                            agreement,
                            base_weight,
                            strength,
                            gate
                        )

                        order = adaptive_order(
                            ce_ranks,
                            baseline_ranks,
                            weights,
                            k
                        )

                        hits = get_hits(
                            order,
                            target_positions
                        )

                        recall = float(
                            hits.mean()
                        )

                        result = {
                            "method": "adaptive_rrf",
                            "confidence_method": method,
                            "gate": gate,
                            "rrf_k": k,
                            "base_weight": base_weight,
                            "strength": strength,
                            "mean_ce_weight": float(
                                weights.mean()
                            ),
                            "metrics": summarize(
                                order,
                                target_positions
                            )
                        }

                        results.append(result)

                        hit_results.append(hits)

                        best_method_recall = max(
                            best_method_recall,
                            recall
                        )

                        if recall > best_result[
                            "metrics"
                        ]["Recall@10"]:

                            best_result = result

                            best_order = order.copy()

                            best_weights = (
                                weights.copy()
                            )

        print(
            f"{method:12s} | "
            f"Best R@10="
            f"{best_method_recall:.4f}"
        )

    # ==============================
    # Five-fold diagnostic
    # ==============================

    hit_matrix = np.asarray(
        hit_results,
        dtype=bool
    )

    rng = np.random.default_rng(SEED)

    folds = np.array_split(
        rng.permutation(len(query_ids)),
        5
    )

    fold_results = []

    for i, heldout in enumerate(folds):

        fit_indices = np.concatenate([
            fold
            for j, fold in enumerate(folds)
            if j != i
        ])

        fit_recalls = hit_matrix[
            :, fit_indices
        ].mean(axis=1)

        selected = int(
            np.argmax(fit_recalls)
        )

        heldout_recall = float(
            hit_matrix[
                selected,
                heldout
            ].mean()
        )

        baseline_recall = float(
            reference_hits[
                heldout
            ].mean()
        )

        fold_results.append({
            "fold": i + 1,
            "configuration": results[selected],
            "heldout_recall": heldout_recall,
            "reference_recall": baseline_recall,
            "improvement": (
                heldout_recall
                - baseline_recall
            )
        })

    cv_recall = float(np.mean([
        fold["heldout_recall"]
        for fold in fold_results
    ]))

    cv_improvement = float(np.mean([
        fold["improvement"]
        for fold in fold_results
    ]))

    # ==============================
    # Paired bootstrap diagnostic
    # ==============================

    best_hits = get_hits(
        best_order,
        target_positions
    )

    differences = (
        best_hits.astype(np.float64)
        - reference_hits.astype(np.float64)
    )

    bootstrap = []

    for _ in range(2000):

        indices = rng.integers(
            0,
            len(query_ids),
            size=len(query_ids)
        )

        bootstrap.append(
            differences[indices].mean()
        )

    lower, upper = np.quantile(
        bootstrap,
        [0.025, 0.975]
    )

    # ==============================
    # Verify selected configuration
    # ==============================

    if best_result["method"] == (
        "adaptive_rrf"
    ):

        reproduced_order, reproduced_weights = (
            apply_adaptive_configuration(
                ce_scores,
                lgb_scores,
                best_result
            )
        )

        assert np.array_equal(
            reproduced_order,
            best_order
        )

        assert np.allclose(
            reproduced_weights,
            best_weights
        )

    best_predictions = (
        reconstruct_predictions(
            rankings,
            best_order
        )
    )

    assert all(
        len(ranking) == 200
        and len(set(ranking)) == 200
        for ranking in best_predictions
    )

    best_recall = best_result[
        "metrics"
    ]["Recall@10"]

    ranked = sorted(
        results,
        key=lambda result: (
            -result["metrics"]["Recall@10"]
        )
    )

    # ==============================
    # Save experiment artifacts
    # ==============================

    np.save(
        OUTPUT_DIR
        / "best_query_weights.npy",
        best_weights
    )

    save_json(
        OUTPUT_DIR
        / "best_val_predictions.json",
        {
            "query_ids": query_ids,
            "predictions": best_predictions
        }
    )

    save_json(
        OUTPUT_DIR
        / "best_configuration.json",
        best_result
    )

    save_json(
        OUTPUT_DIR / "all_results.json",
        ranked
    )

    summary = {
        "experiment": "E04_adaptive_fusion",
        "seed": SEED,
        "configuration_count": len(results),
        "validation_queries": len(query_ids),
        "score_sha256": metadata["score_sha256"],
        "lightgbm_score_sha256": sha256_file(
            SCORE_DIR
            / "aligned_lightgbm_combined.npy"
        ),
        "reference_recall_at_10": reference_recall,
        "e03_recall_at_10": e03_recall,
        "best": best_result,
        "improvement_over_rrf": (
            best_recall - reference_recall
        ),
        "improvement_over_e03": (
            best_recall - e03_recall
        ),
        "five_fold_recall_at_10": cv_recall,
        "five_fold_improvement": cv_improvement,
        "five_fold_diagnostic": fold_results,
        "paired_bootstrap_95_ci": [
            float(lower),
            float(upper)
        ],
        "weight_percentiles": np.percentile(
            best_weights,
            [0, 10, 25, 50, 75, 90, 100]
        ).tolist(),
        "uncertainty_note": (
            "Exploratory diagnostics on previously "
            "tuned validation data. Bootstrap "
            "interval does not adjust for selection."
        ),
        "runtime_seconds": (
            time.time() - start_time
        )
    }

    save_json(
        OUTPUT_DIR / "summary.json",
        summary
    )

    print("\n===== TOP 10 CONFIGURATIONS =====")

    for i, result in enumerate(
        ranked[:10],
        start=1
    ):

        print(
            f"{i:2d}. "
            f"Method={result['method']} | "
            f"Confidence="
            f"{result.get('confidence_method', 'none')} | "
            f"k={result['rrf_k']} | "
            f"Base="
            f"{result.get('base_weight', result.get('cross_encoder_weight'))} | "
            f"Strength={result.get('strength', 0)} | "
            f"Gate={result.get('gate', 'none')} | "
            f"R@10="
            f"{result['metrics']['Recall@10']:.4f}"
        )

    print("\n===== FINAL E04 SUMMARY =====")

    print("Configurations:", len(results))

    print(
        "E01-E02 Recall@10:",
        reference_recall
    )

    print("E03 Recall@10:", e03_recall)

    print("Best Recall@10:", best_recall)

    print("Best configuration:", best_result)

    print(
        "Improvement over E01-E02:",
        round(
            (best_recall - reference_recall)
            * 100,
            4
        ),
        "percentage points"
    )

    print(
        "Improvement over E03:",
        round(
            (best_recall - e03_recall)
            * 100,
            4
        ),
        "percentage points"
    )

    print(
        "Five-fold diagnostic Recall@10:",
        round(cv_recall, 5)
    )

    print(
        "Five-fold improvement:",
        round(cv_improvement * 100, 4),
        "percentage points"
    )

    print(
        "Paired bootstrap 95% interval:",
        [
            round(float(lower) * 100, 4),
            round(float(upper) * 100, 4)
        ],
        "percentage points"
    )

    print(
        "CE weight percentiles:",
        np.round(
            summary["weight_percentiles"],
            4
        ).tolist()
    )

    print(
        "Runtime:",
        round(time.time() - start_time, 2),
        "seconds"
    )

    print("Output directory:", OUTPUT_DIR)

    print("\nE04 ADAPTIVE FUSION COMPLETED!")


if __name__ == "__main__":
    main()
