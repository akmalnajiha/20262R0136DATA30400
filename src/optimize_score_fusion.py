
import time
import hashlib
import numpy as np

from config import SEED, CHECKPOINT_DIR, set_seed

from generate_training_candidates import (
    load_json,
    save_json,
    align_predictions
)

from train_reranker import normalize_scores

from optimize_rank_fusion import (
    calculate_ranks,
    fused_order,
    get_hits,
    summarize
)


ROOT = CHECKPOINT_DIR / "improvement_experiments"

CACHE_DIR = ROOT / "validation_cache"

PREVIOUS_DIR = ROOT / "E01_E02_rank_fusion"

OUTPUT_DIR = ROOT / "E03_score_fusion"

FEATURE_DIR = (
    CHECKPOINT_DIR
    / "reranker_features"
    / "validation"
)

LIGHTGBM_DIR = (
    CHECKPOINT_DIR
    / "lightgbm_reranker"
)

WEIGHTS = [
    i / 100
    for i in range(0, 101, 2)
]

NORMALIZATIONS = [
    "minmax",
    "zscore",
    "softmax",
    "sigmoid",
    "rrf"
]

TEMPERATURES = [0.5, 1.0, 2.0]

MIX_WEIGHTS = [0.25, 0.5, 0.75, 1.0]


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_matrix(
    scores,
    method,
    temperature=1.0,
    rrf_k=15
):

    scores = np.asarray(
        scores,
        dtype=np.float64
    )

    if method == "minmax":

        minimum = scores.min(
            axis=1,
            keepdims=True
        )

        maximum = scores.max(
            axis=1,
            keepdims=True
        )

        return (
            scores - minimum
        ) / np.maximum(
            maximum - minimum,
            1e-8
        )

    if method == "rrf":

        ranks = calculate_ranks(scores)

        values = 1.0 / (
            rrf_k + ranks
        )

        return normalize_matrix(
            values,
            "minmax"
        )

    mean = scores.mean(
        axis=1,
        keepdims=True
    )

    std = scores.std(
        axis=1,
        keepdims=True
    )

    standardized = (
        scores - mean
    ) / np.maximum(std, 1e-8)

    if method == "zscore":

        return standardized

    if method == "sigmoid":

        values = np.clip(
            standardized / temperature,
            -40,
            40
        )

        return 1.0 / (
            1.0 + np.exp(-values)
        )

    if method == "softmax":

        values = (
            standardized / temperature
        )

        values -= values.max(
            axis=1,
            keepdims=True
        )

        exp_values = np.exp(values)

        return exp_values / (
            exp_values.sum(
                axis=1,
                keepdims=True
            )
        )

    raise ValueError(
        f"Unknown normalization: {method}"
    )


def load_aligned_lightgbm_scores(
    query_ids,
    baseline_rankings
):

    metadata = load_json(
        FEATURE_DIR / "metadata.json"
    )

    config = load_json(
        LIGHTGBM_DIR
        / "best_configuration.json"
    )

    assert metadata["complete"]

    feature_query_ids = metadata[
        "query_ids"
    ]

    assert len(set(feature_query_ids)) == len(
        feature_query_ids
    )

    assert set(feature_query_ids) == set(
        query_ids
    )

    catalog_ids = load_json(
        FEATURE_DIR.parent
        / "catalog_ids.json"
    )

    assert len(set(catalog_ids)) == len(
        catalog_ids
    )

    X = np.load(
        FEATURE_DIR / "features.npy",
        mmap_mode="r"
    )

    product_indices = np.load(
        FEATURE_DIR / "product_indices.npy",
        mmap_mode="r"
    )

    groups = np.load(
        FEATURE_DIR / "groups.npy"
    )

    offsets = np.concatenate([
        [0],
        np.cumsum(
            groups,
            dtype=np.int64
        )
    ])

    raw_scores = np.load(
        LIGHTGBM_DIR
        / (
            config["configuration"]
            + "_val_scores.npy"
        )
    ).reshape(-1)

    assert len(raw_scores) == len(X)
    assert len(X) == len(product_indices)
    assert offsets[-1] == len(X)
    assert len(groups) == len(feature_query_ids)
    assert np.isfinite(raw_scores).all()

    assert product_indices.min() >= 0

    assert product_indices.max() < len(
        catalog_ids
    )

    rrf_column = metadata[
        "feature_names"
    ].index("rrf_score")

    rrf_scores = np.asarray(
        X[:, rrf_column],
        dtype=np.float32
    )

    normalized_lgb = normalize_scores(
        raw_scores,
        offsets
    )

    normalized_rrf = normalize_scores(
        rrf_scores,
        offsets
    )

    combined_scores = (
        config["lightgbm_weight"]
        * normalized_lgb
        +
        config["rrf_weight"]
        * normalized_rrf
    )

    assert np.isfinite(
        combined_scores
    ).all()

    query_index = {
        qid: i
        for i, qid in enumerate(
            feature_query_ids
        )
    }

    aligned_combined = np.empty(
        (len(query_ids), 100),
        dtype=np.float32
    )

    aligned_raw = np.empty_like(
        aligned_combined
    )

    aligned_rrf = np.empty_like(
        aligned_combined
    )

    catalog_array = np.asarray(
        catalog_ids
    )

    exact_matches = 0

    for row, (qid, ranking) in enumerate(
        zip(query_ids, baseline_rankings)
    ):

        group_index = query_index[qid]

        start = offsets[group_index]

        end = offsets[group_index + 1]

        item_ids = catalog_array[
            product_indices[start:end]
        ]

        assert len(set(item_ids)) == len(
            item_ids
        )

        local_scores = combined_scores[
            start:end
        ]

        reconstructed_order = np.argsort(
            -local_scores,
            kind="stable"
        )

        reconstructed_ranking = (
            item_ids[
                reconstructed_order[:200]
            ].tolist()
        )

        if reconstructed_ranking == ranking:

            exact_matches += 1

        lookup = {
            item_id: index
            for index, item_id in enumerate(
                item_ids
            )
        }

        positions = np.array([
            lookup[item_id]
            for item_id in ranking[:100]
        ])

        global_positions = (
            start + positions
        )

        aligned_combined[row] = (
            combined_scores[global_positions]
        )

        aligned_raw[row] = (
            raw_scores[global_positions]
        )

        aligned_rrf[row] = (
            rrf_scores[global_positions]
        )

    print(
        "LightGBM reconstructed rankings:",
        f"{exact_matches}/{len(query_ids)}"
    )

    if exact_matches != len(query_ids):

        raise RuntimeError(
            "LightGBM score reconstruction "
            "does not match the original rankings. "
            "Check the cached score semantics "
            "and feature alignment."
        )

    return {
        "combined": aligned_combined,
        "raw": aligned_raw,
        "retrieval_rrf": aligned_rrf
    }


def main():

    set_seed(SEED)

    start_time = time.time()

    print("===== E03 SCORE FUSION =====")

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
        LIGHTGBM_DIR
        / "best_val_predictions.json"
    ) == metadata["baseline_sha256"]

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

    assert query_ids == candidates["query_ids"]

    assert len(query_ids) == len(targets)

    assert len(set(query_ids)) == len(query_ids)

    assert len(rankings) == len(query_ids)

    assert len(candidates["predictions"]) == len(
        query_ids
    )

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

    ce_scores = np.load(
        score_path,
        mmap_mode="r"
    )

    assert ce_scores.shape == (
        len(query_ids),
        100
    )

    assert np.isfinite(ce_scores).all()

    target_positions = np.array([
        ranking[:100].index(target)
        if target in ranking[:100]
        else -1
        for ranking, target in zip(
            rankings,
            targets
        )
    ], dtype=np.int32)

    # ==============================
    # Align LightGBM scores
    # ==============================

    lightgbm_scores = (
        load_aligned_lightgbm_scores(
            query_ids,
            rankings
        )
    )

    lgb_scores = lightgbm_scores[
        "combined"
    ]

    print(
        "Cross-encoder score shape:",
        ce_scores.shape
    )

    print(
        "Aligned LightGBM score shape:",
        lgb_scores.shape
    )

    # ==============================
    # Reproduce E00 and E01-E02
    # ==============================

    ce_ranks = calculate_ranks(
        ce_scores
    )

    baseline_ranks = np.arange(
        1, 101,
        dtype=np.int32
    )

    e00_order = fused_order(
        ce_ranks,
        baseline_ranks,
        metadata["cross_encoder_weight"],
        metadata["rrf_k"]
    )

    e00_hits = get_hits(
        e00_order,
        target_positions
    )

    e00_recall = float(
        e00_hits.mean()
    )

    assert np.isclose(
        e00_recall,
        metadata["reproduced_metrics"][
            "Recall@10"
        ]
    )

    previous_config = load_json(
        PREVIOUS_DIR
        / "best_configuration.json"
    )

    previous_k = previous_config[
        "rrf_k"
    ]

    previous_weight = previous_config[
        "cross_encoder_weight"
    ]

    previous_order = fused_order(
        ce_ranks,
        baseline_ranks,
        previous_weight,
        previous_k
    )

    previous_hits = get_hits(
        previous_order,
        target_positions
    )

    previous_recall = float(
        previous_hits.mean()
    )

    assert np.isclose(
        previous_recall,
        previous_config["metrics"][
            "Recall@10"
        ]
    )

    reference = align_predictions(
        load_json(
            PREVIOUS_DIR
            / "best_val_predictions.json"
        ),
        query_ids
    )

    previous_predictions = [
        [
            ranking[int(j)]
            for j in order
        ] + ranking[100:]
        for ranking, order in zip(
            rankings,
            previous_order
        )
    ]

    assert previous_predictions == reference

    print("E00 Recall@10:", e00_recall)

    print(
        "E01-E02 Recall@10:",
        previous_recall
    )

    print("Previous ranking: EXACT MATCH")

    # ==============================
    # Prepare normalized scores
    # ==============================

    ce_normalized = {}

    lgb_normalized = {}

    settings = []

    for method in NORMALIZATIONS:

        temperatures = (
            TEMPERATURES
            if method in [
                "softmax",
                "sigmoid"
            ]
            else [1.0]
        )

        for temperature in temperatures:

            key = (method, temperature)

            settings.append(key)

            ce_normalized[key] = (
                normalize_matrix(
                    ce_scores,
                    method,
                    temperature,
                    previous_k
                )
            )

            if method == "rrf":

                # Preserve the exact saved
                # LightGBM baseline rank order.

                values = np.broadcast_to(
                    1.0 / (
                        previous_k
                        + baseline_ranks
                    ),
                    ce_scores.shape
                )

                lgb_normalized[key] = (
                    normalize_matrix(
                        values,
                        "minmax"
                    )
                )

            else:

                lgb_normalized[key] = (
                    normalize_matrix(
                        lgb_scores,
                        method,
                        temperature,
                        previous_k
                    )
                )

    rank_fusion = (
        previous_weight
        / (previous_k + ce_ranks)
        +
        (1.0 - previous_weight)
        / (previous_k + baseline_ranks)
    )

    normalized_rank_fusion = (
        normalize_matrix(
            rank_fusion,
            "minmax"
        )
    )

    # ==============================
    # Register reference experiment
    # ==============================

    results = [{
        "method": "previous_rrf",
        "rrf_k": previous_k,
        "cross_encoder_weight": previous_weight,
        "baseline_weight": (
            1.0 - previous_weight
        ),
        "score_mix_weight": 0.0,
        "metrics": summarize(
            previous_order,
            target_positions
        )
    }]

    hit_results = [
        previous_hits
    ]

    best_result = results[0]

    best_order = previous_order.copy()

    # ==============================
    # Search score-fusion methods
    # ==============================

    for method, temperature in settings:

        key = (method, temperature)

        ce_values = ce_normalized[key]

        lgb_values = lgb_normalized[key]

        best_method_recall = -1.0

        for weight in WEIGHTS:

            raw_fusion = (
                weight * ce_values
                +
                (1.0 - weight)
                * lgb_values
            )

            normalized_score_fusion = (
                normalize_matrix(
                    raw_fusion,
                    "minmax"
                )
            )

            for mix_weight in MIX_WEIGHTS:

                combined = (
                    mix_weight
                    * normalized_score_fusion
                    +
                    (1.0 - mix_weight)
                    * normalized_rank_fusion
                )

                order = np.argsort(
                    -combined,
                    axis=1,
                    kind="stable"
                )

                hits = get_hits(
                    order,
                    target_positions
                )

                recall = float(
                    hits.mean()
                )

                result = {
                    "method": method,
                    "temperature": temperature,
                    "rrf_k": previous_k,
                    "rank_ce_weight": previous_weight,
                    "cross_encoder_weight": weight,
                    "baseline_weight": (
                        1.0 - weight
                    ),
                    "score_mix_weight": mix_weight,
                    "lightgbm_score_type": (
                        "combined"
                    ),
                    "metrics": summarize(
                        order,
                        target_positions
                    )
                }

                results.append(result)

                hit_results.append(hits)

                if recall > best_method_recall:

                    best_method_recall = recall

                if recall > best_result[
                    "metrics"
                ]["Recall@10"]:

                    best_result = result

                    best_order = order.copy()

        print(
            f"{method:8s} | "
            f"T={temperature:.1f} | "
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

        # Prefer the previous RRF model
        # when validation scores tie.

        selected = int(
            np.argmax(fit_recalls)
        )

        heldout_recall = float(
            hit_matrix[
                selected,
                heldout
            ].mean()
        )

        reference_recall = float(
            previous_hits[
                heldout
            ].mean()
        )

        fold_results.append({
            "fold": i + 1,
            "configuration": results[
                selected
            ],
            "heldout_recall": heldout_recall,
            "reference_recall": reference_recall,
            "improvement": (
                heldout_recall
                - reference_recall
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
        - previous_hits.astype(np.float64)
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
    # Save all results
    # ==============================

    ranked = sorted(
        results,
        key=lambda result: (
            -result["metrics"]["Recall@10"]
        )
    )

    best_predictions = [
        [
            ranking[int(j)]
            for j in order
        ] + ranking[100:]
        for ranking, order in zip(
            rankings,
            best_order
        )
    ]

    assert all(
        len(ranking) == 200
        and len(set(ranking)) == 200
        for ranking in best_predictions
    )

    best_recall = best_result[
        "metrics"
    ]["Recall@10"]

    assert np.isclose(
        best_hits.mean(),
        best_recall
    )

    np.save(
        OUTPUT_DIR
        / "aligned_lightgbm_combined.npy",
        lgb_scores
    )

    np.save(
        OUTPUT_DIR
        / "aligned_lightgbm_raw.npy",
        lightgbm_scores["raw"]
    )

    np.save(
        OUTPUT_DIR
        / "aligned_retrieval_rrf.npy",
        lightgbm_scores[
            "retrieval_rrf"
        ]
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
        / "all_results.json",
        ranked
    )

    save_json(
        OUTPUT_DIR
        / "best_configuration.json",
        best_result
    )

    summary = {
        "experiment": "E03_score_fusion",
        "seed": SEED,
        "validation_queries": len(query_ids),
        "configuration_count": len(results),
        "model_sha256": metadata[
            "model_sha256"
        ],
        "score_sha256": metadata[
            "score_sha256"
        ],
        "e00_recall_at_10": e00_recall,
        "previous_recall_at_10": previous_recall,
        "best": best_result,
        "improvement_over_e00": (
            best_recall - e00_recall
        ),
        "improvement_over_previous": (
            best_recall - previous_recall
        ),
        "five_fold_recall_at_10": cv_recall,
        "five_fold_improvement": cv_improvement,
        "five_fold_diagnostic": fold_results,
        "paired_bootstrap_95_ci": [
            float(lower),
            float(upper)
        ],
        "uncertainty_note": (
            "Exploratory diagnostics using "
            "previously tuned validation data. "
            "Not an independent test estimate."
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
            f"{result['method']:12s} | "
            f"CE="
            f"{result['cross_encoder_weight']:.2f} "
            f"| Mix="
            f"{result['score_mix_weight']:.2f} "
            f"| R@10="
            f"{result['metrics']['Recall@10']:.4f}"
        )

    print("\n===== FINAL E03 SUMMARY =====")

    print("Configurations:", len(results))

    print("E00 Recall@10:", e00_recall)

    print(
        "Previous best Recall@10:",
        previous_recall
    )

    print("Best Recall@10:", best_recall)

    print("Best configuration:", best_result)

    print(
        "Improvement over E00:",
        round(
            (best_recall - e00_recall) * 100,
            4
        ),
        "percentage points"
    )

    print(
        "Improvement over E01-E02:",
        round(
            (best_recall - previous_recall) * 100,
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
        "Runtime:",
        round(time.time() - start_time, 2),
        "seconds"
    )

    print("Output directory:", OUTPUT_DIR)

    print("\nE03 SCORE FUSION COMPLETED!")


if __name__ == "__main__":
    main()

