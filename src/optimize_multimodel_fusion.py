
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
    get_hits,
    summarize
)

from optimize_score_fusion import (
    normalize_matrix,
    sha256_file
)


ROOT = CHECKPOINT_DIR / "improvement_experiments"
CACHE = ROOT / "validation_cache"
RRF_DIR = ROOT / "E01_E02_rank_fusion"
SCORE_DIR = ROOT / "E03_score_fusion"
OUTPUT = ROOT / "E05_multimodel_fusion"

EXTRA_WEIGHTS = [
    0.025, 0.05, 0.10, 0.15, 0.20
]

EXTRA_SIGNALS = [
    "pure_lightgbm",
    "retrieval_rrf",
    "equal_extra"
]

NORMALIZATIONS = [
    "minmax",
    "rrf",
    "softmax"
]


def reconstruct(rankings, order):

    return [
        [ranking[int(j)] for j in row]
        + ranking[100:]
        for ranking, row in zip(
            rankings, order
        )
    ]


def rank_fusion_score(ce, k, weight):

    ce_ranks = calculate_ranks(ce)

    baseline_ranks = np.arange(
        1, ce.shape[1] + 1
    )

    return (
        weight / (k + ce_ranks)
        + (1 - weight)
        / (k + baseline_ranks)
    )


def reference_scores(
    ce,
    lgb,
    rrf_config,
    e03_config
):

    rrf = rank_fusion_score(
        ce,
        rrf_config["rrf_k"],
        rrf_config["cross_encoder_weight"]
    )

    if e03_config["method"] == "previous_rrf":

        return {
            "E01_E02": rrf,
            "E03": rrf
        }

    method = e03_config["method"]
    temperature = e03_config["temperature"]
    weight = e03_config["cross_encoder_weight"]
    mix = e03_config["score_mix_weight"]
    k = e03_config["rrf_k"]

    ce_values = normalize_matrix(
        ce, method, temperature, k
    )

    if method == "rrf":

        values = np.broadcast_to(
            1.0 / (
                k + np.arange(
                    1, ce.shape[1] + 1
                )
            ),
            ce.shape
        )

        lgb_values = normalize_matrix(
            values, "minmax"
        )

    else:

        lgb_values = normalize_matrix(
            lgb, method, temperature, k
        )

    raw_fusion = (
        weight * ce_values
        + (1 - weight) * lgb_values
    )

    score_component = normalize_matrix(
        raw_fusion, "minmax"
    )

    rank_component = normalize_matrix(
        rank_fusion_score(
            ce,
            k,
            e03_config["rank_ce_weight"]
        ),
        "minmax"
    )

    e03 = (
        mix * score_component
        + (1 - mix) * rank_component
    )

    return {
        "E01_E02": rrf,
        "E03": e03
    }


def extra_score(
    raw_lgb,
    retrieval,
    signal,
    normalization
):

    lgb = normalize_matrix(
        raw_lgb,
        normalization,
        temperature=1.0,
        rrf_k=15
    )

    rrf = normalize_matrix(
        retrieval,
        normalization,
        temperature=1.0,
        rrf_k=15
    )

    lgb = normalize_matrix(
        lgb, "minmax"
    )

    rrf = normalize_matrix(
        rrf, "minmax"
    )

    if signal == "pure_lightgbm":
        return lgb

    if signal == "retrieval_rrf":
        return rrf

    if signal == "equal_extra":
        return 0.5 * lgb + 0.5 * rrf

    raise ValueError(signal)


def apply_configuration(
    ce,
    lgb,
    raw_lgb,
    retrieval,
    config,
    rrf_config,
    e03_config
):

    references = reference_scores(
        ce,
        lgb,
        rrf_config,
        e03_config
    )

    base = references[config["base"]]

    weight = config["extra_weight"]

    if weight == 0:

        combined = base

    else:

        extra = extra_score(
            raw_lgb,
            retrieval,
            config["extra_signal"],
            config["normalization"]
        )

        combined = (
            (1 - weight)
            * normalize_matrix(base, "minmax")
            + weight * extra
        )

    return np.argsort(
        -combined,
        axis=1,
        kind="stable"
    )


def main():

    set_seed(SEED)

    start = time.time()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("===== E05 MULTI-MODEL FUSION =====")

    metadata = load_json(
        CACHE / "metadata.json"
    )

    assert metadata["complete"]
    assert not metadata["smoke_test"]

    ce_path = CACHE / "cross_encoder_scores.npy"

    assert sha256_file(ce_path) == (
        metadata["score_sha256"]
    )

    assert sha256_file(
        CHECKPOINT_DIR
        / "lightgbm_reranker"
        / "best_val_predictions.json"
    ) == metadata["baseline_sha256"]

    assert sha256_file(
        CHECKPOINT_DIR
        / "cross_encoder"
        / "best_model.pt"
    ) == metadata["model_sha256"]

    paths = {
        "ce": ce_path,
        "lgb": SCORE_DIR
        / "aligned_lightgbm_combined.npy",
        "raw_lgb": SCORE_DIR
        / "aligned_lightgbm_raw.npy",
        "retrieval": SCORE_DIR
        / "aligned_retrieval_rrf.npy"
    }

    arrays = {
        name: np.load(path)
        for name, path in paths.items()
    }

    for name, array in arrays.items():

        assert array.shape == (2000, 100)
        assert np.isfinite(array).all()

        print(name, array.shape)

    ce = arrays["ce"]
    lgb = arrays["lgb"]
    raw_lgb = arrays["raw_lgb"]
    retrieval = arrays["retrieval"]

    baseline = load_json(
        CACHE / "baseline_rankings.json"
    )

    truth = load_json(
        CACHE / "validation_ground_truth.json"
    )

    candidates = load_json(
        CACHE
        / "cross_encoder_scored_candidates.json"
    )

    query_ids = baseline["query_ids"]
    rankings = baseline["predictions"]
    targets = truth["item_ids"]

    assert query_ids == truth["query_ids"]
    assert query_ids == candidates["query_ids"]

    assert len(query_ids) == 2000
    assert len(set(query_ids)) == 2000
    assert len(rankings) == len(targets) == 2000
    assert len(candidates["predictions"]) == 2000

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

    target_positions = np.array([
        ranking[:100].index(target)
        if target in ranking[:100]
        else -1
        for ranking, target in zip(
            rankings, targets
        )
    ], dtype=np.int32)

    rrf_config = load_json(
        RRF_DIR / "best_configuration.json"
    )

    e03_config = load_json(
        SCORE_DIR / "best_configuration.json"
    )

    references = reference_scores(
        ce, lgb, rrf_config, e03_config
    )

    results = []
    hit_results = []

    # Reproduce both reference methods.

    for name, folder in [
        ("E01_E02", RRF_DIR),
        ("E03", SCORE_DIR)
    ]:

        order = np.argsort(
            -references[name],
            axis=1,
            kind="stable"
        )

        predictions = reconstruct(
            rankings, order
        )

        expected = align_predictions(
            load_json(
                folder
                / "best_val_predictions.json"
            ),
            query_ids
        )

        assert predictions == expected, (
            f"{name} ranking mismatch"
        )

        metrics = summarize(
            order, target_positions
        )

        print(
            f"{name}: EXACT MATCH | "
            f"R@10={metrics['Recall@10']:.4f}"
        )

        results.append({
            "base": name,
            "extra_signal": "none",
            "normalization": "none",
            "extra_weight": 0.0,
            "metrics": metrics
        })

        hit_results.append(
            get_hits(
                order,
                target_positions
            )
        )

    rrf_hits = hit_results[0]
    e03_hits = hit_results[1]

    rrf_recall = float(rrf_hits.mean())
    e03_recall = float(e03_hits.mean())

    # Precompute the additional signals.

    extras = {
        (signal, norm): extra_score(
            raw_lgb,
            retrieval,
            signal,
            norm
        )
        for signal in EXTRA_SIGNALS
        for norm in NORMALIZATIONS
    }

    # Evaluate a small, fixed search space.

    for base_name, base in references.items():

        normalized_base = normalize_matrix(
            base, "minmax"
        )

        for signal in EXTRA_SIGNALS:

            for norm in NORMALIZATIONS:

                extra = extras[(signal, norm)]

                for weight in EXTRA_WEIGHTS:

                    combined = (
                        (1 - weight)
                        * normalized_base
                        + weight * extra
                    )

                    order = np.argsort(
                        -combined,
                        axis=1,
                        kind="stable"
                    )

                    results.append({
                        "base": base_name,
                        "extra_signal": signal,
                        "normalization": norm,
                        "extra_weight": weight,
                        "metrics": summarize(
                            order,
                            target_positions
                        )
                    })

                    hit_results.append(
                        get_hits(
                            order,
                            target_positions
                        )
                    )

    assert len(results) == 92

    # Prefer simpler configurations
    # whenever validation scores tie.

    def selection_key(i):

        result = results[i]

        return (
            -result["metrics"]["Recall@10"],
            result["extra_weight"],
            result["base"] != "E01_E02",
            i
        )

    ranked_indices = sorted(
        range(len(results)),
        key=selection_key
    )

    best_index = ranked_indices[0]
    best = results[best_index]

    best_order = apply_configuration(
        ce,
        lgb,
        raw_lgb,
        retrieval,
        best,
        rrf_config,
        e03_config
    )

    best_hits = get_hits(
        best_order, target_positions
    )

    assert np.array_equal(
        best_hits,
        hit_results[best_index]
    )

    best_recall = float(best_hits.mean())

    assert np.isclose(
        best_recall,
        best["metrics"]["Recall@10"]
    )

    # Five-fold selection diagnostic.

    hit_matrix = np.asarray(
        hit_results, dtype=bool
    )

    rng = np.random.default_rng(SEED)

    folds = np.array_split(
        rng.permutation(len(query_ids)),
        5
    )

    fold_results = []

    for i, heldout in enumerate(folds):

        fit = np.concatenate([
            fold
            for j, fold in enumerate(folds)
            if j != i
        ])

        fit_recalls = hit_matrix[
            :, fit
        ].mean(axis=1)

        selected = min(
            range(len(results)),
            key=lambda j: (
                -fit_recalls[j],
                results[j]["extra_weight"],
                results[j]["base"] != "E01_E02",
                j
            )
        )

        recall = float(
            hit_matrix[
                selected, heldout
            ].mean()
        )

        fold_results.append({
            "fold": i + 1,
            "configuration": results[selected],
            "heldout_recall": recall,
            "rrf_recall": float(
                rrf_hits[heldout].mean()
            ),
            "e03_recall": float(
                e03_hits[heldout].mean()
            )
        })

    cv_recall = float(np.mean([
        f["heldout_recall"]
        for f in fold_results
    ]))

    # Paired bootstrap relative to E01-E02
    # and E03.

    def bootstrap_interval(reference_hits):

        difference = (
            best_hits.astype(np.float64)
            - reference_hits.astype(np.float64)
        )

        values = []

        for _ in range(2000):

            indices = rng.integers(
                0,
                len(query_ids),
                size=len(query_ids)
            )

            values.append(
                difference[indices].mean()
            )

        return np.quantile(
            values, [0.025, 0.975]
        ).tolist()

    ci_rrf = bootstrap_interval(rrf_hits)
    ci_e03 = bootstrap_interval(e03_hits)

    predictions = reconstruct(
        rankings, best_order
    )

    assert all(
        len(row) == 200
        and len(set(row)) == 200
        for row in predictions
    )

    ranked = [
        results[i]
        for i in ranked_indices
    ]

    summary = {
        "experiment": "E05_multimodel_fusion",
        "seed": SEED,
        "configuration_count": len(results),
        "validation_queries": len(query_ids),
        "input_sha256": {
            name: sha256_file(path)
            for name, path in paths.items()
        },
        "model_sha256": metadata["model_sha256"],
        "rrf_reference_configuration": rrf_config,
        "e03_reference_configuration": e03_config,
        "rrf_recall_at_10": rrf_recall,
        "e03_recall_at_10": e03_recall,
        "best": best,
        "improvement_over_rrf": (
            best_recall - rrf_recall
        ),
        "improvement_over_e03": (
            best_recall - e03_recall
        ),
        "five_fold_recall_at_10": cv_recall,
        "five_fold_improvement_over_rrf": (
            cv_recall - rrf_recall
        ),
        "five_fold_improvement_over_e03": (
            cv_recall - e03_recall
        ),
        "five_fold_diagnostic": fold_results,
        "bootstrap_ci_over_rrf": ci_rrf,
        "bootstrap_ci_over_e03": ci_e03,
        "uncertainty_note": (
            "Exploratory diagnostics on previously "
            "tuned validation data, not independent "
            "test performance estimates."
        ),
        "runtime_seconds": time.time() - start
    }

    save_json(
        OUTPUT / "best_configuration.json",
        best
    )

    save_json(
        OUTPUT / "all_results.json",
        ranked
    )

    save_json(
        OUTPUT / "best_val_predictions.json",
        {
            "query_ids": query_ids,
            "predictions": predictions
        }
    )

    save_json(
        OUTPUT / "summary.json",
        summary
    )

    print("\n===== TOP 10 CONFIGURATIONS =====")

    for i, result in enumerate(
        ranked[:10], start=1
    ):

        print(
            f"{i:2d}. "
            f"Base={result['base']} | "
            f"Extra={result['extra_signal']} | "
            f"Norm={result['normalization']} | "
            f"Weight={result['extra_weight']} | "
            f"R@10="
            f"{result['metrics']['Recall@10']:.4f}"
        )

    print("\n===== FINAL E05 SUMMARY =====")

    print("Configurations:", len(results))
    print("E01-E02 Recall@10:", rrf_recall)
    print("E03 Recall@10:", e03_recall)
    print("Best Recall@10:", best_recall)
    print("Best configuration:", best)

    print(
        "Improvement over E01-E02:",
        round((best_recall - rrf_recall) * 100, 4),
        "percentage points"
    )

    print(
        "Improvement over E03:",
        round((best_recall - e03_recall) * 100, 4),
        "percentage points"
    )

    print(
        "Five-fold diagnostic Recall@10:",
        round(cv_recall, 5)
    )

    print(
        "Five-fold improvement over RRF:",
        round((cv_recall - rrf_recall) * 100, 4),
        "percentage points"
    )

    print(
        "Bootstrap 95% CI over RRF:",
        [round(v * 100, 4) for v in ci_rrf],
        "percentage points"
    )

    print(
        "Bootstrap 95% CI over E03:",
        [round(v * 100, 4) for v in ci_e03],
        "percentage points"
    )

    print(
        "Runtime:",
        round(time.time() - start, 2),
        "seconds"
    )

    print("Output directory:", OUTPUT)

    print("\nE05 MULTI-MODEL FUSION COMPLETED!")


if __name__ == "__main__":
    main()
