
import hashlib
import time

import numpy as np

from config import SEED, CHECKPOINT_DIR, set_seed

from generate_training_candidates import (
    load_json,
    save_json,
    align_predictions
)


ROOT = (
    CHECKPOINT_DIR
    / "improvement_experiments"
)

CACHE_DIR = ROOT / "validation_cache"

OUTPUT_DIR = ROOT / "E01_E02_rank_fusion"

WEIGHTS = [
    i / 100
    for i in range(101)
]

RRF_VALUES = [
    1, 5, 10, 15, 20, 25,
    30, 40, 50, 60, 80, 100
]


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def calculate_ranks(scores):

    order = np.argsort(
        -scores,
        axis=1,
        kind="stable"
    )

    ranks = np.empty(
        order.shape,
        dtype=np.int32
    )

    np.put_along_axis(
        ranks,
        order,
        np.broadcast_to(
            np.arange(
                1,
                scores.shape[1] + 1
            ),
            scores.shape
        ),
        axis=1
    )

    return ranks


def fused_order(
    ce_ranks,
    baseline_ranks,
    weight,
    k
):

    combined = (
        weight / (k + ce_ranks)
        +
        (1.0 - weight)
        / (k + baseline_ranks)
    )

    return np.argsort(
        -combined,
        axis=1,
        kind="stable"
    )


def get_hits(
    order,
    target_positions,
    top_k=10
):

    return np.any(
        order[:, :top_k]
        == target_positions[:, None],
        axis=1
    )


def summarize(
    order,
    target_positions
):

    return {
        f"Recall@{k}": float(
            get_hits(
                order,
                target_positions,
                k
            ).mean()
        )
        for k in [1, 5, 10, 20, 50, 100]
    }


def main():

    set_seed(SEED)

    start_time = time.time()

    print("===== E01 / E02 RANK FUSION =====")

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

    # Verify the original model and rankings.

    model_path = (
        CHECKPOINT_DIR
        / "cross_encoder"
        / "best_model.pt"
    )

    baseline_path = (
        CHECKPOINT_DIR
        / "lightgbm_reranker"
        / "best_val_predictions.json"
    )

    assert sha256_file(model_path) == (
        metadata["model_sha256"]
    )

    assert sha256_file(baseline_path) == (
        metadata["baseline_sha256"]
    )

    scores = np.load(
        score_path,
        mmap_mode="r"
    )

    baseline = load_json(
        CACHE_DIR
        / "baseline_rankings.json"
    )

    truth = load_json(
        CACHE_DIR
        / "validation_ground_truth.json"
    )

    scored_candidates = load_json(
        CACHE_DIR
        / "cross_encoder_scored_candidates.json"
    )

    query_ids = baseline["query_ids"]

    rankings = baseline["predictions"]

    assert query_ids == truth["query_ids"]

    assert query_ids == (
        scored_candidates["query_ids"]
    )

    assert len(query_ids) == 2000

    assert len(set(query_ids)) == 2000

    assert scores.shape == (2000, 100)

    assert np.isfinite(scores).all()

    assert all(
        len(ranking) == 200
        for ranking in rankings
    )

    assert all(
        len(set(ranking)) == 200
        for ranking in rankings
    )

    assert all(
        ranking[:100] == candidates
        for ranking, candidates in zip(
            rankings,
            scored_candidates["predictions"]
        )
    )

    targets = truth["item_ids"]

    assert len(targets) == len(query_ids)

    # Find the true product's position.
    # -1 means absent from the top 100.

    target_positions = np.array([
        ranking[:100].index(target)
        if target in ranking[:100]
        else -1
        for ranking, target in zip(
            rankings,
            targets
        )
    ], dtype=np.int32)

    ce_ranks = calculate_ranks(scores)

    baseline_ranks = np.arange(
        1, 101,
        dtype=np.int32
    )

    # ==============================
    # Reproduce E00
    # ==============================

    baseline_weight = float(
        metadata["cross_encoder_weight"]
    )

    baseline_k = int(
        metadata["rrf_k"]
    )

    baseline_order = fused_order(
        ce_ranks,
        baseline_ranks,
        baseline_weight,
        baseline_k
    )

    baseline_hits = get_hits(
        baseline_order,
        target_positions
    )

    baseline_recall = float(
        baseline_hits.mean()
    )

    assert np.isclose(
        baseline_recall,
        metadata["reproduced_metrics"][
            "Recall@10"
        ]
    )

    reference = align_predictions(
        load_json(
            CACHE_DIR
            / "reproduced_predictions.json"
        ),
        query_ids
    )

    reconstructed = [
        [
            ranking[int(j)]
            for j in order
        ] + ranking[100:]
        for ranking, order in zip(
            rankings,
            baseline_order
        )
    ]

    assert reconstructed == reference

    del reconstructed

    print(
        "E00 reproducibility: EXACT MATCH"
    )

    print(
        "E00 Recall@10:",
        baseline_recall
    )

    # ==============================
    # Parameter grid search
    # ==============================

    results = []

    configurations = []

    all_hits = []

    baseline_rrf = {
        k: 1.0 / (k + baseline_ranks)
        for k in RRF_VALUES
    }

    ce_rrf = {
        k: 1.0 / (k + ce_ranks)
        for k in RRF_VALUES
    }

    for k in RRF_VALUES:

        best_at_k = None

        for weight in WEIGHTS:

            combined = (
                weight * ce_rrf[k]
                +
                (1.0 - weight)
                * baseline_rrf[k]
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

            metrics = summarize(
                order,
                target_positions
            )

            result = {
                "rrf_k": k,
                "cross_encoder_weight": weight,
                "baseline_weight": round(
                    1.0 - weight,
                    2
                ),
                "metrics": metrics,
                "improvement": (
                    metrics["Recall@10"]
                    - baseline_recall
                )
            }

            results.append(result)

            configurations.append(
                (k, weight)
            )

            all_hits.append(hits)

            if (
                best_at_k is None
                or metrics["Recall@10"]
                > best_at_k["metrics"][
                    "Recall@10"
                ]
            ):

                best_at_k = result

        print(
            f"k={k:3d} | "
            f"Best CE weight="
            f"{best_at_k['cross_encoder_weight']:.2f}"
            f" | R@10="
            f"{best_at_k['metrics']['Recall@10']:.4f}"
        )

    assert len(results) == 1212

    # Deterministic tie-breaking:
    # prefer settings closer to E00.

    ranked = sorted(
        results,
        key=lambda r: (
            -r["metrics"]["Recall@10"],
            abs(
                r["rrf_k"] - baseline_k
            ),
            abs(
                r["cross_encoder_weight"]
                - baseline_weight
            ),
            r["rrf_k"],
            r["cross_encoder_weight"]
        )
    )

    best = ranked[0]

    best_order = fused_order(
        ce_ranks,
        baseline_ranks,
        best["cross_encoder_weight"],
        best["rrf_k"]
    )

    best_hits = get_hits(
        best_order,
        target_positions
    )

    assert np.isclose(
        best_hits.mean(),
        best["metrics"]["Recall@10"]
    )

    # ==============================
    # Five-fold selection diagnostic
    # ==============================

    hit_matrix = np.asarray(
        all_hits,
        dtype=bool
    )

    rng = np.random.default_rng(SEED)

    folds = np.array_split(
        rng.permutation(len(query_ids)),
        5
    )

    fold_results = []

    for fold_index, heldout in enumerate(folds):

        fit_indices = np.concatenate([
            fold
            for i, fold in enumerate(folds)
            if i != fold_index
        ])

        fit_recalls = hit_matrix[
            :, fit_indices
        ].mean(axis=1)

        selected = min(
            range(len(configurations)),
            key=lambda i: (
                -fit_recalls[i],
                abs(
                    configurations[i][0]
                    - baseline_k
                ),
                abs(
                    configurations[i][1]
                    - baseline_weight
                ),
                configurations[i][0],
                configurations[i][1]
            )
        )

        k, weight = configurations[
            selected
        ]

        fold_recall = float(
            hit_matrix[
                selected, heldout
            ].mean()
        )

        fold_baseline = float(
            baseline_hits[heldout].mean()
        )

        fold_results.append({
            "fold": fold_index + 1,
            "rrf_k": k,
            "cross_encoder_weight": weight,
            "heldout_recall_at_10": fold_recall,
            "baseline_recall_at_10": fold_baseline,
            "improvement": (
                fold_recall - fold_baseline
            )
        })

    cv_recall = float(np.mean([
        r["heldout_recall_at_10"]
        for r in fold_results
    ]))

    cv_improvement = float(np.mean([
        r["improvement"]
        for r in fold_results
    ]))

    # ==============================
    # Paired bootstrap diagnostic
    # ==============================

    differences = (
        best_hits.astype(np.float64)
        - baseline_hits.astype(np.float64)
    )

    bootstrap = np.empty(
        2000,
        dtype=np.float64
    )

    for i in range(len(bootstrap)):

        indices = rng.integers(
            0,
            len(differences),
            size=len(differences)
        )

        bootstrap[i] = (
            differences[indices].mean()
        )

    lower, upper = np.quantile(
        bootstrap,
        [0.025, 0.975]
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

    save_json(
        OUTPUT_DIR / "best_val_predictions.json",
        {
            "query_ids": query_ids,
            "predictions": best_predictions
        }
    )

    save_json(
        OUTPUT_DIR / "all_results.json",
        ranked
    )

    summary = {
        "experiment": "E01_E02_rank_fusion",
        "seed": SEED,
        "configuration_count": len(results),
        "validation_query_count": len(query_ids),
        "model_sha256": metadata["model_sha256"],
        "score_sha256": metadata["score_sha256"],
        "baseline_recall_at_10": baseline_recall,
        "baseline_rrf_k": baseline_k,
        "baseline_ce_weight": baseline_weight,
        "best": best,
        "top_20": ranked[:20],
        "five_fold_diagnostic": fold_results,
        "five_fold_recall_at_10": cv_recall,
        "five_fold_improvement": cv_improvement,
        "paired_bootstrap_95_ci": [
            float(lower),
            float(upper)
        ],
        "uncertainty_note": (
            "Bootstrap interval is exploratory "
            "and does not correct for parameter "
            "selection on the same validation set."
        ),
        "runtime_seconds": (
            time.time() - start_time
        )
    }

    save_json(
        OUTPUT_DIR / "best_configuration.json",
        best
    )

    save_json(
        OUTPUT_DIR / "summary.json",
        summary
    )

    print("\n===== TOP 10 CONFIGURATIONS =====")

    for rank, result in enumerate(
        ranked[:10],
        start=1
    ):

        print(
            f"{rank:2d}. "
            f"k={result['rrf_k']:3d} | "
            f"CE={result['cross_encoder_weight']:.2f} "
            f"| R@10="
            f"{result['metrics']['Recall@10']:.4f}"
        )

    print("\n===== FINAL EXPERIMENT SUMMARY =====")

    print("Configurations:", len(results))

    print(
        "Baseline Recall@10:",
        baseline_recall
    )

    print(
        "Best Recall@10:",
        best["metrics"]["Recall@10"]
    )

    print("Best RRF k:", best["rrf_k"])

    print(
        "Best CE weight:",
        best["cross_encoder_weight"]
    )

    print(
        "Improvement:",
        round(
            best["improvement"] * 100,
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
        round(
            time.time() - start_time,
            2
        ),
        "seconds"
    )

    print("Output directory:", OUTPUT_DIR)

    print(
        "\nRANK FUSION OPTIMIZATION COMPLETED!"
    )


if __name__ == "__main__":
    main()
