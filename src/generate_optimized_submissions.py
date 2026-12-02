
import argparse
import csv
import time
import numpy as np

from config import (
    SEED,
    CHECKPOINT_DIR,
    set_seed
)

from generate_training_candidates import (
    load_json,
    save_json,
    align_predictions
)

from optimize_rank_fusion import (
    calculate_ranks,
    fused_order
)

from optimize_score_fusion import (
    sha256_file
)

from optimize_multimodel_fusion import (
    reference_scores
)

from pathlib import Path


ROOT = (
    CHECKPOINT_DIR
    / "improvement_experiments"
)

TEST_DIR = (
    CHECKPOINT_DIR
    / "test_reranking"
)

FEATURE_DIR = (
    CHECKPOINT_DIR
    / "test_features"
)

RRF_DIR = ROOT / "E01_E02_rank_fusion"

SCORE_DIR = ROOT / "E03_score_fusion"

PROJECT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_DIR
    / "submissions"
    / "optimized"
)


def align_lightgbm_scores(
    query_ids,
    rankings
):

    metadata = load_json(
        FEATURE_DIR / "metadata.json"
    )

    assert metadata["complete"]

    feature_query_ids = metadata["query_ids"]

    assert len(set(feature_query_ids)) == len(
        feature_query_ids
    )

    assert set(feature_query_ids) == set(
        query_ids
    )

    catalog_ids = load_json(
        FEATURE_DIR / "catalog_ids.json"
    )

    assert len(catalog_ids) == 50000
    assert len(set(catalog_ids)) == 50000

    catalog_array = np.asarray(
        catalog_ids
    )

    groups = np.load(
        FEATURE_DIR / "groups.npy"
    )

    product_indices = np.load(
        FEATURE_DIR / "product_indices.npy",
        mmap_mode="r"
    )

    combined_scores = np.load(
        TEST_DIR
        / "lightgbm_combined_scores.npy",
        mmap_mode="r"
    )

    offsets = np.concatenate([
        [0],
        np.cumsum(
            groups,
            dtype=np.int64
        )
    ])

    assert len(groups) == len(
        feature_query_ids
    )

    assert offsets[-1] == len(
        combined_scores
    )

    assert len(product_indices) == len(
        combined_scores
    )

    assert np.isfinite(
        combined_scores
    ).all()

    assert product_indices.min() >= 0

    assert product_indices.max() < len(
        catalog_ids
    )

    query_index = {
        qid: i
        for i, qid in enumerate(
            feature_query_ids
        )
    }

    aligned = np.empty(
        (len(query_ids), 100),
        dtype=np.float32
    )

    exact_matches = 0

    for row, (qid, ranking) in enumerate(
        zip(query_ids, rankings)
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

        order = np.argsort(
            -local_scores,
            kind="stable"
        )

        reconstructed = item_ids[
            order[:200]
        ].tolist()

        if reconstructed == ranking:

            exact_matches += 1

        lookup = {
            item_id: i
            for i, item_id in enumerate(
                item_ids
            )
        }

        positions = np.array([
            lookup[item_id]
            for item_id in ranking[:100]
        ])

        aligned[row] = local_scores[
            positions
        ]

    print(
        "LightGBM ranking matches:",
        f"{exact_matches}/{len(query_ids)}"
    )

    assert exact_matches == len(
        query_ids
    ), "LightGBM alignment mismatch"

    assert np.isfinite(aligned).all()

    return aligned, catalog_ids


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


def validate_rankings(
    query_ids,
    predictions,
    catalog_ids
):

    valid_ids = set(catalog_ids)

    assert len(predictions) == len(
        query_ids
    )

    assert len(set(query_ids)) == len(
        query_ids
    )

    for ranking in predictions:

        assert len(ranking) == 200

        assert len(set(ranking)) == 200

        assert all(
            item_id in valid_ids
            for item_id in ranking
        )


def write_submission(
    path,
    query_ids,
    predictions,
    catalog_ids,
    header
):

    validate_rankings(
        query_ids,
        predictions,
        catalog_ids
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        ".tmp"
    )

    with open(
        temporary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(header)

        for qid, ranking in zip(
            query_ids,
            predictions
        ):

            writer.writerow([
                qid,
                *ranking[:10]
            ])

    # Validate the actual CSV file.

    valid_ids = {
        str(item_id)
        for item_id in catalog_ids
    }

    with open(
        temporary_path,
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.reader(f)

        assert next(reader) == header

        rows = list(reader)

    assert len(rows) == len(query_ids)

    for i, row in enumerate(rows):

        assert len(row) == 11

        assert row[0] == str(
            query_ids[i]
        )

        assert len(set(row[1:])) == 10

        assert all(
            item_id in valid_ids
            for item_id in row[1:]
        )

        assert row[1:] == [
            str(item_id)
            for item_id in predictions[i][:10]
        ]

    temporary_path.replace(path)

    checksum = sha256_file(path)

    print("Saved:", path)
    print("Rows:", len(rows))
    print("Columns:", len(header))
    print("SHA256:", checksum)

    return checksum


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--student-id",
        required=True
    )

    args = parser.parse_args()

    if not args.student_id.isdigit():

        raise ValueError(
            "Student ID must contain only digits."
        )

    set_seed(SEED)

    start_time = time.time()

    print(
        "===== OPTIMIZED TEST SUBMISSIONS ====="
    )

    filename = (
        f"{args.student_id}_final.csv"
    )

    original_csv = (
        PROJECT_DIR
        / "submissions"
        / filename
    )

    assert original_csv.exists()

    original_checksum = sha256_file(
        original_csv
    )

    # ==============================
    # Load cached test scores
    # ==============================

    baseline = load_json(
        TEST_DIR
        / "test_lightgbm_candidates.json"
    )

    scored = load_json(
        TEST_DIR
        / "cross_encoder_scored_candidates.json"
    )

    query_ids = baseline["query_ids"]

    rankings = baseline["predictions"]

    ce_scores = np.load(
        TEST_DIR
        / "cross_encoder_scores.npy",
        mmap_mode="r"
    )

    assert len(query_ids) == 19858

    assert len(rankings) == len(
        query_ids
    )

    assert len(set(query_ids)) == len(
        query_ids
    )

    assert query_ids == scored[
        "query_ids"
    ]

    assert len(scored["predictions"]) == len(
        query_ids
    )

    assert ce_scores.shape == (
        19858, 100
    )

    assert np.isfinite(
        ce_scores
    ).all()

    assert all(
        ranking[:100] == candidates
        for ranking, candidates in zip(
            rankings,
            scored["predictions"]
        )
    )

    print(
        "Cross-encoder candidate alignment: MATCH"
    )

    print("Test queries:", len(query_ids))

    print(
        "Cross-encoder scores:",
        ce_scores.shape
    )

    # ==============================
    # Align LightGBM scores
    # ==============================

    lgb_scores, catalog_ids = (
        align_lightgbm_scores(
            query_ids,
            rankings
        )
    )

    validate_rankings(
        query_ids,
        rankings,
        catalog_ids
    )

    print(
        "Aligned LightGBM scores:",
        lgb_scores.shape
    )

    # ==============================
    # Reproduce E00
    # ==============================

    e00_config = load_json(
        TEST_DIR
        / "cross_encoder_configuration.json"
    )

    cache_metadata = load_json(
        ROOT
        / "validation_cache"
        / "metadata.json"
    )

    assert sha256_file(
        CHECKPOINT_DIR
        / "cross_encoder"
        / "best_model.pt"
    ) == cache_metadata["model_sha256"]

    assert e00_config["epoch"] == (
        cache_metadata["model_epoch"]
    )

    assert e00_config["cross_encoder_weight"] == (
        cache_metadata["cross_encoder_weight"]
    )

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
        e00_config[
            "cross_encoder_weight"
        ],
        cache_metadata["rrf_k"]
    )

    e00_predictions = (
        reconstruct_predictions(
            rankings,
            e00_order
        )
    )

    reference = align_predictions(
        load_json(
            TEST_DIR
            / "test_final_candidates.json"
        ),
        query_ids
    )

    matches = sum(
        current == expected
        for current, expected in zip(
            e00_predictions,
            reference
        )
    )

    print(
        "E00 test ranking matches:",
        f"{matches}/{len(query_ids)}"
    )

    assert e00_predictions == reference

    # Verify E00 against original CSV.

    with open(
        original_csv,
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.reader(f)

        header = next(reader)

        assert header == [
            "query_id",
            *[
                f"item_id_{i}"
                for i in range(1, 11)
            ]
        ]

        original_rows = list(reader)

    assert len(original_rows) == len(
        query_ids
    )

    for i, row in enumerate(
        original_rows
    ):

        expected_row = [
            str(query_ids[i]),
            *[
                str(item_id)
                for item_id in
                e00_predictions[i][:10]
            ]
        ]

        assert row == expected_row

    print(
        "Original E00 CSV: EXACT MATCH"
    )

    del original_rows
    del reference

    # ==============================
    # Load optimized configurations
    # ==============================

    rrf_config = load_json(
        RRF_DIR
        / "best_configuration.json"
    )

    e03_config = load_json(
        SCORE_DIR
        / "best_configuration.json"
    )

    # Reuse the exact fusion functions
    # verified during E05.

    optimized_scores = reference_scores(
        ce_scores,
        lgb_scores,
        rrf_config,
        e03_config
    )

    configs = {
        "E01_E02": rrf_config,
        "E03": e03_config
    }

    results = []

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        OUTPUT_DIR
        / "aligned_test_lightgbm_scores.npy",
        lgb_scores
    )

    # ==============================
    # Generate new submissions
    # ==============================

    for name, scores in (
        optimized_scores.items()
    ):

        print(f"\n===== {name} =====")

        assert scores.shape == (
            len(query_ids),
            100
        )

        assert np.isfinite(
            scores
        ).all()

        order = np.argsort(
            -scores,
            axis=1,
            kind="stable"
        )

        predictions = (
            reconstruct_predictions(
                rankings,
                order
            )
        )

        changed_rankings = sum(
            new[:10] != old[:10]
            for new, old in zip(
                predictions,
                e00_predictions
            )
        )

        changed_sets = sum(
            set(new[:10]) != set(old[:10])
            for new, old in zip(
                predictions,
                e00_predictions
            )
        )

        output_path = (
            OUTPUT_DIR
            / name
            / filename
        )

        checksum = write_submission(
            output_path,
            query_ids,
            predictions,
            catalog_ids,
            header
        )

        validation_recall = configs[
            name
        ]["metrics"]["Recall@10"]

        print(
            "Validation Recall@10:",
            validation_recall
        )

        print(
            "Changed Top-10 rankings:",
            changed_rankings
        )

        print(
            "Changed Top-10 product sets:",
            changed_sets
        )

        results.append({
            "experiment": name,
            "configuration": configs[name],
            "validation_recall_at_10": (
                validation_recall
            ),
            "test_queries": len(query_ids),
            "changed_top10_rankings": (
                changed_rankings
            ),
            "changed_top10_sets": changed_sets,
            "submission": str(
                output_path.relative_to(
                    PROJECT_DIR
                )
            ),
            "sha256": checksum
        })

    # ==============================
    # Confirm E00 preservation
    # ==============================

    assert sha256_file(
        original_csv
    ) == original_checksum

    summary = {
        "seed": SEED,
        "test_queries": len(query_ids),
        "model_epoch": e00_config["epoch"],
        "model_sha256": (
            cache_metadata["model_sha256"]
        ),
        "original_submission_sha256": (
            original_checksum
        ),
        "original_ranking_matches": matches,
        "original_submission_unchanged": True,
        "cross_encoder_score_sha256": (
            sha256_file(
                TEST_DIR
                / "cross_encoder_scores.npy"
            )
        ),
        "lightgbm_score_sha256": (
            sha256_file(
                TEST_DIR
                / "lightgbm_combined_scores.npy"
            )
        ),
        "submissions": results,
        "runtime_seconds": (
            time.time() - start_time
        )
    }

    save_json(
        OUTPUT_DIR
        / "submission_manifest.json",
        summary
    )

    print("\n===== FINAL SUMMARY =====")

    for result in results:

        print(
            result["experiment"],
            "| Validation R@10:",
            result["validation_recall_at_10"],
            "| Changed Top-10 sets:",
            result["changed_top10_sets"]
        )

    print(
        "E00 original submission: UNCHANGED"
    )

    print("Generated submissions:", len(results))

    print(
        "Runtime:",
        round(time.time() - start_time, 2),
        "seconds"
    )

    print("Output directory:", OUTPUT_DIR)

    print(
        "\nOPTIMIZED SUBMISSIONS COMPLETED!"
    )


if __name__ == "__main__":
    main()
