
import argparse
import csv
import hashlib
import shutil

from config import (
    SEED,
    set_seed,
    CHECKPOINT_DIR,
    SUBMISSION_DIR
)

from preprocess import load_datasets

from generate_training_candidates import (
    load_json,
    save_json,
    align_predictions
)


# ==============================
# Configuration
# ==============================

TOP_K = 10

EXPECTED_TEST_QUERIES = 19858

EXPECTED_CATALOG_SIZE = 50000


# ==============================
# Validate generated CSV
# ==============================

def validate_submission(
    path,
    query_ids,
    valid_item_ids
):

    expected_columns = ["query_id"] + [
        f"item_id_{rank}"
        for rank in range(1, TOP_K + 1)
    ]

    with open(
        path,
        "r",
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        assert reader.fieldnames == (
            expected_columns
        )

        rows = list(reader)

    assert len(rows) == len(query_ids)

    assert [
        row["query_id"]
        for row in rows
    ] == query_ids

    for row in rows:

        assert set(row) == set(
            expected_columns
        )

        predicted_ids = [
            row[f"item_id_{rank}"]
            for rank in range(
                1,
                TOP_K + 1
            )
        ]

        assert len(predicted_ids) == TOP_K

        assert len(set(predicted_ids)) == (
            TOP_K
        )

        assert all(
            item_id in valid_item_ids
            for item_id in predicted_ids
        )

    print("Validation passed:", path.name)

    print("Rows:", len(rows))

    print("Columns:", len(expected_columns))


# ==============================
# File fingerprint
# ==============================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


# ==============================
# Generate submission
# ==============================

def generate_submission(
    prediction_path,
    output_path,
    query_ids,
    valid_item_ids
):

    print(
        "\nGenerating:",
        output_path
    )

    saved = load_json(
        prediction_path
    )

    predictions = align_predictions(
        saved,
        query_ids
    )

    assert len(predictions) == len(
        query_ids
    )

    fieldnames = ["query_id"] + [
        f"item_id_{rank}"
        for rank in range(
            1,
            TOP_K + 1
        )
    ]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = (
        output_path.with_suffix(".tmp")
    )

    with open(
        temporary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for query_id, ranking in zip(
            query_ids,
            predictions
        ):

            assert len(ranking) >= TOP_K

            top_items = ranking[:TOP_K]

            assert len(set(top_items)) == (
                TOP_K
            )

            assert all(
                item_id in valid_item_ids
                for item_id in top_items
            )

            row = {
                "query_id": query_id
            }

            row.update({
                f"item_id_{rank}": item_id

                for rank, item_id in enumerate(
                    top_items,
                    start=1
                )
            })

            writer.writerow(row)

    # Verify before publishing.

    validate_submission(
        temporary_path,
        query_ids,
        valid_item_ids
    )

    temporary_path.replace(
        output_path
    )

    checksum = calculate_sha256(
        output_path
    )

    print("Saved:", output_path)

    print("SHA256:", checksum)

    return {
        "source_predictions":
            prediction_path.name,

        "submission_file":
            output_path.name,

        "rows":
            len(query_ids),

        "predictions_per_query":
            TOP_K,

        "sha256":
            checksum
    }


# ==============================
# Main pipeline
# ==============================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--student-id",
        required=True
    )

    parser.add_argument(
        "--method",
        choices=[
            "bm25",
            "word_tfidf",
            "char_tfidf",
            "dense",
            "hybrid",
            "lightgbm_pure",
            "lightgbm",
            "cross_encoder",
            "final",
            "all"
        ],
        default="all"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    set_seed(SEED)

    if not args.student_id.isdigit():

        raise ValueError(
            "Student ID must contain only digits."
        )

    print("===== KAGGLE SUBMISSION GENERATION =====")

    # ==============================
    # Load official dataset
    # ==============================

    catalog, train, test = load_datasets()

    assert len(catalog) == (
        EXPECTED_CATALOG_SIZE
    )

    assert len(test) == (
        EXPECTED_TEST_QUERIES
    )

    valid_item_ids = {
        product["item_id"]
        for product in catalog
    }

    assert len(valid_item_ids) == (
        EXPECTED_CATALOG_SIZE
    )

    if args.smoke_test:

        test = test[:20]

        candidate_dir = (
            CHECKPOINT_DIR
            / "test_candidates_smoke"
        )

        reranking_dir = (
            CHECKPOINT_DIR
            / "test_reranking_smoke"
        )

        output_dir = (
            SUBMISSION_DIR / "smoke_test"
        )

        print("SMOKE TEST: 20 queries")

    else:

        candidate_dir = (
            CHECKPOINT_DIR
            / "test_candidates"
        )

        reranking_dir = (
            CHECKPOINT_DIR
            / "test_reranking"
        )

        output_dir = SUBMISSION_DIR

    query_ids = [
        query["query_id"]
        for query in test
    ]

    assert len(set(query_ids)) == len(
        query_ids
    )

    assert all(
        len(query["reviews"]) == 5
        for query in test
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Catalog products:", len(valid_item_ids))

    print("Test queries:", len(query_ids))

    print("Student ID:", args.student_id)

    del catalog
    del train
    del test

    # ==============================
    # Available prediction methods
    # ==============================

    prediction_files = {

        "bm25":
            candidate_dir
            / "test_bm25_candidates.json",

        "word_tfidf":
            candidate_dir
            / "test_word_candidates.json",

        "char_tfidf":
            candidate_dir
            / "test_char_candidates.json",

        "dense":
            candidate_dir
            / "test_neural_candidates.json",

        "hybrid":
            candidate_dir
            / "test_fused_candidates.json",

        "lightgbm_pure":
            reranking_dir
            / "test_lightgbm_pure.json",

        "lightgbm":
            reranking_dir
            / "test_lightgbm_candidates.json",

        "cross_encoder":
            reranking_dir
            / "test_cross_encoder_candidates.json",

        "final":
            reranking_dir
            / "test_final_candidates.json"
    }

    if args.method == "all":

        methods = list(
            prediction_files.keys()
        )

    else:

        methods = [args.method]

    results = {}

    skipped_methods = []

    # ==============================
    # Generate comparison CSV files
    # ==============================

    for method in methods:

        prediction_path = (
            prediction_files[method]
        )

        if not prediction_path.exists():

            if args.method != "all":

                raise FileNotFoundError(
                    prediction_path
                )

            print(
                "\nSKIPPING:",
                method,
                "- prediction file unavailable"
            )

            skipped_methods.append(method)

            continue

        method_dir = output_dir / method

        output_path = (
            method_dir
            / f"{args.student_id}_final.csv"
        )

        results[method] = (
            generate_submission(
                prediction_path=prediction_path,
                output_path=output_path,
                query_ids=query_ids,
                valid_item_ids=valid_item_ids
            )
        )

    if not results:

        raise RuntimeError(
            "No submissions were generated."
        )

    # ==============================
    # Copy selected final submission
    # ==============================

    if "final" in results:

        selected_path = (
            output_dir
            / "final"
            / f"{args.student_id}_final.csv"
        )

        final_path = (
            output_dir
            / f"{args.student_id}_final.csv"
        )

        shutil.copyfile(
            selected_path,
            final_path
        )

        validate_submission(
            final_path,
            query_ids,
            valid_item_ids
        )

        assert calculate_sha256(
            final_path
        ) == results["final"]["sha256"]

        print(
            "\nOfficial final submission:",
            final_path
        )

    # ==============================
    # Save reproducibility manifest
    # ==============================

    manifest = {
        "seed": SEED,
        "smoke_test": args.smoke_test,
        "test_queries": len(query_ids),
        "catalog_size": len(valid_item_ids),
        "top_k": TOP_K,
        "submissions": results,
        "skipped_methods": skipped_methods
    }

    save_json(
        output_dir
        / "submission_manifest.json",
        manifest
    )

    print("\n===== SUBMISSION SUMMARY =====")

    for method, result in results.items():

        print(
            f"{method:20s} | "
            f"Rows: {result['rows']:,} | "
            f"Top K: {TOP_K}"
        )

    print(
        "\nGenerated submissions:",
        len(results)
    )

    print("Skipped methods:", skipped_methods)

    if args.smoke_test:

        print(
            "\nSMOKE TEST ONLY. "
            "DO NOT UPLOAD THESE FILES TO KAGGLE."
        )

    print("\nSUBMISSION GENERATION COMPLETED!")


if __name__ == "__main__":
    main()
