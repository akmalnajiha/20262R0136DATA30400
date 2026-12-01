
import numpy as np


# ==============================
# Recall@K
# ==============================

def recall_at_k(predictions, ground_truth, k=10):

    if len(predictions) != len(ground_truth):
        raise ValueError(
            "Predictions and ground truth must have equal lengths."
        )

    if len(ground_truth) == 0:
        raise ValueError("Ground truth cannot be empty.")

    hits = [
        int(true_id in predicted_ids[:k])
        for predicted_ids, true_id
        in zip(predictions, ground_truth)
    ]

    return float(np.mean(hits))


# ==============================
# Evaluate multiple metrics
# ==============================

def evaluate_retrieval(
    predictions,
    ground_truth,
    ks=(1, 5, 10, 20, 50, 100)
):

    results = {}

    for k in ks:
        results[f"Recall@{k}"] = recall_at_k(
            predictions,
            ground_truth,
            k
        )

    return results


# ==============================
# Display results
# ==============================

def print_results(results):

    print("\n===== EVALUATION RESULTS =====")

    for metric, score in results.items():
        print(f"{metric}: {score:.4f} ({score * 100:.2f}%)")


# ==============================
# Test evaluation functions
# ==============================

if __name__ == "__main__":

    predictions = [
        ["I001", "I002", "I003"],
        ["I004", "I005", "I006"],
        ["I007", "I008", "I009"],
        ["I010", "I011", "I012"]
    ]

    ground_truth = [
        "I001",
        "I006",
        "I008",
        "I999"
    ]

    results = evaluate_retrieval(
        predictions,
        ground_truth,
        ks=(1, 2, 3)
    )

    print_results(results)

    assert recall_at_k(predictions, ground_truth, 1) == 0.25
    assert recall_at_k(predictions, ground_truth, 2) == 0.50
    assert recall_at_k(predictions, ground_truth, 3) == 0.75

    print("\nEvaluation functions verified successfully!")
