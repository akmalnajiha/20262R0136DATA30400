
import os
import json
import time
import math
import random
import signal
import argparse

import numpy as np
from E10_grouping import grouped_order
import torch

from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from config import (
    set_seed,
    CHECKPOINT_DIR,
    EXPERIMENT_DIR
)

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

from evaluate import (
    evaluate_retrieval,
    print_results
)


# ==============================
# Configuration
# ==============================

SEED = 42

EPOCHS = 1

TRAIN_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64

MAX_LENGTH = 384

LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

SAVE_EVERY = 500

RRF_K = 20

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

DEVICE = "cuda"

MODEL_PATH = (
    CHECKPOINT_DIR / "dual_encoder_v1"
)

DATA_DIR = (
    CHECKPOINT_DIR / "cross_encoder_data"
)

OUTPUT_DIR = (
    CHECKPOINT_DIR / "E10_cross_encoder"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LATEST_PATH = (
    OUTPUT_DIR / "latest_checkpoint.pt"
)

BEST_PATH = (
    OUTPUT_DIR / "best_model.pt"
)

STOP_REQUESTED = False


# ==============================
# Graceful interruption
# ==============================

def request_stop(signum, frame):

    global STOP_REQUESTED

    STOP_REQUESTED = True

    print(
        "\nStop requested. Saving at the next "
        "safe training boundary.",
        flush=True
    )


signal.signal(
    signal.SIGINT,
    request_stop
)

signal.signal(
    signal.SIGTERM,
    request_stop
)


# ==============================
# Atomic checkpoint saving
# ==============================

def atomic_torch_save(data, path):

    temporary_path = path.with_suffix(
        ".tmp"
    )

    torch.save(
        data,
        temporary_path
    )

    temporary_path.replace(path)


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    state,
    settings
):

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "state": state,
        "settings": settings,

        "python_rng":
            random.getstate(),

        "numpy_rng":
            np.random.get_state(),

        "torch_rng":
            torch.get_rng_state(),

        "cuda_rng":
            torch.cuda.get_rng_state_all()
    }

    atomic_torch_save(
        checkpoint,
        LATEST_PATH
    )

    print(
        "\nCheckpoint saved | "
        f"Epoch: {state['epoch'] + 1} | "
        f"Batch: {state['next_batch']} | "
        f"Global step: {state['global_step']}",
        flush=True
    )


# ==============================
# Checkpoint resumption
# ==============================

def restore_checkpoint(
    model,
    optimizer,
    scheduler,
    settings
):

    print("\nLoading previous checkpoint...")

    # Only load our own locally generated
    # training checkpoint.

    checkpoint = torch.load(
        LATEST_PATH,
        map_location="cpu",
        weights_only=False
    )

    if checkpoint["settings"] != settings:

        raise RuntimeError(
            "Training configuration changed. "
            "Cannot safely resume."
        )

    model.load_state_dict(
        checkpoint["model"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler"]
    )

    random.setstate(
        checkpoint["python_rng"]
    )

    np.random.set_state(
        checkpoint["numpy_rng"]
    )

    torch.set_rng_state(
        checkpoint["torch_rng"]
    )

    torch.cuda.set_rng_state_all(
        checkpoint["cuda_rng"]
    )

    state = checkpoint["state"]

    print("Resuming epoch:", state["epoch"] + 1)
    print("Next batch:", state["next_batch"])
    print("Global step:", state["global_step"])

    return state


# ==============================
# Input preparation
# ==============================

def tokenize_pairs(
    tokenizer,
    batch,
    query_lookup,
    product_lookup
):

    query_texts = [
        query_lookup[p["query_id"]]
        for p in batch
    ]

    product_texts = [
        product_lookup[p["item_id"]]
        for p in batch
    ]

    inputs = tokenizer(
        query_texts,
        product_texts,
        padding=True,
        truncation="longest_first",
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    return inputs.to(DEVICE)


# ==============================
# Validation
# ==============================

@torch.inference_mode()
def validate(
    model,
    tokenizer,
    val_ids,
    val_rankings,
    validation_candidates,
    val_truth,
    query_lookup,
    product_lookup,
    use_bf16
):

    model.eval()

    flat_pairs = []

    group_sizes = []

    for qid, candidates in zip(
        val_ids,
        validation_candidates
    ):

        group_sizes.append(
            len(candidates)
        )

        for item_id in candidates:

            flat_pairs.append({
                "query_id": qid,
                "item_id": item_id
            })

    all_scores = np.empty(
        len(flat_pairs),
        dtype=np.float32
    )

    print("\n===== CROSS-ENCODER VALIDATION =====")

    for start in tqdm(
        range(
            0,
            len(flat_pairs),
            EVAL_BATCH_SIZE
        ),
        desc="Scoring validation candidates"
    ):

        if STOP_REQUESTED:

            print(
                "\nValidation interrupted. "
                "Training checkpoint is preserved."
            )

            return None

        end = min(
            start + EVAL_BATCH_SIZE,
            len(flat_pairs)
        )

        batch = flat_pairs[start:end]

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

        # Positive-class log odds
        scores = (
            logits[:, 1] - logits[:, 0]
        )

        all_scores[start:end] = (
            scores.cpu().numpy()
        )

    assert np.isfinite(
        all_scores
    ).all()

    # Calculate cross-encoder rank for
    # each candidate within each query.

    cross_ranks = []

    offset = 0

    for size in group_sizes:

        scores = all_scores[
            offset:offset + size
        ]

        order = np.argsort(
            -scores,
            kind="stable"
        )

        ranks = np.empty(
            size,
            dtype=np.int32
        )

        ranks[order] = np.arange(
            1,
            size + 1
        )

        cross_ranks.append(ranks)

        offset += size

    # Blend cross-encoder ranks with
    # existing LightGBM ranks.

    print("\n===== CROSS-ENCODER BLENDING =====")

    blend_results = []

    best_result = None
    best_predictions = None

    for weight in BLEND_WEIGHTS:

        predictions = []

        for i, candidates in enumerate(
            validation_candidates
        ):

            size = len(candidates)

            baseline_ranks = np.arange(
                1,
                size + 1
            )

            combined = (

                weight
                / (RRF_K + cross_ranks[i])

                +

                (1.0 - weight)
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

            # Keep the remaining original
            # LightGBM candidates unchanged.

            tail = val_rankings[i][size:]

            predictions.append(
                reranked + tail
            )

        metrics = evaluate_retrieval(
            predictions,
            val_truth,
            ks=(1, 5, 10, 20, 50, 100, 200)
        )

        result = {
            "cross_encoder_weight": weight,
            "baseline_weight":
                round(1.0 - weight, 2),
            "metrics": metrics
        }

        blend_results.append(result)

        print(
            f"CE={weight:.1f} | "
            f"LGB={1-weight:.1f} | "
            f"R@10: "
            f"{metrics['Recall@10']:.4f} | "
            f"R@20: "
            f"{metrics['Recall@20']:.4f}"
        )

        if (
            best_result is None
            or metrics["Recall@10"]
            > best_result["metrics"]["Recall@10"]
        ):

            best_result = result

            best_predictions = predictions

    print("\n===== BEST VALIDATION RESULT =====")

    print(
        "Cross-encoder weight:",
        best_result["cross_encoder_weight"]
    )

    print_results(
        best_result["metrics"]
    )

    return {
        "blend_results": blend_results,
        "best_result": best_result,
        "best_predictions": best_predictions
    }


# ==============================
# Main experiment
# ==============================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    if args.resume and args.smoke_test:

        raise RuntimeError(
            "Do not combine resume and smoke test."
        )

    if (
        LATEST_PATH.exists()
        and not args.resume
        and not args.smoke_test
    ):

        raise RuntimeError(
            "A checkpoint already exists. "
            "Use --resume."
        )

    set_seed()

    total_start = time.time()

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable."
        )

    use_bf16 = (
        torch.cuda.is_bf16_supported()
    )

    print("===== CROSS-ENCODER TRAINING =====")

    print("GPU:", torch.cuda.get_device_name(0))
    print("BF16:", use_bf16)

    # ==============================
    # Load prepared datasets
    # ==============================

    catalog, train, test = load_datasets()

    train_set, val_set = (
        create_validation_split(train)
    )

    train_ids = {
        q["query_id"]
        for q in train_set
    }

    val_ids = [
        q["query_id"]
        for q in val_set
    ]

    assert train_ids.isdisjoint(
        val_ids
    )

    train_truth = {
        q["query_id"]: q["item_id"]
        for q in train_set
    }

    val_truth = [
        q["item_id"]
        for q in val_set
    ]

    query_lookup = {
        q["query_id"]: build_query_text(q)
        for q in train_set + val_set
    }

    catalog_ids, product_docs = (
        prepare_catalog(catalog)
    )

    product_lookup = dict(
        zip(catalog_ids, product_docs)
    )

    training_pairs = load_json(
        DATA_DIR / "training_pairs.json"
    )

    assert len(training_pairs) == 144000

    assert all(
        p["query_id"] in train_ids
        for p in training_pairs
    )

    assert all(
        p["item_id"] in product_lookup
        for p in training_pairs
    )

    assert all(
        p["label"] == int(
            p["item_id"]
            == train_truth[p["query_id"]]
        )
        for p in training_pairs
    )

    saved_validation = load_json(
        DATA_DIR / "validation_candidates.json"
    )

    val_candidate_lookup = {
        q["query_id"]: q["candidates"]
        for q in saved_validation
    }

    validation_candidates = [
        val_candidate_lookup[qid]
        for qid in val_ids
    ]

    val_rankings = align_predictions(
        load_json(
            CHECKPOINT_DIR
            / "lightgbm_reranker"
            / "best_val_predictions.json"
        ),
        val_ids
    )

    assert all(
        candidates == ranking[:100]
        for candidates, ranking in zip(
            validation_candidates,
            val_rankings
        )
    )

    print(
        "Training pairs:",
        len(training_pairs)
    )

    print(
        "Validation pairs:",
        sum(map(len, validation_candidates))
    )

    # ==============================
    # Initialize model
    # ==============================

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
        .to(DEVICE)
    )

    checkpoint = torch.load(CHECKPOINT_DIR / "cross_encoder" / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    print("Loaded original epoch 2 model")
    del checkpoint

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    steps_per_epoch = math.ceil(
        len(training_pairs)
        / TRAIN_BATCH_SIZE
    )

    total_steps = (
        EPOCHS * steps_per_epoch
    )

    scheduler = (
        get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(
                total_steps * WARMUP_RATIO
            ),
            num_training_steps=total_steps
        )
    )

    settings = {
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": TRAIN_BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "training_pairs": len(training_pairs),
        "steps_per_epoch": steps_per_epoch,
        "bf16": use_bf16
    }

    state = {
        "epoch": 0,
        "next_batch": 0,
        "global_step": 0,
        "epoch_loss": 0.0,
        "epoch_correct": 0,
        "epoch_examples": 0,
        "best_recall": -1.0,
        "history": []
    }

    if args.resume:

        if not LATEST_PATH.exists():

            raise RuntimeError(
                "No checkpoint found."
            )

        state = restore_checkpoint(
            model,
            optimizer,
            scheduler,
            settings
        )

    print("Steps per epoch:", steps_per_epoch)
    print("Total training steps:", total_steps)

    # ==============================
    # Training
    # ==============================

    torch.cuda.reset_peak_memory_stats()

    while state["epoch"] < EPOCHS:

        epoch = state["epoch"]

        # Deterministic ordering allows
        # resumption from a specific batch.

        generator = np.random.default_rng(
            SEED + epoch
        )

        order = grouped_order(training_pairs, generator)

        model.train()

        print(
            f"\n===== EPOCH "
            f"{epoch + 1}/{EPOCHS} ====="
        )

        progress = tqdm(
            range(
                state["next_batch"],
                steps_per_epoch
            ),
            initial=state["next_batch"],
            total=steps_per_epoch,
            desc=f"Epoch {epoch + 1}"
        )

        for batch_index in progress:

            if STOP_REQUESTED:

                if not args.smoke_test:

                    save_checkpoint(
                        model,
                        optimizer,
                        scheduler,
                        state,
                        settings
                    )

                print("Training stopped safely.")

                raise SystemExit(0)

            start = (
                batch_index
                * TRAIN_BATCH_SIZE
            )

            end = min(
                start + TRAIN_BATCH_SIZE,
                len(training_pairs)
            )

            batch = [
                training_pairs[int(j)]
                for j in order[start:end]
            ]

            inputs = tokenize_pairs(
                tokenizer,
                batch,
                query_lookup,
                product_lookup
            )

            labels = torch.tensor(
                [p["label"] for p in batch],
                dtype=torch.long,
                device=DEVICE
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_bf16
            ):

                outputs = model(
                    **inputs,
                    labels=labels
                )

                scores = outputs.logits.float()
                scores = (scores[:, 1] - scores[:, 0]).reshape(-1, 8)
                targets = torch.zeros(scores.size(0), dtype=torch.long, device=DEVICE)
                loss = torch.nn.functional.cross_entropy(scores, targets)

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite training loss."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            scheduler.step()

            correct = 8 * (scores.argmax(dim=1) == targets).sum().item()

            state["global_step"] += 1

            state["next_batch"] = (
                batch_index + 1
            )

            state["epoch_loss"] += (
                loss.item() * len(batch)
            )

            state["epoch_correct"] += correct

            state["epoch_examples"] += (
                len(batch)
            )

            average_loss = (
                state["epoch_loss"]
                / state["epoch_examples"]
            )

            average_accuracy = (
                state["epoch_correct"]
                / state["epoch_examples"]
            )

            progress.set_postfix(
                loss=f"{average_loss:.4f}",
                acc=f"{average_accuracy:.4f}",
                step=state["global_step"]
            )

            # Test full batch size without
            # modifying real checkpoints.

            if (
                args.smoke_test
                and state["global_step"] >= 4
            ):

                print(
                    "\nPeak GPU memory:",
                    round(
                        torch.cuda.max_memory_allocated()
                        / 1024**3,
                        2
                    ),
                    "GiB"
                )

                print(
                    "Full-batch training smoke "
                    "test successful!"
                )

                raise SystemExit(0)

            # Save periodically or when Ctrl+C
            # has been requested.

            if (
                state["global_step"]
                % SAVE_EVERY == 0
                or STOP_REQUESTED
            ):

                save_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    state,
                    settings
                )

            if STOP_REQUESTED:

                print(
                    "\nTraining stopped safely. "
                    "Resume using --resume."
                )

                raise SystemExit(0)

        # ==============================
        # Save before expensive validation
        # ==============================

        save_checkpoint(
            model,
            optimizer,
            scheduler,
            state,
            settings
        )

        if STOP_REQUESTED:

            print("Training stopped safely.")

            raise SystemExit(0)

        average_loss = (
            state["epoch_loss"]
            / state["epoch_examples"]
        )

        average_accuracy = (
            state["epoch_correct"]
            / state["epoch_examples"]
        )

        print("\nAverage loss:", average_loss)

        print(
            "Training accuracy:",
            average_accuracy
        )

        validation = validate(
            model,
            tokenizer,
            val_ids,
            val_rankings,
            validation_candidates,
            val_truth,
            query_lookup,
            product_lookup,
            use_bf16
        )

        if validation is None:

            raise SystemExit(0)

        result = validation["best_result"]

        recall = result["metrics"]["Recall@10"]

        # ==============================
        # Save best cross-encoder model
        # ==============================

        if recall > state["best_recall"]:

            state["best_recall"] = recall

            atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                    "configuration": result
                },
                BEST_PATH
            )

            save_json(
                OUTPUT_DIR
                / "best_configuration.json",
                {
                    "epoch": epoch + 1,
                    **result
                }
            )

            save_json(
                OUTPUT_DIR
                / "best_val_predictions.json",
                {
                    "query_ids": val_ids,
                    "predictions":
                        validation["best_predictions"]
                }
            )

            print(
                "\nNew best checkpoint saved!"
            )

        state["history"].append({
            "epoch": epoch + 1,
            "training_loss": average_loss,
            "training_accuracy":
                average_accuracy,
            "blend_results":
                validation["blend_results"],
            "best_result": result
        })

        # Move to next epoch.

        state["epoch"] += 1

        state["next_batch"] = 0

        state["epoch_loss"] = 0.0

        state["epoch_correct"] = 0

        state["epoch_examples"] = 0

        save_checkpoint(
            model,
            optimizer,
            scheduler,
            state,
            settings
        )

        save_json(
            EXPERIMENT_DIR
            / "E10_ranking_results.json",
            {
                "settings": settings,
                "completed_epochs":
                    state["epoch"],
                "best_recall":
                    state["best_recall"],
                "history": state["history"]
            }
        )

        if STOP_REQUESTED:

            print("Training stopped safely.")

            raise SystemExit(0)

    # ==============================
    # Final summary
    # ==============================

    print("\n===== FINAL CROSS-ENCODER SUMMARY =====")

    print("LightGBM baseline: 0.6215")

    for result in state["history"]:

        best = result["best_result"]

        print(
            f"Epoch {result['epoch']} | "
            f"Loss: "
            f"{result['training_loss']:.4f} | "
            f"R@10: "
            f"{best['metrics']['Recall@10']:.4f} | "
            f"CE weight: "
            f"{best['cross_encoder_weight']:.1f}"
        )

    print(
        "\nBest Recall@10:",
        state["best_recall"]
    )

    print(
        "Completed steps:",
        state["global_step"]
    )

    print(
        "Current session runtime:",
        round(time.time() - total_start, 2),
        "seconds"
    )

    print("Best model:", BEST_PATH)

    print("\nCross-encoder training completed!")
