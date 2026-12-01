
import json
import time
import gc

import torch
import numpy as np

from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from config import (
    set_seed,
    EXPERIMENT_DIR,
    CHECKPOINT_DIR
)

from preprocess import (
    load_datasets,
    prepare_catalog,
    prepare_queries,
    build_query_text
)

from split_data import create_validation_split
from dense_retrieval import BertDenseRetriever

from train_dual_encoder import (
    encode_for_training,
    contrastive_loss
)

from evaluate import (
    evaluate_retrieval,
    print_results
)


# ==============================
# Configuration
# ==============================

SEED = 42
N_FOLDS = 3
EPOCHS = 3

TRAIN_BATCH_SIZE = 32
ENCODE_BATCH_SIZE = 32

QUERY_MAX_LENGTH = 256
PRODUCT_MAX_LENGTH = 256

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

CANDIDATE_K = 200

DEVICE = "cuda"

OUTPUT_DIR = CHECKPOINT_DIR / "oof_encoders"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================
# Train one fold
# ==============================

def train_fold(training_pairs, fold_number):

    set_seed()

    retriever = BertDenseRetriever()

    model = retriever.model

    use_bf16 = torch.cuda.is_bf16_supported()

    generator = torch.Generator()
    generator.manual_seed(SEED + fold_number)

    loader = DataLoader(
        training_pairs,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        generator=generator
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    total_steps = len(loader) * EPOCHS

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(
            total_steps * WARMUP_RATIO
        ),
        num_training_steps=total_steps
    )

    history = []

    for epoch in range(1, EPOCHS + 1):

        print(
            f"\n===== FOLD {fold_number} "
            f"EPOCH {epoch}/{EPOCHS} ====="
        )

        model.train()

        total_loss = 0.0
        total_accuracy = 0.0

        progress = tqdm(
            loader,
            desc=f"Fold {fold_number} epoch {epoch}"
        )

        for step, batch in enumerate(progress, 1):

            query_texts, product_texts = batch

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_bf16
            ):

                query_embeddings = encode_for_training(
                    retriever,
                    query_texts,
                    QUERY_MAX_LENGTH
                )

                product_embeddings = encode_for_training(
                    retriever,
                    product_texts,
                    PRODUCT_MAX_LENGTH
                )

            loss, accuracy = contrastive_loss(
                query_embeddings,
                product_embeddings
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite loss detected."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            total_accuracy += accuracy.item()

            progress.set_postfix(
                loss=f"{total_loss / step:.4f}",
                acc=f"{total_accuracy / step:.4f}"
            )

        avg_loss = total_loss / len(loader)
        avg_accuracy = total_accuracy / len(loader)

        history.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "in_batch_accuracy": avg_accuracy
        })

        print("Average loss:", avg_loss)
        print("Training accuracy:", avg_accuracy)

    model.eval()

    del optimizer
    del scheduler
    del loader

    gc.collect()
    torch.cuda.empty_cache()

    return retriever, history


# ==============================
# Main experiment
# ==============================

if __name__ == "__main__":

    set_seed()

    start_time = time.time()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")

    print("===== OUT-OF-FOLD NEURAL TRAINING =====")

    catalog, train, test = load_datasets()

    train_set, val_set = create_validation_split(train)

    item_ids, product_docs = prepare_catalog(catalog)

    product_lookup = dict(
        zip(item_ids, product_docs)
    )

    categories = [
        json.dumps(
            q["category_path"],
            ensure_ascii=False,
            sort_keys=True
        )
        for q in train_set
    ]

    splitter = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    all_indices = np.arange(len(train_set))

    all_predictions = {}
    all_ground_truth = {}

    fold_results = []

    validation_ids = {
        q["query_id"] for q in val_set
    }

    for fold_number, (fit_idx, held_idx) in enumerate(
        splitter.split(all_indices, categories),
        start=1
    ):

        fold_start = time.time()

        fold_dir = OUTPUT_DIR / f"fold_{fold_number}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        fit_set = [
            train_set[i] for i in fit_idx
        ]

        held_set = [
            train_set[i] for i in held_idx
        ]

        fit_ids = {
            q["query_id"] for q in fit_set
        }

        held_ids = {
            q["query_id"] for q in held_set
        }

        # Leakage checks
        assert fit_ids.isdisjoint(held_ids)
        assert fit_ids.isdisjoint(validation_ids)
        assert held_ids.isdisjoint(validation_ids)

        fit_products = {
            q["item_id"] for q in fit_set
        }

        held_products = {
            q["item_id"] for q in held_set
        }

        assert fit_products.isdisjoint(held_products)

        print(
            f"\n===== FOLD "
            f"{fold_number}/{N_FOLDS} ====="
        )

        print("Training queries:", len(fit_set))
        print("Held-out queries:", len(held_set))

        result_path = fold_dir / "fold_results.json"

        required_files = [
            result_path,
            fold_dir / "heldout_candidates.json",
            fold_dir / "product_embeddings.pt",
            fold_dir / "query_embeddings.pt",
            fold_dir / "model" / "model.safetensors"
        ]

        # Resume from completed folds
        if all(path.exists() for path in required_files):

            print("Loading completed fold...")

            with open(
                fold_dir / "heldout_candidates.json",
                encoding="utf-8"
            ) as f:
                saved = json.load(f)

            with open(result_path, encoding="utf-8") as f:
                result = json.load(f)

            expected_ids = [
                q["query_id"] for q in held_set
            ]

            if saved["query_ids"] != expected_ids:
                raise RuntimeError(
                    "Cached fold does not match current split."
                )

            for qid, pred, truth in zip(
                saved["query_ids"],
                saved["predictions"],
                saved["ground_truth"]
            ):
                all_predictions[qid] = pred
                all_ground_truth[qid] = truth

            fold_results.append(result)

            continue

        training_pairs = [
            (
                build_query_text(q),
                product_lookup[q["item_id"]]
            )
            for q in fit_set
        ]

        # Always start from original pretrained BERT
        retriever, history = train_fold(
            training_pairs,
            fold_number
        )

        # Save fold checkpoint
        model_dir = fold_dir / "model"

        retriever.model.save_pretrained(
            model_dir,
            safe_serialization=True
        )

        retriever.tokenizer.save_pretrained(
            model_dir
        )

        # Encode catalog
        print("\nEncoding product catalog...")

        product_embeddings = retriever.encode(
            product_docs,
            batch_size=ENCODE_BATCH_SIZE,
            max_length=PRODUCT_MAX_LENGTH,
            description="Encoding products"
        )

        # Encode held-out queries
        held_query_ids, held_texts = prepare_queries(
            held_set
        )

        expected_ids = [
            q["query_id"] for q in held_set
        ]

        assert list(held_query_ids) == expected_ids

        query_embeddings = retriever.encode(
            held_texts,
            batch_size=ENCODE_BATCH_SIZE,
            max_length=QUERY_MAX_LENGTH,
            description="Encoding held-out queries"
        )

        predictions = retriever.retrieve(
            item_ids,
            product_embeddings,
            query_embeddings,
            top_k=CANDIDATE_K
        )

        ground_truth = [
            q["item_id"] for q in held_set
        ]

        results = evaluate_retrieval(
            predictions,
            ground_truth,
            ks=(1, 5, 10, 20, 50, 100, 200)
        )

        print("\n===== FOLD EVALUATION =====")

        print_results(results)

        # Save embeddings
        torch.save(
            {
                "item_ids": item_ids,
                "embeddings": product_embeddings
            },
            fold_dir / "product_embeddings.pt"
        )

        torch.save(
            {
                "query_ids": held_query_ids,
                "embeddings": query_embeddings
            },
            fold_dir / "query_embeddings.pt"
        )

        # Save candidates
        with open(
            fold_dir / "heldout_candidates.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump({
                "query_ids": held_query_ids,
                "predictions": predictions,
                "ground_truth": ground_truth
            }, f)

        for qid, pred, truth in zip(
            held_query_ids,
            predictions,
            ground_truth
        ):

            assert qid not in all_predictions

            all_predictions[qid] = pred
            all_ground_truth[qid] = truth

        elapsed = time.time() - fold_start

        fold_result = {
            "fold": fold_number,
            "training_queries": len(fit_set),
            "heldout_queries": len(held_set),
            "history": history,
            "metrics": results,
            "runtime_seconds": elapsed
        }

        # Written last to mark a completed fold
        with open(
            result_path,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(fold_result, f, indent=4)

        fold_results.append(fold_result)

        print(f"Fold {fold_number} completed.")
        print(f"Fold runtime: {elapsed:.2f}s")

        del retriever
        del product_embeddings
        del query_embeddings
        del predictions

        gc.collect()
        torch.cuda.empty_cache()

    # ==============================
    # Combine all OOF predictions
    # ==============================

    ordered_ids = [
        q["query_id"] for q in train_set
    ]

    assert len(all_predictions) == len(train_set)
    assert set(all_predictions) == set(ordered_ids)
    assert set(all_predictions).isdisjoint(validation_ids)

    ordered_predictions = [
        all_predictions[qid]
        for qid in ordered_ids
    ]

    ordered_truth = [
        all_ground_truth[qid]
        for qid in ordered_ids
    ]

    overall_results = evaluate_retrieval(
        ordered_predictions,
        ordered_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    print("\n===== OVERALL OOF RESULTS =====")

    print_results(overall_results)

    with open(
        OUTPUT_DIR / "all_oof_candidates.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump({
            "query_ids": ordered_ids,
            "predictions": ordered_predictions,
            "ground_truth": ordered_truth
        }, f)

    elapsed = time.time() - start_time

    output = {
        "method": "3_fold_stratified_oof",
        "seed": SEED,
        "epochs_per_fold": EPOCHS,
        "training_batch_size": TRAIN_BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "candidate_k": CANDIDATE_K,
        "total_oof_queries": len(ordered_ids),
        "fold_results": fold_results,
        "overall_metrics": overall_results,
        "current_run_runtime_seconds": elapsed
    }

    output_path = (
        EXPERIMENT_DIR /
        "oof_encoder_results.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(output, f, indent=4)

    print("\n===== FINAL OOF SUMMARY =====")

    for result in fold_results:

        print(
            f"Fold {result['fold']} | "
            f"R@10: "
            f"{result['metrics']['Recall@10']:.4f} | "
            f"R@200: "
            f"{result['metrics']['Recall@200']:.4f}"
        )

    print("\nTotal OOF queries:", len(ordered_ids))

    print_results(overall_results)

    print(f"\nCurrent run runtime: {elapsed:.2f}s")

    print("Results saved:", output_path)

    print("\nAll OOF experiments completed!")
