
import json
import time
import math
import gc

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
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
import dense_retrieval
from E14_data import build_hard_pairs, collate_hard_pairs
from E14_loss import hard_negative_loss

from evaluate import evaluate_retrieval, print_results


# ==============================
# Training configuration
# ==============================

DEVICE = "cuda"

EPOCHS = 3
TRAIN_BATCH_SIZE = 16
ENCODE_BATCH_SIZE = 32

QUERY_MAX_LENGTH = 256
PRODUCT_MAX_LENGTH = 256

LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
TEMPERATURE = 0.05
WARMUP_RATIO = 0.10

CANDIDATE_K = 200

SAVE_DIR = CHECKPOINT_DIR / "E14_dual_encoder"
SAVE_DIR.mkdir(parents=True, exist_ok=True)


# ==============================
# Differentiable text encoding
# ==============================

def encode_for_training(
    retriever,
    texts,
    max_length
):

    inputs = retriever.tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    ).to(DEVICE)

    outputs = retriever.model(**inputs)

    hidden = outputs.last_hidden_state.float()

    mask = inputs["attention_mask"]
    mask = mask.unsqueeze(-1).float()

    pooled = (
        (hidden * mask).sum(dim=1)
        / mask.sum(dim=1).clamp(min=1e-9)
    )

    return F.normalize(
        pooled,
        p=2,
        dim=1
    )


# ==============================
# Symmetric contrastive loss
# ==============================

def contrastive_loss(
    query_embeddings,
    product_embeddings
):

    logits = (
        query_embeddings
        @ product_embeddings.T
    ) / TEMPERATURE

    labels = torch.arange(
        logits.shape[0],
        device=DEVICE
    )

    query_loss = F.cross_entropy(
        logits,
        labels
    )

    product_loss = F.cross_entropy(
        logits.T,
        labels
    )

    loss = (
        query_loss + product_loss
    ) / 2

    accuracy = (
        logits.argmax(dim=1) == labels
    ).float().mean()

    return loss, accuracy


# ==============================
# Validation
# ==============================

def validate(
    retriever,
    item_ids,
    product_docs,
    val_texts,
    ground_truth
):

    retriever.model.eval()

    print("\nEncoding catalog for validation...")

    product_embeddings = retriever.encode(
        product_docs,
        batch_size=ENCODE_BATCH_SIZE,
        max_length=PRODUCT_MAX_LENGTH,
        description="Encoding products"
    )

    query_embeddings = retriever.encode(
        val_texts,
        batch_size=ENCODE_BATCH_SIZE,
        max_length=QUERY_MAX_LENGTH,
        description="Encoding validation queries"
    )

    predictions = retriever.retrieve(
        item_ids,
        product_embeddings,
        query_embeddings,
        top_k=CANDIDATE_K
    )

    results = evaluate_retrieval(
        predictions,
        ground_truth,
        ks=(1, 5, 10, 20, 50, 100, 200)
    )

    del product_embeddings
    del query_embeddings
    del predictions

    gc.collect()
    torch.cuda.empty_cache()

    return results


# ==============================
# Main training experiment
# ==============================

if __name__ == "__main__":

    set_seed()

    total_start = time.time()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Run on AWS GPU."
        )

    print("===== SUPERVISED DUAL ENCODER =====")
    print("GPU:", torch.cuda.get_device_name(0))

    use_bf16 = torch.cuda.is_bf16_supported()

    print("BF16 training:", use_bf16)

    # Load datasets
    catalog, train, test = load_datasets()

    train_set, val_set = create_validation_split(
        train
    )

    item_ids, product_docs = prepare_catalog(
        catalog
    )

    product_lookup = dict(
        zip(item_ids, product_docs)
    )

    val_ids, val_texts = prepare_queries(
        val_set
    )

    ground_truth = [
        q["item_id"] for q in val_set
    ]

    # Build supervised training pairs
    training_pairs = build_hard_pairs(train_set, product_lookup, build_query_text)

    print("Training pairs:", len(training_pairs))
    print("Validation queries:", len(val_set))

    generator = torch.Generator()
    generator.manual_seed(42)

    loader = DataLoader(
        training_pairs,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_hard_pairs,
        num_workers=0,
        generator=generator
    )

    # Load pretrained BERT
    dense_retrieval.MODEL_NAME = str(CHECKPOINT_DIR / "E12_dual_encoder")
    retriever = BertDenseRetriever()

    model = retriever.model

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

    best_recall = -1.0
    best_epoch = None
    history = []

    # ==============================
    # Training loop
    # ==============================

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        print(f"\n===== EPOCH {epoch}/{EPOCHS} =====")

        model.train()

        total_loss = 0.0
        total_accuracy = 0.0

        progress = tqdm(
            loader,
            desc=f"Training epoch {epoch}"
        )

        for step, batch in enumerate(progress, 1):

            query_texts, product_texts, product_ids = batch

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

            loss, accuracy = hard_negative_loss(
                query_embeddings, product_embeddings,
                product_ids, TEMPERATURE
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite training loss detected."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()
            scheduler.step()
            if step == 3:
                print("Peak GPU memory:", round(torch.cuda.max_memory_allocated()/1024**3, 2), "GiB")
                print("SMOKE TEST PASSED")
                raise SystemExit(0)

            total_loss += loss.item()
            total_accuracy += accuracy.item()

            progress.set_postfix(
                loss=f"{total_loss / step:.4f}",
                acc=f"{total_accuracy / step:.4f}"
            )

        average_loss = total_loss / len(loader)

        average_accuracy = (
            total_accuracy / len(loader)
        )

        print("\nAverage training loss:",
              round(average_loss, 4))

        print("In-batch training accuracy:",
              round(average_accuracy, 4))

        # ==============================
        # Full catalog validation
        # ==============================

        print("\n===== VALIDATION =====")

        results = validate(
            retriever,
            item_ids,
            product_docs,
            val_texts,
            ground_truth
        )

        print_results(results)

        recall10 = results["Recall@10"]

        # Save best-performing model
        if recall10 > best_recall:

            best_recall = recall10
            best_epoch = epoch

            model.save_pretrained(
                SAVE_DIR,
                safe_serialization=True
            )

            retriever.tokenizer.save_pretrained(
                SAVE_DIR
            )

            print("\nNew best model saved!")
            print("Best Recall@10:", best_recall)

        elapsed = time.time() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": average_loss,
            "in_batch_accuracy": average_accuracy,
            "metrics": results,
            "runtime_seconds": elapsed
        })

        output = {
            "model": "bert-base-uncased",
            "method": "shared_dual_encoder",
            "loss": "hard_negative_contrastive",
            "hard_negatives_per_query": 3,
            "initial_checkpoint": "E12_dual_encoder",
            "training_pairs": len(training_pairs),
            "validation_queries": len(val_set),
            "batch_size": TRAIN_BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "temperature": TEMPERATURE,
            "query_max_length": QUERY_MAX_LENGTH,
            "product_max_length": PRODUCT_MAX_LENGTH,
            "bf16": use_bf16,
            "best_epoch": best_epoch,
            "best_recall_at_10": best_recall,
            "history": history
        }

        with open(
            EXPERIMENT_DIR / "E14_dual_encoder_results.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(output, f, indent=4)

        print(f"\nEpoch runtime: {elapsed:.2f}s")

    # ==============================
    # Final summary
    # ==============================

    print("\n===== FINAL TRAINING SUMMARY =====")

    print("Pretrained BERT: 0.0225")
    print("Hybrid lexical retrieval: 0.4600")

    for result in history:

        print(
            f"Epoch {result['epoch']} | "
            f"Loss: {result['train_loss']:.4f} | "
            f"R@10: "
            f"{result['metrics']['Recall@10']:.4f} | "
            f"R@100: "
            f"{result['metrics']['Recall@100']:.4f} | "
            f"R@200: "
            f"{result['metrics']['Recall@200']:.4f}"
        )

    print("\nBest epoch:", best_epoch)
    print("Best Recall@10:", best_recall)
    print("Best model saved to:", SAVE_DIR)

    print(
        "\nTotal runtime:",
        round(time.time() - total_start, 2),
        "seconds"
    )

    print("\nDual encoder training completed!")

