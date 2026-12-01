
import json
import re
import html
import unicodedata

from config import (
    CATALOG_PATH,
    TRAIN_PATH,
    TEST_PATH,
    set_seed
)


# ==============================
# Load JSON data
# ==============================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_datasets():
    catalog = load_json(CATALOG_PATH)
    train = load_json(TRAIN_PATH)
    test = load_json(TEST_PATH)

    return catalog, train, test


# ==============================
# Text cleaning
# ==============================

def clean_text(text):
    if not text:
        return ""

    text = str(text)

    # Decode HTML entities
    text = html.unescape(text)

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Remove HTML tags
    text = re.sub(r"</?[a-zA-Z][^<>]*>", " ", text)

    # Convert to lowercase
    text = text.lower()

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==============================
# Product document construction
# ==============================

def build_product_text(product):
    title = clean_text(product.get("title", ""))
    store = clean_text(product.get("store", ""))
    features = clean_text(product.get("features", ""))
    description = clean_text(product.get("description", ""))

    fields = [
        title,
        store,
        features,
        description
    ]

    return " ".join(field for field in fields if field)


def prepare_catalog(catalog):
    item_ids = []
    documents = []

    for product in catalog:
        item_ids.append(product["item_id"])
        documents.append(build_product_text(product))

    return item_ids, documents


# ==============================
# Query construction
# ==============================

def build_query_text(query):
    reviews = query.get("reviews", [])

    review_texts = [
        clean_text(review.get("text", ""))
        for review in reviews
    ]

    return " ".join(text for text in review_texts if text)


def prepare_queries(dataset):
    query_ids = []
    query_texts = []

    for query in dataset:
        query_ids.append(query["query_id"])
        query_texts.append(build_query_text(query))

    return query_ids, query_texts


# ==============================
# Verification
# ==============================

if __name__ == "__main__":
    set_seed()

    catalog, train, test = load_datasets()

    item_ids, product_docs = prepare_catalog(catalog)

    train_ids, train_texts = prepare_queries(train)

    test_ids, test_texts = prepare_queries(test)

    print("===== PREPROCESSING RESULTS =====")

    print("Product documents:", len(product_docs))
    print("Training queries:", len(train_texts))
    print("Test queries:", len(test_texts))

    print("\nEmpty product documents:",
          sum(not text for text in product_docs))

    print("Empty training queries:",
          sum(not text for text in train_texts))

    print("Empty test queries:",
          sum(not text for text in test_texts))

    print("\nAverage product document words:",
          round(sum(len(t.split()) for t in product_docs)
                / len(product_docs), 2))

    print("Average training query words:",
          round(sum(len(t.split()) for t in train_texts)
                / len(train_texts), 2))

    print("Average test query words:",
          round(sum(len(t.split()) for t in test_texts)
                / len(test_texts), 2))

    print("\nPreprocessing completed successfully!")
