
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

files = [
    "catalog.json",
    "train_gold.json",
    "test_queries.json"
]

for filename in files:
    print(f"\n===== {filename} =====")

    with open(DATA_DIR / filename, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("Data type:", type(data).__name__)
    print("Total entries:", len(data))

    if isinstance(data, list) and data:
        first = data[0]

        if isinstance(first, dict):
            print("Fields:", list(first.keys()))

            for key, value in first.items():
                print(f"  {key}: {type(value).__name__}")

    elif isinstance(data, dict):
        first = next(iter(data.values()), None)
        print("Entry type:", type(first).__name__)

        if isinstance(first, dict):
            print("Fields:", list(first.keys()))



from collections import Counter
import numpy as np

# Load datasets
with open(DATA_DIR / "catalog.json", encoding="utf-8") as f:
    catalog = json.load(f)

with open(DATA_DIR / "train_gold.json", encoding="utf-8") as f:
    train = json.load(f)

with open(DATA_DIR / "test_queries.json", encoding="utf-8") as f:
    test = json.load(f)

# 1. Catalog analysis
print("\n===== CATALOG ANALYSIS =====")

catalog_ids = [p["item_id"] for p in catalog]
catalog_id_set = set(catalog_ids)

print("Unique product IDs:", len(catalog_id_set))
print("Duplicate product IDs:", len(catalog_ids) - len(catalog_id_set))

for field in ["title", "store", "features", "description"]:
    values = [p.get(field) or "" for p in catalog]
    missing = sum(not v.strip() for v in values)
    lengths = [len(v.split()) for v in values]

    print(f"\nField: {field}")
    print("Missing or empty:", missing)
    print("Average word count:", round(np.mean(lengths), 2))
    print("Maximum word count:", max(lengths))

# 2. Training labels
print("\n===== TRAINING LABEL ANALYSIS =====")

train_ids = [q["item_id"] for q in train]
train_counts = Counter(train_ids)

print("Unique training products:", len(train_counts))
print("Repeated product instances:",
      len(train_ids) - len(train_counts))
print("Maximum queries per product:", max(train_counts.values()))
print("Labels missing from catalog:",
      sum(i not in catalog_id_set for i in train_ids))
print("Training catalog coverage:",
      round(len(set(train_ids) & catalog_id_set)
            / len(catalog_id_set) * 100, 2), "%")

# 3. Category analysis
print("\n===== CATEGORY ANALYSIS =====")

categories = Counter(q["category_path"] for q in train)

print("Unique training categories:", len(categories))
print("Largest category size:", max(categories.values()))
print("Smallest category size:", min(categories.values()))
print("Average instances per category:",
      round(np.mean(list(categories.values())), 2))

# 4. Review structure
print("\n===== REVIEW STRUCTURE =====")

for name, dataset in [("Train", train), ("Test", test)]:
    review_counts = [len(q["reviews"]) for q in dataset]

    print(f"\n{name}:")
    print("Review count distribution:", dict(Counter(review_counts)))

    first_review = next(
        (r for q in dataset for r in q["reviews"]), None
    )
    print("Individual review type:", type(first_review).__name__)

    if isinstance(first_review, dict):
        print("Review fields:", list(first_review.keys()))

        for key, value in first_review.items():
            print(f"  {key}: {type(value).__name__}")

    elif isinstance(first_review, str):
        lengths = [
            len(r.split())
            for q in dataset
            for r in q["reviews"]
            if isinstance(r, str)
        ]

        print("Average words per review:",
              round(np.mean(lengths), 2))
        print("Maximum words per review:", max(lengths))
        print("Empty reviews:", sum(n == 0 for n in lengths))


# 5. Review text analysis
print("\n===== REVIEW TEXT ANALYSIS =====")

for name, dataset in [("Train", train), ("Test", test)]:

    review_lengths = []
    query_lengths = []
    ratings = []
    helpful_votes = []
    verified = []

    for q in dataset:
        total_words = 0

        for review in q["reviews"]:
            text = review.get("text") or ""
            length = len(text.split())

            review_lengths.append(length)
            total_words += length

            ratings.append(review["rating"])
            helpful_votes.append(review["helpful_vote"])
            verified.append(review["verified_purchase"])

        query_lengths.append(total_words)

    print(f"\n===== {name.upper()} =====")
    print("Total reviews:", len(review_lengths))
    print("Empty reviews:", sum(n == 0 for n in review_lengths))

    print("\nReview word count:")
    print("Mean:", round(np.mean(review_lengths), 2))
    print("Median:", np.median(review_lengths))
    print("90th percentile:", np.percentile(review_lengths, 90))
    print("95th percentile:", np.percentile(review_lengths, 95))
    print("Maximum:", max(review_lengths))

    print("\nCombined query word count:")
    print("Mean:", round(np.mean(query_lengths), 2))
    print("Median:", np.median(query_lengths))
    print("90th percentile:", np.percentile(query_lengths, 90))
    print("95th percentile:", np.percentile(query_lengths, 95))
    print("Maximum:", max(query_lengths))

    print("\nReview metadata:")
    print("Rating distribution:", dict(sorted(Counter(ratings).items())))
    print("Average helpful votes:", round(np.mean(helpful_votes), 2))
    print("Maximum helpful votes:", max(helpful_votes))
    print("Verified purchase percentage:",
          round(np.mean(verified) * 100, 2))
