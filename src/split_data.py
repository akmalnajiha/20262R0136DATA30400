
from collections import Counter
from sklearn.model_selection import train_test_split

from config import SEED, VAL_RATIO, set_seed
from preprocess import load_datasets


def create_validation_split(dataset):

    categories = [
        query["category_path"]
        for query in dataset
    ]

    train_set, val_set = train_test_split(
        dataset,
        test_size=VAL_RATIO,
        random_state=SEED,
        stratify=categories
    )

    return train_set, val_set


if __name__ == "__main__":

    set_seed()

    catalog, train, test = load_datasets()

    train_set, val_set = create_validation_split(train)

    train_items = {
        q["item_id"] for q in train_set
    }

    val_items = {
        q["item_id"] for q in val_set
    }

    train_categories = Counter(
        q["category_path"] for q in train_set
    )

    val_categories = Counter(
        q["category_path"] for q in val_set
    )

    print("===== VALIDATION SPLIT =====")

    print("Random seed:", SEED)
    print("Original training queries:", len(train))
    print("Training queries:", len(train_set))
    print("Validation queries:", len(val_set))

    print("\nTraining categories:", len(train_categories))
    print("Validation categories:", len(val_categories))

    print("\nOverlapping product IDs:",
          len(train_items & val_items))

    print("Missing validation categories:",
          len(set(train_categories) - set(val_categories)))

    assert len(train_set) + len(val_set) == len(train)
    assert len(train_items & val_items) == 0

    print("\nValidation split completed successfully!")

