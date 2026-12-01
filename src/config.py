
from pathlib import Path
import random
import numpy as np
import torch

# ==============================
# Project paths
# ==============================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
EXPERIMENT_DIR = ROOT_DIR / "experiments"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
SUBMISSION_DIR = ROOT_DIR / "submissions"

CATALOG_PATH = DATA_DIR / "catalog.json"
TRAIN_PATH = DATA_DIR / "train_gold.json"
TEST_PATH = DATA_DIR / "test_queries.json"
CATEGORY_PATH = DATA_DIR / "category_taxonomy.txt"

# ==============================
# Experiment configuration
# ==============================

SEED = 42
VAL_RATIO = 0.10
TOP_K = 10
BATCH_SIZE = 128

# ==============================
# Reproducibility
# ==============================

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ==============================
# Device configuration
# ==============================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Create output directories
for directory in [
    EXPERIMENT_DIR,
    CHECKPOINT_DIR,
    SUBMISSION_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    set_seed()

    print("Project root:", ROOT_DIR)
    print("Random seed:", SEED)
    print("Validation ratio:", VAL_RATIO)
    print("Top K:", TOP_K)
    print("Batch size:", BATCH_SIZE)
    print("Device:", DEVICE)
    print("Configuration ready!")
