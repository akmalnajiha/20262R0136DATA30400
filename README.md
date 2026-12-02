# DATA304 Final Project
## Review-to-Product Retrieval

This project retrieves the top 10 relevant products
from a catalog of 50,000 products using five reviews
as the input query.

## Final Results

- Best experiment: E24-A
- Validation Recall@10: 0.68850
- Kaggle public score: 0.70792
- Random seed: 42

## Dataset

- Product catalog: 50,000 products
- Labeled queries: 20,000
- Training queries: 18,000
- Validation queries: 2,000
- Test queries: 19,858

The validation split is generated using seed 42.
The original dataset is excluded from Git.

## Final Method

1. Word-level and character-level TF-IDF retrieval.
2. Supervised BERT dense retrieval.
3. Additional dense encoders E12 and E14.
4. Three weighted dense retrieval ensembles.
5. Expanded candidate union.
6. LightGBM LambdaRank with 58 features.
7. BERT cross-encoder reranking of the top 100.
8. Hybrid rank and normalized score fusion.
9. Final top-10 product predictions.

The winning configuration is documented in
configs/final_model.json.

## Final Fusion Parameters

| Parameter | Value |
|---|---:|
| RRF k | 5 |
| Rank cross-encoder weight | 0.43 |
| Score cross-encoder weight | 0.50 |
| Score mixture weight | 0.75 |

## Environment

The experiments were conducted on AWS SageMaker:

- Python 3.10.22
- NVIDIA L4 GPU
- CUDA 13.0
- PyTorch 2.12.1+cu130
- Transformers 4.51.3
- LightGBM 4.6.0
- NumPy 1.26.4
- scikit-learn 1.7.2

See requirements.txt for project dependencies and
environment/aws_environment.json for environment details.

Use a compatible CUDA-enabled PyTorch installation.
The original AWS environment contains unrelated
SageMaker SDK dependency conflicts.

## Dataset Setup

Place the original course-provided files in data/:

    data/catalog.json
    data/train_gold.json
    data/test_queries.json
    data/category_taxonomy.txt

The dataset and generated checkpoints are not
included in the Git repository.

## Reproduction From Scratch

Use a fresh project directory and a compatible
Python/CUDA environment with the required dataset.

Run the following commands in order:

    bash train_final.sh
    bash prepare_test.sh
    bash predict_final.sh

Training recreates the original retrieval models,
out-of-fold encoders, cross-encoder, improved dense
encoders, and enhanced LightGBM model.

The final prediction pipeline produces:

    submissions/optimized/E24_A/2024320321_final.csv

Full retraining requires substantial GPU computation
and storage. The complete sequence has been
documented but has not been independently rerun
from a clean environment.

## Exact Submission Verification

With the original saved test artifacts, run:

    python src/E25B_submit.py

The final score fusion was rerun successfully
and reproduced the winning CSV byte for byte.

Compare the generated CSV checksum with
configs/final_submission.sha256.

Reference SHA256:

    23aa69040eabcf49e9cefc8e6c0b2c9256e95a03f87b220a16974947a2be8041

## Experiment Results

| Experiment | Validation R@10 | Public Kaggle |
|---|---:|---:|
| E00 | 0.67250 | - |
| E01-E02 | 0.68000 | 0.69775 |
| E03 | 0.68300 | 0.69916 |
| E18-C | 0.68350 | - |
| E23 | 0.68600 | 0.70389 |
| E24-A | 0.68850 | 0.70792 |

Experiment scripts and recorded results are
retained in src/ and experiments/, respectively.

## Limitations

Repeated validation-based model selection may
introduce validation overfitting.

The public leaderboard score does not guarantee
equivalent private leaderboard performance.

Exact final fusion reproduction was verified.
Full clean-environment retraining and dependency
installation have not been independently verified.

## Pretrained Models and Reproduction Artifacts

The trained models and intermediate artifacts are
available at:

https://drive.google.com/drive/folders/1VP5NIRni_CJuVq523Hwvy0HNgO2x0JF2?usp=sharing

The folder contains:

- final_models.tar
- retrieval_resources.tar
- final_reproduction.tar
- SHA256SUMS.txt

Download the archives into the repository root
before following the instructions below.

Extract the archives from the repository root:

    tar -xf final_models.tar
    tar -xf retrieval_resources.tar
    tar -xf final_reproduction.tar

To reproduce the final submission from saved scores:

    python src/E25B_submit.py
    bash verify_final.sh

The saved artifacts support exact final fusion
reproduction without retraining.

### Additional Inference Dependencies

Download inference_dependencies.tar from the same
Google Drive folder and extract it:

    tar -xf inference_dependencies.tar

This archive contains additional feature resources,
cross-encoder caches and training feature metadata
required by the inference pipeline.

### Additional Inference Dependencies

Download inference_dependencies.tar from the same
Google Drive folder and extract it:

    tar -xf inference_dependencies.tar

This archive contains additional feature resources,
cross-encoder caches and training feature metadata
required by the inference pipeline.
