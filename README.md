# GCT-KAN

PyTorch implementation of **Gated Cross-Task Kolmogorov–Arnold Network (GCT-KAN)** for joint prediction of two residential electricity-use indicators from pre-intervention smart meter data. The model uses 11 demand statistics derived from 28 days of half-hourly load measurements.

## Repository Structure

```text
GCT-KAN/
├── datasets/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── requirements.txt
├── train.py
└── README.md
```

`train.py` contains feature extraction, the model, training, and validation. Running it creates a timestamped experiment directory under `outputs/`.

## Installation

Open a terminal in the repository root and create or activate a Python environment. Install the packages imported by the training script:

```bash
python -m pip install torch numpy pandas scikit-learn tqdm
```

The script checks CUDA availability and falls back to CPU when it cannot use a GPU.

## Dataset

The default experiment reads `datasets/train.csv` (2,249 households) and `datasets/val.csv` (482 households). Keep the supplied splits and column names when reproducing the experiment. The repository also contains `test.csv`, which is reserved for separate evaluation.

| Columns | Role |
| --- | --- |
| `Meter_ID` | Household identifier used for data checks and tracking |
| `Day01_Slot01` through `Day28_Slot48` | 1,344 pre-intervention load measurements per household, arranged as 28 days of 48 half-hour slots |
| `P1_Peak_Load` | P1 regression target for peak load |
| `P8_Night_Energy_Share` | P8 regression target for the share of electricity use at night |

Model inputs consist of two daily energy statistics and three statistics each for peak, daytime, and nighttime usage.

## Method Overview

- **Shared KAN encoder.** A KAN layer combines a base activation branch with a B-spline branch to encode historical load statistics.
- **Task-specific branches.** Separate branches derive features for P1 and P8 from the shared representation.
- **Bidirectional cross-task gating.** A learned gate in each direction controls how much information is transferred from one task branch to the other.
- **Regression heads.** Two separate heads produce the P1 and P8 predictions.

## Training and Evaluation

```bash
python train.py
```

For each seed, the script selects the training duration using an internal split of the training set, retrains on the full training set for the selected number of epochs, and evaluates on the supplied validation set. MAE and RMSE are computed on the original target scale. MAPE is reported as a percentage over samples with nonzero true values.

Each run saves these files under `outputs/GCT_KAN_V1_<timestamp>/`:

| File | Contents |
| --- | --- |
| `metrics_by_seed.csv` | Validation metrics for each seed and target |
| `metrics_summary.csv` | Mean and sample standard deviation of metrics across seeds |
| `val_predictions.csv` | Household-level validation predictions for each seed |
| `gate_statistics.csv`, `resident_gates.csv` | Cross-task gate summaries and household-level gate values |
| `model_seed_<seed>.pth` | Trained checkpoint for each seed |
| `train.py` | Snapshot of the training script used for the run |

## Reproducibility

The default seeds are `42`, `123`, `2025`, `3407`, and `2026`. Training uses AdamW with a batch size of 64 and an initial learning rate of `0.001`. The internal validation split uses 15% of the training set. Early stopping has a patience of 100 epochs and an upper limit of 1,000 epochs. These settings are defined at the top of `train.py`.
