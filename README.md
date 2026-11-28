# ML Car Racing — Action Classification with CNNs

Supervised image classification of `96x96` RGB frames from the Box2D **CarRacing** environment into five discrete driving actions using TensorFlow/Keras.

## Overview

Given a single `96x96x3` RGB frame from the racing simulator, the models predict one of five driving actions:

| Class | Action | Train + Val | Test |
| :---: | :--- | :---: | :---: |
| `0` | Do nothing | 1,000 | 133 |
| `1` | Steer left | 1,500 | 275 |
| `2` | Steer right | 1,500 | 406 |
| `3` | Gas | 2,000 | 1,896 |
| `4` | Brake | 369 | 39 |
| **Total** | | **6,369** (`5,096` train / `1,273` val) | **2,749** |

![Class Distribution](results/class_distribution.png)

## Methodology

### Preprocessing & Label-Aware Data Augmentation
- Images are split `80% / 20%` (`seed=42`) into training and validation sets from `dataset/train/`, with `dataset/test/` held out for final evaluation.
- Pixel values are normalized to `[0, 1]`.
- Training images use **label-aware horizontal flipping** (`src/data.py:flip_horizontal_and_swap_steering`), which swaps `1: Steer left` and `2: Steer right` labels whenever an image is mirrored, alongside random rotation, zoom, brightness, and contrast perturbations.

### Model Architectures & Hyperparameter Search
1. **Approach #1 — Simple CNN (`src/models.py:create_simple_cnn`)**
   - 3 convolutional blocks (`Conv2D(32/64/128)` + `MaxPooling2D`), `Flatten`, `Dense(256)` + `Dropout`, `Dense(5, softmax)`.
   - Grid search over `lr ∈ {1e-3, 1e-4}`, `dropout ∈ {0.3, 0.5}`, `l2_reg ∈ {0.0, 1e-4}` (10 epochs per trial), followed by retraining up to 30 epochs with `EarlyStopping` and `ReduceLROnPlateau`.
2. **Approach #2 — Deeper AlexNet-Inspired CNN (`src/models.py:create_alexnet_like`)**
   - 3 double-conv blocks (`2×Conv2D(64/128/256)` + `MaxPooling2D` + `BatchNormalization`), `Flatten`, `Dense(512)` + `Dropout`, `Dense(256)` + `Dropout`, `Dense(5, softmax)`.
   - Grid search over `lr ∈ {1e-3, 1e-4}`, `dropout ∈ {0.3, 0.5}`, `use_sgd ∈ {False (Adam), True (SGD+momentum)}`, followed by retraining up to 30 epochs with `EarlyStopping` and `ReduceLROnPlateau`.

## Results

Summary from `results/metrics.json` (`seed=42`):

| Approach | Best Hyperparameters | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Approach #1 (Simple CNN)** | `lr=1e-3, dropout=0.3, l2_reg=1e-4` | **0.6526** | 0.3933 | **0.4540** | 0.4104 |
| **Approach #2 (AlexNet-Like)** | `lr=1e-4, dropout=0.3, use_sgd=True` | 0.6464 | **0.4043** | 0.4529 | **0.4134** |

> **Note:** Both architectures perform strongly on majority classes (`Gas`, `Steer right`, `Steer left`) while struggling with the severely underrepresented `Brake` class (`369` training / `39` test samples). See [docs/report.pdf](docs/report.pdf) for the full project report.

| Metrics Comparison | Sample Predictions |
| :---: | :---: |
| ![Metrics Comparison](results/metrics_comparison.png) | ![Sample Predictions](results/sample_predictions.png) |

| Approach #1 Confusion Matrix | Approach #2 Confusion Matrix |
| :---: | :---: |
| ![Approach 1 CM](results/approach1_confusion_matrix.png) | ![Approach 2 CM](results/approach2_confusion_matrix.png) |

## Repository Structure

```text
.
├── Dockerfile
├── README.md
├── build.sh
├── run.sh
├── rungpu.sh
├── requirements.txt
├── dataset/
│   ├── train/0..4/
│   └── test/0..4/
├── docs/
│   └── report.pdf
├── notebooks/
│   └── car_racing_cnn.ipynb
├── results/
│   ├── approach1_confusion_matrix.png
│   ├── approach1_training_curves.png
│   ├── approach2_confusion_matrix.png
│   ├── approach2_training_curves.png
│   ├── class_distribution.png
│   ├── metrics.json
│   ├── metrics_comparison.png
│   └── sample_predictions.png
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── evaluation.py
│   ├── models.py
│   └── train.py
└── tests/
    └── test_pipeline.py
```

## Getting Started

### Option 1: Docker (Recommended — GPU & CPU)

Build the image once:

```bash
./build.sh
```

Run tests and training on GPU (or use `./run.sh` for CPU-only):

```bash
./rungpu.sh pytest -v
./rungpu.sh python3 src/train.py
```

Launch Jupyter Notebook on `http://localhost:8888`:

```bash
./rungpu.sh
```

### Option 2: Local Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
python3 src/train.py
```

### CLI Options for `src/train.py`

```text
--data-dir PATH       Path to dataset directory (default: ./dataset)
--output-dir PATH     Path to save plots and metrics.json (default: ./results)
--search-epochs INT   Epochs per grid-search trial (default: 10)
--final-epochs INT    Max epochs for final retraining (default: 30)
--batch-size INT      Batch size (default: 32)
--seed INT            Random seed (default: 42)
--show                Display matplotlib figures interactively
```

## License

- **Code, Notebooks, Scripts, and Report**: Licensed under the [MIT License](LICENSE) (`Copyright (c) 2025 Christian Pizzuti`).
- **Dataset (`dataset/`)**: The `96x96` RGB frames were generated from the [Gymnasium Box2D CarRacing](https://gymnasium.farama.org/environments/box2d/car_racing/) environment and distributed as part of the *Machine Learning (2024/25)* coursework by Prof. Luca Iocchi. The dataset is not covered by the MIT License and is included solely for educational and reproducibility purposes.

