"""Evaluation metrics and visualization helpers."""

import itertools
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def _finalize_figure(fig: plt.Figure, output_path: Optional[Path], show: bool) -> None:
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def evaluate_model(model: tf.keras.Model, dataset: tf.data.Dataset, class_names: List[str]) -> Dict[str, Any]:
    """Evaluate a compiled Keras model in a single pass and compute test metrics."""
    loss, acc = model.evaluate(dataset, verbose=0)

    all_preds = []
    all_labels = []
    for img_batch, lbl_batch in dataset:
        probs = model(img_batch, training=False).numpy()
        all_preds.append(np.argmax(probs, axis=1))
        all_labels.append(lbl_batch.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report_str = classification_report(
        y_true, y_pred, digits=4, target_names=class_names, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, output_dict=True, target_names=class_names, zero_division=0
    )

    return {
        "loss": float(loss),
        "accuracy": float(acc),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "confusion_matrix": cm,
        "report_str": report_str,
        "report_dict": report_dict,
        "y_pred": y_pred,
        "y_true": y_true,
    }


def plot_class_distribution(
    train_counts: Dict[int, int],
    test_counts: Dict[int, int],
    action_names: List[str],
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot train vs test class sample counts."""
    classes = sorted(train_counts.keys())
    train_vals = [train_counts[c] for c in classes]
    test_vals = [test_counts[c] for c in classes]

    x = np.arange(len(classes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width / 2, train_vals, width, label="Train (+Val)")
    ax.bar(x + width / 2, test_vals, width, label="Test")
    ax.set_xticks(x)
    ax.set_xticklabels(action_names, rotation=15, ha="right")
    ax.set_ylabel("Number of Images")
    ax.set_title("Class Distribution (Train vs Test)")
    ax.legend()
    fig.tight_layout()
    _finalize_figure(fig, output_path, show)


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    title: str = "Confusion Matrix",
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot a confusion matrix heatmap using the provided `cm` matrix."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes, rotation=45)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(
            j,
            i,
            int(cm[i, j]),
            horizontalalignment="center",
            verticalalignment="center",
            color="white" if cm[i, j] > thresh else "black",
        )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    _finalize_figure(fig, output_path, show)


def plot_learning_curves(
    history: tf.keras.callbacks.History,
    approach_name: str,
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot training and validation accuracy/loss curves."""
    epochs = range(1, len(history.history["accuracy"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epochs, history.history["accuracy"], label="Train Acc")
    ax1.plot(epochs, history.history["val_accuracy"], label="Val Acc")
    ax1.set_title(f"{approach_name} - Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(epochs, history.history["loss"], label="Train Loss")
    ax2.plot(epochs, history.history["val_loss"], label="Val Loss")
    ax2.set_title(f"{approach_name} - Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    fig.suptitle(f"Training Curves - {approach_name}")
    fig.tight_layout()
    _finalize_figure(fig, output_path, show)


def plot_metrics_comparison(
    summary: Dict[str, Dict[str, float]],
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot grouped bar chart comparing Accuracy, Precision, Recall, and F1 across approaches."""
    methods = list(summary.keys())
    accuracies = [summary[m]["accuracy"] for m in methods]
    precisions = [summary[m]["precision_macro"] for m in methods]
    recalls = [summary[m]["recall_macro"] for m in methods]
    f1s = [summary[m]["f1_macro"] for m in methods]

    x = np.arange(len(methods))
    width = 0.2

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 1.5 * width, accuracies, width, label="Accuracy")
    ax.bar(x - 0.5 * width, precisions, width, label="Precision (Macro)")
    ax.bar(x + 0.5 * width, recalls, width, label="Recall (Macro)")
    ax.bar(x + 1.5 * width, f1s, width, label="F1 Score (Macro)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Comparison of Test Metrics Between Approaches")
    ax.legend()
    fig.tight_layout()
    _finalize_figure(fig, output_path, show)


def plot_sample_predictions(
    model: tf.keras.Model,
    test_dir: Path,
    img_size,
    approach_name: str,
    num_show: int = 9,
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot a grid of sample test images with true vs predicted labels."""
    rescaling = tf.keras.layers.Rescaling(1.0 / 255.0)
    # Sample across classes evenly so predictions are informative rather than all class 0
    ds = (
        tf.keras.preprocessing.image_dataset_from_directory(
            str(test_dir),
            labels="inferred",
            label_mode="int",
            color_mode="rgb",
            batch_size=1,
            image_size=img_size,
            shuffle=True,
            seed=42,
        )
        .map(lambda img, lbl: (rescaling(img), lbl))
    )

    cols = 3
    rows = (num_show + cols - 1) // cols
    fig = plt.figure(figsize=(10, 3.3 * rows))
    for i, (img, lbl) in enumerate(ds.take(num_show)):
        ax = fig.add_subplot(rows, cols, i + 1)
        ax.imshow(tf.squeeze(img).numpy())
        probs = model(img, training=False).numpy()
        pred_class = int(np.argmax(probs[0]))
        true_class = int(lbl[0].numpy())
        ax.set_title(f"True: {true_class} / Pred: {pred_class}")
        ax.axis("off")

    fig.suptitle(f"Sample Test Predictions - {approach_name}")
    fig.tight_layout()
    _finalize_figure(fig, output_path, show)
