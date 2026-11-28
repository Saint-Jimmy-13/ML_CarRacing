"""CLI entrypoint for training, hyperparameter search, and evaluation."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import tensorflow as tf

# Allow running as `python3 src/train.py` from repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import ACTION_NAMES, IMG_SIZE, load_datasets  # noqa: E402
from src.evaluation import (  # noqa: E402
    evaluate_model,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_learning_curves,
    plot_metrics_comparison,
    plot_sample_predictions,
)
from src.models import build_callbacks, create_alexnet_like, create_simple_cnn  # noqa: E402


def run_hyperparameter_search(
    approach_name: str,
    builder_fn,
    param_grid: List[Dict[str, Any]],
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    search_epochs: int,
) -> Tuple[Dict[str, Any], float, List[Dict[str, Any]]]:
    """Run grid search over `param_grid` and select config with highest peak val_accuracy."""
    best_val_acc = -1.0
    best_config: Dict[str, Any] = {}
    trials: List[Dict[str, Any]] = []

    for params in param_grid:
        model = builder_fn(**params)
        print(f"\n[{approach_name}] Testing: {params}")
        t0 = time.perf_counter()
        hist = model.fit(train_ds, validation_data=val_ds, epochs=search_epochs, verbose=0)
        elapsed = time.perf_counter() - t0
        peak_val_acc = float(max(hist.history["val_accuracy"]))
        final_val_acc = float(hist.history["val_accuracy"][-1])
        print(f" => Peak Val Acc: {peak_val_acc:.4f} (Final: {final_val_acc:.4f}, {elapsed:.1f}s)")

        trials.append(
            {
                "params": params,
                "peak_val_accuracy": peak_val_acc,
                "final_val_accuracy": final_val_acc,
                "seconds": round(elapsed, 2),
            }
        )
        if peak_val_acc > best_val_acc:
            best_val_acc = peak_val_acc
            best_config = params

    return best_config, best_val_acc, trials


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate CNN models on ML Car Racing.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "dataset", help="Path to dataset directory.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results", help="Path to save plots and metrics.")
    parser.add_argument("--search-epochs", type=int, default=10, help="Epochs per hyperparameter search trial.")
    parser.add_argument("--final-epochs", type=int, default=30, help="Max epochs for final retraining.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--show", action="store_true", help="Display plots interactively.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    print("TensorFlow version:", tf.__version__)
    print("GPUs available:", tf.config.list_physical_devices("GPU"))

    train_ds, val_ds, test_ds, class_names, split_counts = load_datasets(
        args.data_dir, img_size=IMG_SIZE, batch_size=args.batch_size, seed=args.seed
    )
    print(
        f"Samples -> Train: {split_counts['train']}, Val: {split_counts['val']}, Test: {split_counts['test']}"
    )
    print("Train+Val per class:", split_counts["train_per_class"])
    print("Test per class:", split_counts["test_per_class"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_class_distribution(
        split_counts["train_per_class"],
        split_counts["test_per_class"],
        ACTION_NAMES,
        output_path=args.output_dir / "class_distribution.png",
        show=args.show,
    )

    # Approach #1: Simple CNN
    grid_1 = [
        {"lr": lr, "dropout": dr, "l2_reg": l2}
        for lr in (1e-3, 1e-4)
        for dr in (0.3, 0.5)
        for l2 in (0.0, 1e-4)
    ]
    best_cfg_1, best_val_1, trials_1 = run_hyperparameter_search(
        "Approach #1", create_simple_cnn, grid_1, train_ds, val_ds, args.search_epochs
    )
    print(f"\nBest Config (Approach #1): {best_cfg_1}, Peak ValAcc={best_val_1:.4f}")

    model_1 = create_simple_cnn(**best_cfg_1)
    model_1.summary()
    t0 = time.perf_counter()
    hist_1 = model_1.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.final_epochs,
        callbacks=build_callbacks(),
        verbose=1,
    )
    train_time_1 = time.perf_counter() - t0
    eval_1 = evaluate_model(model_1, test_ds, class_names)
    print(f"\n[Approach #1] Test Loss={eval_1['loss']:.4f}, Test Acc={eval_1['accuracy']:.4f}")
    print(
        f" Precision={eval_1['precision_macro']:.4f}, "
        f"Recall={eval_1['recall_macro']:.4f}, F1={eval_1['f1_macro']:.4f}"
    )
    print("\nClassification Report (Approach #1):\n" + eval_1["report_str"])

    plot_confusion_matrix(
        eval_1["confusion_matrix"],
        classes=class_names,
        title="Approach #1 Confusion Matrix",
        output_path=args.output_dir / "approach1_confusion_matrix.png",
        show=args.show,
    )
    plot_learning_curves(
        hist_1,
        "Approach #1",
        output_path=args.output_dir / "approach1_training_curves.png",
        show=args.show,
    )

    # Approach #2: Deeper AlexNet-inspired CNN
    grid_2 = [
        {"lr": lr, "dropout": dr, "use_sgd": use_sgd}
        for lr in (1e-3, 1e-4)
        for dr in (0.3, 0.5)
        for use_sgd in (False, True)
    ]
    best_cfg_2, best_val_2, trials_2 = run_hyperparameter_search(
        "Approach #2", create_alexnet_like, grid_2, train_ds, val_ds, args.search_epochs
    )
    print(f"\nBest Config (Approach #2): {best_cfg_2}, Peak ValAcc={best_val_2:.4f}")

    model_2 = create_alexnet_like(**best_cfg_2)
    model_2.summary()
    t0 = time.perf_counter()
    hist_2 = model_2.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.final_epochs,
        callbacks=build_callbacks(),
        verbose=1,
    )
    train_time_2 = time.perf_counter() - t0
    eval_2 = evaluate_model(model_2, test_ds, class_names)
    print(f"\n[Approach #2] Test Loss={eval_2['loss']:.4f}, Test Acc={eval_2['accuracy']:.4f}")
    print(
        f" Precision={eval_2['precision_macro']:.4f}, "
        f"Recall={eval_2['recall_macro']:.4f}, F1={eval_2['f1_macro']:.4f}"
    )
    print("\nClassification Report (Approach #2):\n" + eval_2["report_str"])

    plot_confusion_matrix(
        eval_2["confusion_matrix"],
        classes=class_names,
        title="Approach #2 Confusion Matrix",
        output_path=args.output_dir / "approach2_confusion_matrix.png",
        show=args.show,
    )
    plot_learning_curves(
        hist_2,
        "Approach #2",
        output_path=args.output_dir / "approach2_training_curves.png",
        show=args.show,
    )

    # Comparison & Sample Predictions
    summary = {
        "Approach #1": {
            "accuracy": eval_1["accuracy"],
            "precision_macro": eval_1["precision_macro"],
            "recall_macro": eval_1["recall_macro"],
            "f1_macro": eval_1["f1_macro"],
        },
        "Approach #2": {
            "accuracy": eval_2["accuracy"],
            "precision_macro": eval_2["precision_macro"],
            "recall_macro": eval_2["recall_macro"],
            "f1_macro": eval_2["f1_macro"],
        },
    }
    plot_metrics_comparison(
        summary, output_path=args.output_dir / "metrics_comparison.png", show=args.show
    )

    if eval_2["accuracy"] > eval_1["accuracy"]:
        winner_model, winner_name = model_2, "Approach #2"
    else:
        winner_model, winner_name = model_1, "Approach #1"

    plot_sample_predictions(
        winner_model,
        args.data_dir / "test",
        IMG_SIZE,
        winner_name,
        output_path=args.output_dir / "sample_predictions.png",
        show=args.show,
    )

    metrics_payload = {
        "seed": args.seed,
        "dataset": split_counts,
        "approach_1": {
            "best_config": best_cfg_1,
            "best_search_val_accuracy": best_val_1,
            "search_trials": trials_1,
            "final_epochs_ran": len(hist_1.history["loss"]),
            "final_train_seconds": round(train_time_1, 2),
            "test_loss": eval_1["loss"],
            "test_accuracy": eval_1["accuracy"],
            "precision_macro": eval_1["precision_macro"],
            "recall_macro": eval_1["recall_macro"],
            "f1_macro": eval_1["f1_macro"],
            "confusion_matrix": eval_1["confusion_matrix"].tolist(),
            "classification_report": eval_1["report_dict"],
        },
        "approach_2": {
            "best_config": best_cfg_2,
            "best_search_val_accuracy": best_val_2,
            "search_trials": trials_2,
            "final_epochs_ran": len(hist_2.history["loss"]),
            "final_train_seconds": round(train_time_2, 2),
            "test_loss": eval_2["loss"],
            "test_accuracy": eval_2["accuracy"],
            "precision_macro": eval_2["precision_macro"],
            "recall_macro": eval_2["recall_macro"],
            "f1_macro": eval_2["f1_macro"],
            "confusion_matrix": eval_2["confusion_matrix"].tolist(),
            "classification_report": eval_2["report_dict"],
        },
        "best_overall": winner_name,
    }
    with open(args.output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\n======== FINAL COMPARISON ========")
    print(
        f"Approach #1 => Best Config: {best_cfg_1}, Test Acc={eval_1['accuracy']:.4f}, "
        f"Precision={eval_1['precision_macro']:.4f}, Recall={eval_1['recall_macro']:.4f}, F1={eval_1['f1_macro']:.4f}"
    )
    print(
        f"Approach #2 => Best Config: {best_cfg_2}, Test Acc={eval_2['accuracy']:.4f}, "
        f"Precision={eval_2['precision_macro']:.4f}, Recall={eval_2['recall_macro']:.4f}, F1={eval_2['f1_macro']:.4f}"
    )
    print(f"Saved plots and metrics.json to {args.output_dir}")


if __name__ == "__main__":
    main()
