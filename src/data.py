"""Dataset loading, class counting, and label-aware data augmentation."""

from pathlib import Path
from typing import Dict, Tuple

import tensorflow as tf

IMG_SIZE: Tuple[int, int] = (96, 96)
NUM_CLASSES: int = 5
ACTION_NAMES = [
    "0: Do nothing",
    "1: Steer left",
    "2: Steer right",
    "3: Gas",
    "4: Brake",
]


def count_class_distribution(directory: Path, num_classes: int = NUM_CLASSES) -> Dict[int, int]:
    """Count PNG images per class subdirectory (0..num_classes-1)."""
    counts: Dict[int, int] = {}
    for cls in range(num_classes):
        subfolder = Path(directory) / str(cls)
        if not subfolder.is_dir():
            raise FileNotFoundError(f"Expected class folder not found: {subfolder}")
        counts[cls] = sum(1 for p in subfolder.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    return counts


def flip_horizontal_and_swap_steering(image: tf.Tensor, label: tf.Tensor, flip_mask: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Apply horizontal flip according to `flip_mask` and swap left (1) / right (2) labels."""
    flipped_images = tf.image.flip_left_right(image)
    if image.shape.rank == 4:
        mask = tf.reshape(flip_mask, [-1, 1, 1, 1])
    else:
        mask = flip_mask
    out_image = tf.where(mask, flipped_images, image)

    swapped_label = tf.where(
        tf.equal(label, 1),
        tf.cast(2, label.dtype),
        tf.where(tf.equal(label, 2), tf.cast(1, label.dtype), label),
    )
    out_label = tf.where(flip_mask, swapped_label, label)
    return out_image, out_label


def random_flip_with_label(image: tf.Tensor, label: tf.Tensor, prob: float = 0.5) -> Tuple[tf.Tensor, tf.Tensor]:
    """Randomly flip images horizontally and swap steer-left (1) and steer-right (2) labels."""
    flip_mask = tf.random.uniform(shape=tf.shape(label), minval=0.0, maxval=1.0) < prob
    return flip_horizontal_and_swap_steering(image, label, flip_mask)


def build_augmentation_layer() -> tf.keras.Sequential:
    """Build photometric/geometric augmentations that preserve steering direction labels."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomBrightness(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )


def load_datasets(
    dataset_path: Path,
    img_size: Tuple[int, int] = IMG_SIZE,
    batch_size: int = 32,
    seed: int = 42,
    val_split: float = 0.2,
):
    """Load train, validation, and test tf.data.Dataset pipelines."""
    dataset_path = Path(dataset_path)
    train_dir = dataset_path / "train"
    test_dir = dataset_path / "test"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset must contain 'train/' and 'test/' directories under {dataset_path}"
        )

    train_counts = count_class_distribution(train_dir)
    test_counts = count_class_distribution(test_dir)

    train_raw = tf.keras.preprocessing.image_dataset_from_directory(
        str(train_dir),
        labels="inferred",
        label_mode="int",
        color_mode="rgb",
        batch_size=batch_size,
        image_size=img_size,
        shuffle=True,
        seed=seed,
        validation_split=val_split,
        subset="training",
    )

    val_raw = tf.keras.preprocessing.image_dataset_from_directory(
        str(train_dir),
        labels="inferred",
        label_mode="int",
        color_mode="rgb",
        batch_size=batch_size,
        image_size=img_size,
        shuffle=True,
        seed=seed,
        validation_split=val_split,
        subset="validation",
    )

    test_raw = tf.keras.preprocessing.image_dataset_from_directory(
        str(test_dir),
        labels="inferred",
        label_mode="int",
        color_mode="rgb",
        batch_size=batch_size,
        image_size=img_size,
        shuffle=False,
    )

    class_names = list(train_raw.class_names)
    split_counts = {
        "train": len(train_raw.file_paths),
        "val": len(val_raw.file_paths),
        "test": len(test_raw.file_paths),
        "train_per_class": train_counts,
        "test_per_class": test_counts,
    }

    augmentation = build_augmentation_layer()
    rescaling = tf.keras.layers.Rescaling(1.0 / 255.0)

    def augment_and_scale(image, label):
        image, label = random_flip_with_label(image, label)
        image = augmentation(image, training=True)
        image = rescaling(image)
        return image, label

    def scale_only(image, label):
        return rescaling(image), label

    train_ds = train_raw.map(augment_and_scale, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val_ds = val_raw.map(scale_only, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    test_ds = test_raw.map(scale_only, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names, split_counts
