"""CNN model definitions and training callbacks for Car Racing classification."""

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, regularizers

from src.data import IMG_SIZE, NUM_CLASSES


def create_simple_cnn(
    img_size: Tuple[int, int] = IMG_SIZE,
    num_classes: int = NUM_CLASSES,
    lr: float = 1e-3,
    dropout: float = 0.3,
    l2_reg: float = 0.0,
) -> tf.keras.Model:
    """Create Approach #1: 3-block baseline CNN with optional L2 regularization."""
    reg = regularizers.l2(l2_reg) if l2_reg else None

    model = models.Sequential(
        [
            layers.Input(shape=(img_size[0], img_size[1], 3)),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu", kernel_regularizer=reg),
            layers.MaxPooling2D(),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu", kernel_regularizer=reg),
            layers.MaxPooling2D(),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu", kernel_regularizer=reg),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(256, activation="relu", kernel_regularizer=reg),
            layers.Dropout(dropout),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="simple_cnn",
    )

    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def create_alexnet_like(
    img_size: Tuple[int, int] = IMG_SIZE,
    num_classes: int = NUM_CLASSES,
    lr: float = 1e-3,
    dropout: float = 0.5,
    use_sgd: bool = False,
) -> tf.keras.Model:
    """Create Approach #2: deeper AlexNet-inspired CNN with BatchNormalization."""
    model = models.Sequential(
        [
            layers.Input(shape=(img_size[0], img_size[1], 3)),
            # Block 1
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            # Block 2
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            # Block 3
            layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
            layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            # Classifier head
            layers.Flatten(),
            layers.Dense(512, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(256, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="alexnet_like_cnn",
    )

    opt = (
        optimizers.SGD(learning_rate=lr, momentum=0.9)
        if use_sgd
        else optimizers.Adam(learning_rate=lr)
    )
    model.compile(
        optimizer=opt,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_callbacks(patience_es: int = 5, patience_lr: int = 2):
    """Return EarlyStopping and ReduceLROnPlateau callbacks."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience_es,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience_lr,
            min_lr=1e-6,
        ),
    ]
