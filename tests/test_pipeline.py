"""Unit tests for data augmentation, model creation, and plotting utilities."""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import count_class_distribution, flip_horizontal_and_swap_steering  # noqa: E402
from src.evaluation import plot_confusion_matrix  # noqa: E402
from src.models import create_alexnet_like, create_simple_cnn  # noqa: E402


def test_flip_horizontal_swaps_steering_labels_only():
    # Batch of 5 images (96x96x3), each distinct along the x-axis
    imgs = np.zeros((5, 4, 4, 3), dtype=np.float32)
    imgs[:, :, 0, :] = 1.0  # Left edge is bright
    labels = tf.constant([0, 1, 2, 3, 4], dtype=tf.int32)
    flip_mask = tf.constant([True, True, True, True, True], dtype=tf.bool)

    out_imgs, out_labels = flip_horizontal_and_swap_steering(tf.constant(imgs), labels, flip_mask)
    np.testing.assert_array_equal(out_labels.numpy(), [0, 2, 1, 3, 4])
    # Left edge moved to right edge
    np.testing.assert_allclose(out_imgs.numpy()[:, :, -1, :], 1.0)
    np.testing.assert_allclose(out_imgs.numpy()[:, :, 0, :], 0.0)


def test_flip_horizontal_respects_false_mask():
    imgs = np.zeros((2, 4, 4, 3), dtype=np.float32)
    imgs[:, :, 0, :] = 1.0
    labels = tf.constant([1, 2], dtype=tf.int32)
    flip_mask = tf.constant([True, False], dtype=tf.bool)

    out_imgs, out_labels = flip_horizontal_and_swap_steering(tf.constant(imgs), labels, flip_mask)
    np.testing.assert_array_equal(out_labels.numpy(), [2, 2])
    np.testing.assert_allclose(out_imgs.numpy()[0, :, -1, :], 1.0)
    np.testing.assert_allclose(out_imgs.numpy()[1, :, 0, :], 1.0)


def test_simple_cnn_forward_shape():
    model = create_simple_cnn(lr=1e-3, dropout=0.3, l2_reg=1e-4)
    x = tf.random.uniform((2, 96, 96, 3))
    y = model(x, training=False)
    assert y.shape == (2, 5)
    np.testing.assert_allclose(tf.reduce_sum(y, axis=1).numpy(), [1.0, 1.0], atol=1e-5)


def test_alexnet_like_forward_shape_adam_and_sgd():
    for use_sgd in (False, True):
        model = create_alexnet_like(lr=1e-3, dropout=0.5, use_sgd=use_sgd)
        x = tf.random.uniform((2, 96, 96, 3))
        y = model(x, training=False)
        assert y.shape == (2, 5)
        np.testing.assert_allclose(tf.reduce_sum(y, axis=1).numpy(), [1.0, 1.0], atol=1e-5)


def test_count_class_distribution(tmp_path):
    for cls in range(5):
        d = tmp_path / str(cls)
        d.mkdir()
        for i in range(cls + 1):
            (d / f"img_{i}.png").write_bytes(b"png")
        (d / "ignore.txt").write_text("not an image")

    counts = count_class_distribution(tmp_path)
    assert counts == {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}


def test_plot_confusion_matrix_saves_file(tmp_path):
    cm = np.eye(5, dtype=int) * 10
    out_file = tmp_path / "cm.png"
    plot_confusion_matrix(cm, classes=["0", "1", "2", "3", "4"], output_path=out_file, show=False)
    assert out_file.is_file() and out_file.stat().st_size > 0
