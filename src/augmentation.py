"""Lightweight, GPU-resident data augmentation for chest X-rays."""

import tensorflow as tf
from tensorflow.keras import layers


def get_lightweight_augmentation() -> tf.keras.Sequential:
    """
    Vectorized Keras augmentation layer, applied on-device to avoid CPU
    bottlenecks. Horizontal flip is valid here because chest X-rays are
    approximately bilaterally symmetric; small translation/zoom jitter adds
    positional robustness without distorting pathology-relevant anatomy.
    """
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomTranslation(height_factor=0.05, width_factor=0.05),
            layers.RandomZoom(height_factor=0.05),
        ],
        name="lightweight_augmentation",
    )
