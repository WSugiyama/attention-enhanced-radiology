"""Multi-label focal loss for imbalanced medical imaging classification."""

import tensorflow as tf
from tensorflow.keras import losses


class MultiLabelFocalLoss(losses.Loss):
    """
    Sigmoid focal loss, summed across labels then averaged over the batch.
    Down-weights easy (well-classified) examples via `(1 - p_t)^gamma`, and
    re-balances positive/negative contribution via `alpha` -- useful here
    since most of the 14 pathologies are rare relative to "no finding".

    Args:
        gamma: focusing parameter; higher values focus more on hard examples.
        alpha: positive-class weighting factor.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25, name: str = "multi_label_focal_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.gamma = gamma
        self.alpha = alpha

    def call(self, y_true, y_logits):
        y_true = tf.cast(y_true, tf.float32)

        bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=y_logits)
        probs = tf.sigmoid(y_logits)

        p_t = y_true * probs + (1.0 - y_true) * (1.0 - probs)
        alpha_factor = y_true * self.alpha + (1.0 - y_true) * (1.0 - self.alpha)
        modulating_factor = tf.pow(1.0 - p_t, self.gamma)

        focal_loss = alpha_factor * modulating_factor * bce
        return tf.reduce_mean(tf.reduce_sum(focal_loss, axis=-1))
