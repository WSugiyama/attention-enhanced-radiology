"""
Model architectures for the baseline vs. attention-enhanced ablation study.

Both models share a frozen, ImageNet-pretrained DenseNet121 backbone. The
attention variant adds a Multi-Scale Spatial Attention (MSSA) block that
fuses two intermediate backbone feature maps (denseblock3 and denseblock4
outputs) via a transformer-style self-attention layer, then concatenates the
result with the backbone's global-average-pooled features before the final
classifier head.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

from src.augmentation import get_lightweight_augmentation

# NOTE on resolution: the source notebook this repo is derived from was
# inconsistent about input resolution -- the filename/some cells referenced
# 224x224, but the model builder actually used to produce the results in
# results/ was hard-coded to 128x128, with the attention block's token counts
# (64, 16) hard-coded to match. That's the kind of notebook drift that's easy
# to introduce during iterative Colab experimentation and easy to miss.
#
# Two changes were made here to fix it properly rather than just document it:
#   1. MultiScaleSpatialAttention now derives its token counts from the
#      actual backbone feature map shapes at `build()` time instead of
#      hard-coding them, so it works correctly at any IMAGE_SIZE.
#   2. IMAGE_SIZE below is set to 128 to match the configuration that
#      actually produced the reported results.
IMAGE_SIZE = 128
NUM_PATHOLOGIES = 14


class MultiScaleSpatialAttention(layers.Layer):
    """
    Fuses a mid-level feature map (h3) and a high-level feature map (h4) from
    the backbone via multi-head self-attention over a joint token sequence.

    h3 is projected to `token_dim` channels and downsampled to match h4's
    spatial resolution, both are flattened into tokens with learned
    positional embeddings, concatenated, and passed through one
    self-attention block with residual connections. The pooled output mixes
    mean (global context) and max (peak/localized signal) statistics over
    the token sequence, returning a [batch, 2 * token_dim] vector.

    Token counts are derived from the actual input feature map shapes in
    `build()`, so this works for any backbone input resolution.
    """

    def __init__(self, token_dim=1024, num_heads=8, dropout_rate=0.3, **kwargs):
        super().__init__(**kwargs)
        self.token_dim = token_dim
        self.num_heads = num_heads

        self.dropout = layers.Dropout(dropout_rate)
        self.proj_b3 = layers.Conv2D(filters=token_dim, kernel_size=1, padding="same")
        self.downsample_b3 = layers.MaxPool2D(pool_size=(2, 2), strides=(2, 2))
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=token_dim // num_heads)
        self.layer_norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layer_norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.out_proj = layers.Dense(token_dim)

    def build(self, input_shape):
        h3_shape, h4_shape = input_shape
        # h3 gets downsampled 2x by `downsample_b3` before tokenization.
        self._h3_tokens = (h3_shape[1] // 2) * (h3_shape[2] // 2)
        self._h4_tokens = h4_shape[1] * h4_shape[2]

        self.pos_embedding_t3 = self.add_weight(
            name="pos_embedding_t3", shape=(1, self._h3_tokens, self.token_dim),
            initializer="random_normal", trainable=True,
        )
        self.pos_embedding_t4 = self.add_weight(
            name="pos_embedding_t4", shape=(1, self._h4_tokens, self.token_dim),
            initializer="random_normal", trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        h3, h4 = inputs
        h3_aligned = self.downsample_b3(self.proj_b3(h3))

        b = tf.shape(h3_aligned)[0]
        t3 = tf.reshape(h3_aligned, [b, self._h3_tokens, self.token_dim]) + self.pos_embedding_t3
        t4 = tf.reshape(h4, [b, self._h4_tokens, self.token_dim]) + self.pos_embedding_t4

        z = tf.concat([t3, t4], axis=1)  # [B, h3_tokens + h4_tokens, token_dim]

        attn_out = self.dropout(self.mha(query=z, value=z, key=z))
        z = self.layer_norm1(attn_out + z)

        proj_out = self.out_proj(z)
        z = self.layer_norm2(proj_out + z)

        z_mean = tf.reduce_mean(z, axis=1)
        z_max = tf.reduce_max(z, axis=1)
        return tf.concat([z_mean, z_max], axis=-1)  # [B, 2 * token_dim]


def _build_backbone(inputs, image_size, use_augmentation):
    x = inputs
    if use_augmentation:
        x = get_lightweight_augmentation()(x)

    backbone = tf.keras.applications.DenseNet121(
        include_top=False,
        weights="imagenet",
        input_tensor=x,
        input_shape=(image_size, image_size, 3),
        pooling="avg",
    )
    backbone.trainable = False
    return backbone


def build_baseline_densenet(num_classes=NUM_PATHOLOGIES, image_size=IMAGE_SIZE, use_augmentation=False):
    """Frozen DenseNet121 backbone + linear classifier head. No attention."""
    inputs = layers.Input(shape=(image_size, image_size, 3))
    backbone = _build_backbone(inputs, image_size, use_augmentation)
    logits = layers.Dense(num_classes, activation=None, name="classifier")(backbone.output)
    return models.Model(inputs=inputs, outputs=logits, name="BaselineDenseNet121")


def build_attention_enhanced_densenet(num_classes=NUM_PATHOLOGIES, image_size=IMAGE_SIZE, use_augmentation=False):
    """Frozen DenseNet121 backbone + MSSA attention block, concatenated with
    the backbone's global-average-pooled features, feeding a linear classifier."""
    inputs = layers.Input(shape=(image_size, image_size, 3))
    backbone = _build_backbone(inputs, image_size, use_augmentation)

    h3 = backbone.get_layer("pool3_conv").output  # pre-transition-3 feature map
    h4 = backbone.get_layer("relu").output         # final backbone feature map

    mssa = MultiScaleSpatialAttention(token_dim=1024, num_heads=8, name="mssa_block")
    f_fused = mssa([h3, h4])

    # Down-scale the attention branch before fusing with the backbone's own
    # global context, so early training doesn't let a randomly-initialized
    # attention block dominate the (already ImageNet-informative) backbone
    # signal.
    f_fused_scaled = layers.Lambda(lambda x: x * 0.5)(f_fused)
    combined = layers.Concatenate()([f_fused_scaled, backbone.output])

    logits = layers.Dense(num_classes, activation=None, name="classifier")(combined)
    return models.Model(inputs=inputs, outputs=logits, name="AttentionEnhancedDenseNetWithSkip")
