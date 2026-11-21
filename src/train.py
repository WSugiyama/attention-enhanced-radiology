"""
Controlled baseline-vs-attention training runs, sharing an identical data
pipeline, loss, optimizer, and callback configuration so any AUROC delta
between the two models can be attributed to the architecture change rather
than confounding training differences.
"""

import gc

import tensorflow as tf
from tensorflow.keras import optimizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.data_pipeline import get_tfrecord_dataset
from src.losses import MultiLabelFocalLoss
from src.models import IMAGE_SIZE, build_attention_enhanced_densenet, build_baseline_densenet

EPOCHS = 25
BATCH_SIZE = 16


def execute_controlled_experiment(
    model_type: str = "attention",
    train_len: int = None,
    use_augmentation: bool = True,
    image_size: int = IMAGE_SIZE,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
):
    """Trains either the 'baseline' or 'attention' model with matched hyperparameters."""
    print(f"\nRunning experiment: [{model_type.upper()}] | augmentation={use_augmentation}")

    if model_type == "baseline":
        model = build_baseline_densenet(image_size=image_size, use_augmentation=use_augmentation)
        checkpoint_path = "./checkpoints/best_densenet_baseline.keras"
    else:
        model = build_attention_enhanced_densenet(image_size=image_size, use_augmentation=use_augmentation)
        checkpoint_path = "./checkpoints/best_densenet_attention.keras"

    model.compile(
        optimizer=optimizers.AdamW(learning_rate=5e-5, weight_decay=1e-4),
        loss=MultiLabelFocalLoss(gamma=3.0, alpha=0.25),
        metrics=[tf.keras.metrics.AUC(name="auc", multi_label=True, from_logits=True)],
    )

    callbacks = [
        ModelCheckpoint(filepath=checkpoint_path, monitor="val_auc", mode="max", save_best_only=True, verbose=0),
        EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
    ]

    train_dataset = get_tfrecord_dataset("train_10k.tfrecord", batch_size=batch_size, is_training=True, total_epochs=epochs, image_size=image_size)
    val_dataset = get_tfrecord_dataset("val_10k.tfrecord", batch_size=batch_size, is_training=False, image_size=image_size)
    test_dataset = get_tfrecord_dataset("test_10k.tfrecord", batch_size=batch_size, is_training=False, image_size=image_size)

    steps_per_epoch = (train_len // batch_size) if train_len else None
    if steps_per_epoch is None:
        raise ValueError("train_len (number of training images) is required to compute steps_per_epoch.")

    model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
        verbose=1,
    )

    return model, test_dataset


def run_baseline_vs_attention(train_len: int, use_augmentation: bool = False):
    """Runs both experiments back-to-back with explicit GPU memory cleanup between them."""
    from src.evaluate import evaluate_auroc  # local import to avoid a circular import

    tf.keras.backend.clear_session()
    gc.collect()

    baseline_model, test_dataset = execute_controlled_experiment("baseline", train_len, use_augmentation)
    baseline_scores = evaluate_auroc(baseline_model, test_dataset)

    del baseline_model, test_dataset
    tf.keras.backend.clear_session()
    gc.collect()

    attention_model, test_dataset = execute_controlled_experiment("attention", train_len, use_augmentation)
    attention_scores = evaluate_auroc(attention_model, test_dataset)

    del attention_model, test_dataset
    tf.keras.backend.clear_session()
    gc.collect()

    return baseline_scores, attention_scores
