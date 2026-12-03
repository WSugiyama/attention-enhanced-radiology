# Copyright 2026 Wakana Sugiyama
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Controlled baseline-vs-attention training runs, sharing an identical data
pipeline, loss, optimizer, and callback configuration so any AUROC delta
between the two models can be attributed to the architecture change rather
than confounding training differences.
"""


import gc
import os

import numpy as np
from sklearn.metrics import roc_auc_score
import tensorflow as tf
from tensorflow.keras import optimizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.data_pipeline import PATHOLOGIES, get_tfrecord_dataset
from src.losses import MultiLabelFocalLoss
from src.models import IMAGE_SIZE, build_attention_enhanced_densenet, build_baseline_densenet

EPOCHS = 25
BATCH_SIZE = 16


def _apply_seed(seed: int | None):
    """Sets Python, NumPy, and TensorFlow RNG seeds when a seed is provided."""
    if seed is not None:
        tf.keras.utils.set_random_seed(seed)


def _scores_from_probs(y_true: np.ndarray, y_prob: np.ndarray, pathology_names=PATHOLOGIES) -> dict[str, float]:
    """Computes per-class AUROC from precollected ground-truth and probability arrays."""
    scores = {}
    for idx, name in enumerate(pathology_names):
        if y_true[:, idx].min() == y_true[:, idx].max():
            scores[name] = float("nan")
        else:
            scores[name] = float(roc_auc_score(y_true[:, idx], y_prob[:, idx]))
    return scores

def execute_controlled_experiment(
    model_type: str = "attention",
    train_len: int = None,
    use_augmentation: bool = True,
    image_size: int = IMAGE_SIZE,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    seed: int | None = None,
    data_dir: str = ".",
):
    """Trains either the 'baseline' or 'attention' model with matched hyperparameters."""
    _apply_seed(seed)
    print(f"\nRunning experiment: [{model_type.upper()}] | augmentation={use_augmentation} | seed={seed} | data_dir={data_dir}")

    if model_type == "baseline":
        model = build_baseline_densenet(image_size=image_size, use_augmentation=use_augmentation)
        checkpoint_path = "./checkpoints/best_densenet_baseline.keras"
    else:
        model = build_attention_enhanced_densenet(image_size=image_size, use_augmentation=use_augmentation)
        checkpoint_path = "./checkpoints/best_densenet_attention.keras"

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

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

    train_path = os.path.join(data_dir, "train_10k.tfrecord")
    val_path = os.path.join(data_dir, "val_10k.tfrecord")
    test_path = os.path.join(data_dir, "test_10k.tfrecord")

    train_dataset = get_tfrecord_dataset(
        train_path,
        batch_size=batch_size,
        is_training=True,
        total_epochs=epochs,
        image_size=image_size,
        seed=seed,
    )
    val_dataset = get_tfrecord_dataset(val_path, batch_size=batch_size, is_training=False, image_size=image_size)
    test_dataset = get_tfrecord_dataset(test_path, batch_size=batch_size, is_training=False, image_size=image_size)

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


def run_baseline_vs_attention(
    train_len: int,
    use_augmentation: bool = False,
    seed: int | None = None,
    n_bootstraps: int = 1000,
    bootstrap_seed: int | None = None,
    data_dir: str = ".",
):
    """
    Runs both experiments back-to-back with matching seeds, evaluates on the
    patient-tagged test set from `data_dir`, and returns per-class AUROC dicts
    plus a patient-level bootstrap summary DataFrame.
    """
    from src.evaluate import bootstrap_patient_auroc, predict_with_patient_ids

    boot_seed = (
        seed
        if (bootstrap_seed is None and seed is not None)
        else (bootstrap_seed if bootstrap_seed is not None else 42)
    )
    test_path = os.path.join(data_dir, "test_10k.tfrecord")

    tf.keras.backend.clear_session()
    gc.collect()

    baseline_model, _ = execute_controlled_experiment(
        "baseline",
        train_len,
        use_augmentation,
        seed=seed,
        data_dir=data_dir,
    )
    test_dataset = get_tfrecord_dataset(
        test_path,
        batch_size=BATCH_SIZE,
        is_training=False,
        image_size=IMAGE_SIZE,
        include_patient_id=True,
    )
    y_true, baseline_probs, patient_ids = predict_with_patient_ids(baseline_model, test_dataset)

    del baseline_model, test_dataset
    tf.keras.backend.clear_session()
    gc.collect()

    attention_model, _ = execute_controlled_experiment(
        "attention",
        train_len,
        use_augmentation,
        seed=seed,
        data_dir=data_dir,
    )
    test_dataset = get_tfrecord_dataset(
        test_path,
        batch_size=BATCH_SIZE,
        is_training=False,
        image_size=IMAGE_SIZE,
        include_patient_id=True,
    )
    y_true_attn, attention_probs, patient_ids_attn = predict_with_patient_ids(attention_model, test_dataset)

    del attention_model, test_dataset
    tf.keras.backend.clear_session()
    gc.collect()

    if not np.array_equal(patient_ids, patient_ids_attn) or not np.allclose(y_true, y_true_attn):
        raise RuntimeError("Test dataset ordering or labels differed between baseline and attention evaluation.")

    baseline_scores = _scores_from_probs(y_true, baseline_probs)
    attention_scores = _scores_from_probs(y_true, attention_probs)
    bootstrap_df = bootstrap_patient_auroc(
        y_true=y_true,
        baseline_probs=baseline_probs,
        attention_probs=attention_probs,
        patient_ids=patient_ids,
        n_bootstraps=n_bootstraps,
        seed=boot_seed,
    )

    return baseline_scores, attention_scores, bootstrap_df



