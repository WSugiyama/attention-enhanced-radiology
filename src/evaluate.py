"""
Evaluation utilities:
  - Per-class AUROC on a held-out test set
  - A baseline-vs-attention "findings matrix" summarizing AUROC deltas
  - Per-class decision-threshold optimization (maximizing F2, i.e. recall-
    weighted) against a minimum-precision floor, plus the resulting
    recall/F2 report -- a more clinically-relevant view than raw AUROC,
    since AUROC is threshold-independent and says nothing about what
    happens at the operating point you'd actually deploy
  - Confusion matrices at the optimized thresholds
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import confusion_matrix, fbeta_score, precision_recall_curve, recall_score

from src.data_pipeline import PATHOLOGIES, PATHOLOGY_SCALE


def evaluate_auroc(model, test_dataset, pathology_names=PATHOLOGIES) -> dict:
    """Per-class AUROC, computed without ever materializing the full prediction array."""
    auc_metrics = [tf.keras.metrics.AUC(name=f"auc_{name}") for name in pathology_names]

    for images, targets in test_dataset:
        probs = tf.sigmoid(model(images, training=False))
        for i in range(len(pathology_names)):
            auc_metrics[i].update_state(targets[:, i], probs[:, i])

    return {name: float(auc_metrics[i].result().numpy()) for i, name in enumerate(pathology_names)}


def build_findings_matrix(baseline_scores: dict, attention_scores: dict, pathology_names=PATHOLOGIES) -> pd.DataFrame:
    """
    Compares baseline vs. attention AUROC per class. The "impact" labels are
    a simple heuristic bucketing of the delta, not a validated clinical
    metric -- useful for a quick scan of the table, not for a diagnosis.
    """
    rows = []
    for p in pathology_names:
        b_auc, a_auc = baseline_scores[p], attention_scores[p]
        delta = a_auc - b_auc

        if delta > 0.05:
            impact = "Notable improvement"
        elif delta > 0.01:
            impact = "Modest improvement"
        elif delta >= -0.01:
            impact = "Negligible change"
        elif delta >= -0.05:
            impact = "Modest regression"
        else:
            impact = "Notable regression"

        rows.append({
            "Pathology Type": PATHOLOGY_SCALE[p],
            "Disease Label": p,
            "Baseline AUROC": round(b_auc, 4),
            "Attention AUROC": round(a_auc, 4),
            "Delta": round(delta, 4),
            "Change": impact,
        })

    return pd.DataFrame(rows)


def optimize_f2_thresholds(model, val_dataset, pathology_names=PATHOLOGIES, min_precision: float = 0.05, low_precision_floor_classes=("Fibrosis", "Pleural_Thickening", "Hernia")):
    """
    Finds a per-class decision threshold maximizing F2-score (recall-weighted,
    appropriate when missed positives are costlier than false alarms) subject
    to a minimum precision floor. Rare classes get a relaxed floor since a
    5% precision requirement can be unreachable when positives are scarce.
    """
    val_probs, val_true = [], []
    for images, labels in val_dataset:
        val_probs.append(tf.sigmoid(model(images, training=False)).numpy())
        val_true.append(labels.numpy())
    val_probs = np.concatenate(val_probs, axis=0)
    val_true = np.concatenate(val_true, axis=0)

    thresholds_out = []
    for i in range(val_true.shape[1]):
        precision, recall, thresholds = precision_recall_curve(val_true[:, i], val_probs[:, i])
        f2 = (5 * precision * recall) / (4 * precision + recall + 1e-6)

        floor = 0.01 if pathology_names[i] in low_precision_floor_classes else min_precision
        valid_idx = np.where(precision[:-1] >= floor)[0]

        if len(valid_idx) > 0:
            best_idx = valid_idx[np.argmax(f2[valid_idx])]
        else:
            # No threshold clears the precision floor for this class -- fall
            # back to a high-recall operating point rather than an arbitrary one.
            best_idx = int(len(thresholds) * 0.8) if len(thresholds) > 0 else 0

        best_th = thresholds[min(best_idx, len(thresholds) - 1)] if len(thresholds) > 0 else 0.5
        thresholds_out.append(best_th)

    return thresholds_out


def evaluate_at_thresholds(model, test_dataset, thresholds, pathology_names=PATHOLOGIES) -> pd.DataFrame:
    """Applies per-class thresholds to the test set and reports recall + F2."""
    test_probs, test_true = [], []
    for images, labels in test_dataset:
        test_probs.append(tf.sigmoid(model(images, training=False)).numpy())
        test_true.append(labels.numpy())
    test_probs = np.concatenate(test_probs, axis=0)
    test_true = np.concatenate(test_true, axis=0)

    test_preds = np.zeros_like(test_probs)
    for i, th in enumerate(thresholds):
        test_preds[:, i] = (test_probs[:, i] >= th).astype(int)

    rows = []
    for i, name in enumerate(pathology_names):
        rec = recall_score(test_true[:, i], test_preds[:, i], zero_division=0)
        f2 = fbeta_score(test_true[:, i], test_preds[:, i], beta=2.0, zero_division=0)
        rows.append({
            "Disease Label": name,
            "Threshold": round(thresholds[i], 3),
            "Test Recall": round(rec, 4),
            "Test F2": round(f2, 4),
        })

    return pd.DataFrame(rows)


def plot_confusion_matrices(model, test_dataset, thresholds, pathology_names=PATHOLOGIES, output_dir="plots"):
    """Saves one confusion matrix PNG per pathology, at its optimized threshold."""
    os.makedirs(output_dir, exist_ok=True)

    pred_probs = model.predict(test_dataset)
    true_labels = np.concatenate([labels.numpy() for _, labels in test_dataset], axis=0)

    pred_classes = np.zeros_like(pred_probs)
    for i, th in enumerate(thresholds):
        pred_classes[:, i] = (pred_probs[:, i] >= th).astype(int)

    for i, name in enumerate(pathology_names):
        mtx = confusion_matrix(true_labels[:, i], pred_classes[:, i])
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(mtx, annot=True, fmt="d", linewidths=0.75, cbar=False, ax=ax, cmap="Blues", linecolor="white")
        ax.set_ylabel("True label")
        ax.set_xlabel("Predicted label")
        ax.set_title(f"{name} (threshold={thresholds[i]:.2f})")
        plt.tight_layout()

        save_path = os.path.join(output_dir, f"{name}_confusion_matrix.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
