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
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import confusion_matrix, fbeta_score, precision_recall_curve, recall_score, roc_auc_score

from src.data_pipeline import PATHOLOGIES, PATHOLOGY_SCALE


def evaluate_auroc(model, test_dataset, pathology_names=PATHOLOGIES) -> dict:
    """Per-class AUROC, computed without ever materializing the full prediction array."""
    auc_metrics = [tf.keras.metrics.AUC(name=f"auc_{name}") for name in pathology_names]

    for images, targets in test_dataset:
        probs = tf.sigmoid(model(images, training=False))
        for i in range(len(pathology_names)):
            auc_metrics[i].update_state(targets[:, i], probs[:, i])

    return {name: float(auc_metrics[i].result().numpy()) for i, name in enumerate(pathology_names)}

def load_test_positive_counts(filepath: str = "test_positive_counts.json") -> dict[str, int] | None:
    """Loads per-pathology positive counts saved during data preparation, if present."""
    if not os.path.exists(filepath):
        return None
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(k): int(v) for k, v in data.items()}


def build_findings_matrix(
    baseline_scores: dict,
    attention_scores: dict,
    pathology_names=PATHOLOGIES,
    test_pos_counts: dict[str, int] | None = None,
) -> pd.DataFrame:
    """
    Compares baseline vs. attention AUROC per class. The "impact" labels are
    a simple heuristic bucketing of the delta, not a validated clinical
    metric -- useful for a quick scan of the table, not for a diagnosis.
    """
    if test_pos_counts is None:
        test_pos_counts = load_test_positive_counts()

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

        row = {
            "Pathology Type": PATHOLOGY_SCALE[p],
            "Disease Label": p,
        }
        if test_pos_counts is not None and p in test_pos_counts:
            row["Test Positives"] = test_pos_counts[p]

        row.update({
            "Baseline AUROC": round(b_auc, 4),
            "Attention AUROC": round(a_auc, 4),
            "Delta": round(delta, 4),
            "Change": impact,
        })
        rows.append(row)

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


def predict_with_patient_ids(model, test_dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs inference on a test dataset yielding (images, labels, patient_ids)."""
    y_true_list, y_prob_list, pid_list = [], [], []
    for images, targets, patient_ids in test_dataset:
        probs = tf.sigmoid(model(images, training=False)).numpy()
        y_true_list.append(targets.numpy())
        y_prob_list.append(probs)
        pid_list.append(np.array([p.decode("utf-8") for p in patient_ids.numpy()]))

    return (
        np.concatenate(y_true_list, axis=0),
        np.concatenate(y_prob_list, axis=0),
        np.concatenate(pid_list, axis=0),
    )


def bootstrap_patient_auroc(
    y_true: np.ndarray,
    baseline_probs: np.ndarray,
    attention_probs: np.ndarray,
    patient_ids: np.ndarray,
    pathology_names=PATHOLOGIES,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Computes point estimates and patient-level bootstrap 95% CIs for per-class
    Baseline AUROC, Attention AUROC, and Delta AUROC (Attention - Baseline).
    Resamples patients (clusters) with replacement rather than individual images.
    """
    rng = np.random.default_rng(seed)

    # Pre-index row positions per patient so each bootstrap replicate is fast.
    unique_patients, inverse_idx = np.unique(patient_ids, return_inverse=True)
    n_patients = len(unique_patients)
    patient_row_indices = [np.where(inverse_idx == i)[0] for i in range(n_patients)]

    n_classes = len(pathology_names)
    b_boot = np.full((n_bootstraps, n_classes), np.nan, dtype=np.float64)
    a_boot = np.full((n_bootstraps, n_classes), np.nan, dtype=np.float64)
    d_boot = np.full((n_bootstraps, n_classes), np.nan, dtype=np.float64)

    for b in range(n_bootstraps):
        sampled_p_idx = rng.integers(0, n_patients, size=n_patients)
        row_idx = np.concatenate([patient_row_indices[i] for i in sampled_p_idx])

        yt = y_true[row_idx]
        bp = baseline_probs[row_idx]
        ap = attention_probs[row_idx]

        for c in range(n_classes):
            # A replicate needs both positive and negative cases for AUROC to be defined.
            if yt[:, c].min() == yt[:, c].max():
                continue
            b_val = roc_auc_score(yt[:, c], bp[:, c])
            a_val = roc_auc_score(yt[:, c], ap[:, c])
            b_boot[b, c] = b_val
            a_boot[b, c] = a_val
            d_boot[b, c] = a_val - b_val

    rows = []
    for c, name in enumerate(pathology_names):
        pos_count = int(y_true[:, c].sum())
        has_both = y_true[:, c].min() != y_true[:, c].max()
        b_point = float(roc_auc_score(y_true[:, c], baseline_probs[:, c])) if has_both else float("nan")
        a_point = float(roc_auc_score(y_true[:, c], attention_probs[:, c])) if has_both else float("nan")
        d_point = a_point - b_point

        b_valid = b_boot[~np.isnan(b_boot[:, c]), c]
        a_valid = a_boot[~np.isnan(a_boot[:, c]), c]
        d_valid = d_boot[~np.isnan(d_boot[:, c]), c]

        def _ci(arr):
            if len(arr) < 10:
                return float("nan"), float("nan")
            lo, hi = np.percentile(arr, [2.5, 97.5])
            return round(float(lo), 4), round(float(hi), 4)

        b_lo, b_hi = _ci(b_valid)
        a_lo, a_hi = _ci(a_valid)
        d_lo, d_hi = _ci(d_valid)

        rows.append({
            "Pathology Type": PATHOLOGY_SCALE[name],
            "Disease Label": name,
            "Test Positives": pos_count,
            "Baseline AUROC": round(b_point, 4),
            "Baseline 95% CI": f"[{b_lo}, {b_hi}]",
            "Attention AUROC": round(a_point, 4),
            "Attention 95% CI": f"[{a_lo}, {a_hi}]",
            "Delta": round(d_point, 4),
            "Delta 95% CI": f"[{d_lo}, {d_hi}]",
            "Valid Bootstraps": len(d_valid),
        })

    return pd.DataFrame(rows)

