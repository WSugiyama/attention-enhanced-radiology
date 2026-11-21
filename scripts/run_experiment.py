"""
Runs the controlled baseline-vs-attention comparison end to end: trains both
models with matched hyperparameters, evaluates AUROC on the held-out test
set, and prints/saves the findings matrix.

Usage:
    python -m scripts.run_experiment --train-len 8000

`--train-len` is the number of images in train_10k.tfrecord (printed by
prepare_data.py), used to compute steps_per_epoch.
"""

import argparse
import time

from src.evaluate import build_findings_matrix
from src.train import run_baseline_vs_attention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-len", type=int, required=True, help="Number of images in the training TFRecord")
    parser.add_argument("--use-augmentation", action="store_true", help="Enable light on-device augmentation")
    parser.add_argument("--output-csv", default="results/findings_matrix.csv")
    args = parser.parse_args()

    start = time.time()
    baseline_scores, attention_scores = run_baseline_vs_attention(args.train_len, use_augmentation=args.use_augmentation)

    matrix = build_findings_matrix(baseline_scores, attention_scores)
    print("\n" + "=" * 80)
    print("FINDINGS MATRIX (BASELINE VS ATTENTION)")
    print("=" * 80)
    print(matrix.to_string(index=False))
    print("=" * 80)

    matrix.to_csv(args.output_csv, index=False)
    print(f"\nSaved to {args.output_csv}")
    print(f"Finished in {round(time.time() - start)}s")


if __name__ == "__main__":
    main()
