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
Runs the controlled baseline-vs-attention comparison end to end: trains both
models with matched hyperparameters, evaluates AUROC on the held-out test
set, and prints/saves per-seed matrices and multi-seed aggregate summaries.

Usage:
    python -m scripts.run_experiment --train-len 8000 --seed 42
    python -m scripts.run_experiment --train-len 8000 --seeds 0 1 2 3 4 5

`--train-len` is the number of images in train_10k.tfrecord (printed by
prepare_data.py), used to compute steps_per_epoch.
"""

import argparse
import os
import time

import pandas as pd

from src.evaluate import build_findings_matrix, load_test_positive_counts
from src.train import run_baseline_vs_attention


def summarize_multi_seed_matrices(seed_matrices: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Aggregates per-seed findings matrices into a per-pathology summary table."""
    records = []
    for seed, matrix in seed_matrices.items():
        if "Delta" in matrix.columns:
            delta_col = pd.to_numeric(matrix["Delta"], errors="coerce")
        else:
            delta_col = pd.to_numeric(matrix["Attention AUROC"], errors="coerce") - pd.to_numeric(
                matrix["Baseline AUROC"], errors="coerce"
            )

        df = pd.DataFrame(
            {
                "pathology_type": matrix["Pathology Type"].astype(str),
                "disease_label": matrix["Disease Label"].astype(str),
                "delta_auroc": delta_col,
                "seed": seed,
            }
        )
        records.append(df)

    combined = pd.concat(records, ignore_index=True)

    summary_rows = []
    for (pathology_type, disease_label), group in combined.groupby(
        ["pathology_type", "disease_label"], sort=False
    ):
        deltas = group["delta_auroc"].dropna()
        n_seeds = len(deltas)
        improved_count = int((deltas > 0).sum())
        summary_rows.append(
            {
                "Pathology Type": pathology_type,
                "Disease Label": disease_label,
                "Mean Delta AUROC": round(float(deltas.mean()), 4) if n_seeds else float("nan"),
                "Min Delta AUROC": round(float(deltas.min()), 4) if n_seeds else float("nan"),
                "Max Delta AUROC": round(float(deltas.max()), 4) if n_seeds else float("nan"),
                "Seeds Improved": f"{improved_count}/{n_seeds}",
                "Improved Count": improved_count,
                "N Seeds": n_seeds,
            }
        )

    return pd.DataFrame(summary_rows)

def _per_seed_csv_path(base_output_csv: str, seed: int) -> str:
    """Builds a distinct per-seed CSV path so multi-seed runs never overwrite one another."""
    root, ext = os.path.splitext(base_output_csv)
    ext = ext or ".csv"
    return f"{root}_seed{seed}{ext}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-len", type=int, required=True, help="Number of images in the training TFRecord")
    parser.add_argument("--use-augmentation", action="store_true", help="Enable light on-device augmentation")
    parser.add_argument("--seed", type=int, default=None, help="Single random seed for baseline and attention")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="List of seeds to run sequentially (e.g., --seeds 0 1 2 3 4 5)",
    )
    parser.add_argument("--output-csv", default="results/findings_matrix.csv")
    parser.add_argument("--ci-csv", default="results/bootstrap_ci.csv")
    parser.add_argument("--summary-csv", default="results/cross_run_summary.csv")
    parser.add_argument("--n-bootstraps", type=int, default=1000, help="Number of patient-level bootstrap replicates")
    parser.add_argument(
        "--data-dir",
        default=".",
        help="Directory containing train_10k.tfrecord, val_10k.tfrecord, test_10k.tfrecord, and test_positive_counts.json",
    )

    args = parser.parse_args()

    if args.seeds is not None:
        seeds_to_run = args.seeds
    elif args.seed is not None:
        seeds_to_run = [args.seed]
    else:
        seeds_to_run = [None]

    start = time.time()
    seed_matrices: dict[int, pd.DataFrame] = {}

    counts_path = os.path.join(args.data_dir, "test_positive_counts.json")
    test_pos_counts = load_test_positive_counts(counts_path)

    for seed in seeds_to_run:
        baseline_scores, attention_scores, bootstrap_df = run_baseline_vs_attention(
            args.train_len,
            use_augmentation=args.use_augmentation,
            seed=seed,
            n_bootstraps=args.n_bootstraps,
            data_dir=args.data_dir,
        )
        matrix = build_findings_matrix(
            baseline_scores,
            attention_scores,
            test_pos_counts=test_pos_counts,
        )

        print("\n" + "=" * 80)
        seed_label = f"SEED {seed}" if seed is not None else "UNSEEDED"
        print(f"FINDINGS MATRIX ({seed_label}) - BASELINE VS ATTENTION")
        print("=" * 80)
        print(matrix.to_string(index=False))
        print("=" * 80)

        out_path = _per_seed_csv_path(args.output_csv, seed) if seed is not None else args.output_csv
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        matrix.to_csv(out_path, index=False)
        print(f"Saved per-seed matrix to {out_path}")

        ci_path = _per_seed_csv_path(args.ci_csv, seed) if seed is not None else args.ci_csv
        ci_dir = os.path.dirname(ci_path)
        if ci_dir:
            os.makedirs(ci_dir, exist_ok=True)
        bootstrap_df.to_csv(ci_path, index=False)
        print(f"Saved patient-level bootstrap CIs to {ci_path}")


        if seed is not None:
            seed_matrices[seed] = matrix

    if len(seed_matrices) > 1:
        summary_df = summarize_multi_seed_matrices(seed_matrices)
        print("\n" + "=" * 80)
        print(f"MULTI-SEED AGGREGATE SUMMARY ({len(seed_matrices)} SEEDS)")
        print("=" * 80)
        print(summary_df.to_string(index=False))
        print("=" * 80)

        summary_dir = os.path.dirname(args.summary_csv)
        if summary_dir:
            os.makedirs(summary_dir, exist_ok=True)
        summary_df.to_csv(args.summary_csv, index=False)
        print(f"Saved multi-seed summary to {args.summary_csv}")

    print(f"\nFinished in {round(time.time() - start)}s")


if __name__ == "__main__":
    main()

