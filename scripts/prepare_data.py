"""
One-time data prep: builds the patient-grouped 10k-image cohort, splits it
80/10/10 by patient, and writes train/val/test TFRecord files.

Usage:
    python -m scripts.prepare_data \
        --metadata Data_Entry_2017.csv \
        --image-dir ./images \
        --output-dir .

See README.md for where to obtain Data_Entry_2017.csv and the image files.
"""

import argparse
import json
import os

from src.data_pipeline import (
    PATHOLOGIES,
    build_patient_grouped_cohort,
    patient_grouped_split,
    write_tfrecords,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, help="Path to Data_Entry_2017.csv")
    parser.add_argument("--image-dir", required=True, help="Directory containing the X-ray PNG/JPEG files")
    parser.add_argument("--output-dir", default=".", help="Where to write the TFRecord files")
    parser.add_argument("--target-total", type=int, default=10_000, help="Target cohort size (images)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Building a {args.target_total}-image patient-grouped cohort...")
    cohort_df = build_patient_grouped_cohort(args.metadata, target_total=args.target_total, seed=args.seed)

    train_df, val_df, test_df = patient_grouped_split(cohort_df, seed=args.seed)
    print(f"Train: {len(train_df)} images | Val: {len(val_df)} images | Test: {len(test_df)} images")

    os.makedirs(args.output_dir, exist_ok=True)
    write_tfrecords(train_df, args.image_dir, os.path.join(args.output_dir, "train_10k.tfrecord"), PATHOLOGIES)
    write_tfrecords(val_df, args.image_dir, os.path.join(args.output_dir, "val_10k.tfrecord"), PATHOLOGIES)
    write_tfrecords(test_df, args.image_dir, os.path.join(args.output_dir, "test_10k.tfrecord"), PATHOLOGIES)

    print(f"\nTrain set size (needed for --train-len when running training): {len(train_df)}")

    test_pos_counts = {p: int(test_df[p].sum()) for p in PATHOLOGIES}
    counts_path = os.path.join(args.output_dir, "test_positive_counts.json")
    with open(counts_path, "w", encoding="utf-8") as f:
        json.dump(test_pos_counts, f, indent=2)
    print(f"Saved test positive counts to {counts_path}")


if __name__ == "__main__":
    main()
