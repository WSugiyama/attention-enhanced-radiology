"""
Data pipeline for the NIH ChestX-ray14 multi-label classification task.

Handles:
  - Patient-grouped cohort sampling (prevents patient-level leakage across splits)
  - Multi-label one-hot expansion of the 14 pathology classes
  - TFRecord serialization / deserialization for fast tf.data loading

Expects `Data_Entry_2017.csv` (the official NIH metadata file) and a directory
of resized chest X-ray PNGs to be available locally. See README for dataset
sourcing instructions.
"""

import os

import numpy as np
import pandas as pd
import tensorflow as tf
import tqdm
from sklearn.model_selection import GroupShuffleSplit

PATHOLOGIES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]

# Rough clinical grouping used for the results breakdown (large/diffuse findings
# vs. small/focal findings) -- not an official taxonomy, just a convenient lens
# for discussing where attention helps vs. hurts.
PATHOLOGY_SCALE = {
    "Cardiomegaly": "Global/Large", "Effusion": "Global/Large", "Infiltration": "Global/Large",
    "Atelectasis": "Global/Large", "Edema": "Global/Large", "Emphysema": "Global/Large",
    "Consolidation": "Global/Large", "Nodule": "Local/Small", "Mass": "Local/Small",
    "Pneumonia": "Local/Small", "Pneumothorax": "Local/Small", "Fibrosis": "Local/Small",
    "Pleural_Thickening": "Local/Small", "Hernia": "Local/Small",
}

IMAGE_SIZE = 224  # Set to match whatever resized dataset variant being used.


def build_patient_grouped_cohort(metadata_csv: str, target_total: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """
    Samples a fixed-size image cohort while keeping all images from a given
    patient together, to avoid leaking a patient's images across train/val/test.
    """
    df = pd.read_csv(metadata_csv)

    rng = np.random.default_rng(seed)
    unique_patients = df["Patient ID"].unique()
    rng.shuffle(unique_patients)

    selected_patients, accumulated = [], 0
    for pid in unique_patients:
        count = len(df[df["Patient ID"] == pid])
        if accumulated + count <= target_total:
            selected_patients.append(pid)
            accumulated += count
        if accumulated >= target_total:
            break

    cohort_df = df[df["Patient ID"].isin(selected_patients)].copy()
    for p in PATHOLOGIES:
        cohort_df[p] = cohort_df["Finding Labels"].apply(lambda x, p=p: 1 if p in x else 0)

    return cohort_df


def patient_grouped_split(cohort_df: pd.DataFrame, seed: int = 42):
    """80/10/10 train/val/test split, grouped by Patient ID so no patient's
    images appear in more than one split."""
    patient_profiles = cohort_df.groupby("Patient ID")[PATHOLOGIES].max().reset_index()
    x_patients = patient_profiles["Patient ID"].values

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, temp_idx = next(gss1.split(x_patients, groups=x_patients))
    train_patients = x_patients[train_idx]
    temp_patients = x_patients[temp_idx]

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_idx, test_idx = next(gss2.split(temp_patients, groups=temp_patients))
    val_patients = temp_patients[val_idx]
    test_patients = temp_patients[test_idx]

    train_df = cohort_df[cohort_df["Patient ID"].isin(train_patients)].copy()
    val_df = cohort_df[cohort_df["Patient ID"].isin(val_patients)].copy()
    test_df = cohort_df[cohort_df["Patient ID"].isin(test_patients)].copy()

    train_p, val_p, test_p = set(train_patients), set(val_patients), set(test_patients)
    assert not (train_p & val_p), "Train-Val patient leakage detected"
    assert not (train_p & test_p), "Train-Test patient leakage detected"
    assert not (val_p & test_p), "Val-Test patient leakage detected"

    return train_df, val_df, test_df


def _bytes_feature(value: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _float_list_feature(value) -> tf.train.Feature:
    return tf.train.Feature(float_list=tf.train.FloatList(value=value))


def write_tfrecords(df: pd.DataFrame, image_dir: str, output_file: str, pathology_cols=PATHOLOGIES) -> None:
    """Serializes (image bytes, multi-label vector, patient id) triples to a TFRecord file."""
    writer = tf.io.TFRecordWriter(output_file)
    missing = 0

    for _, row in tqdm.tqdm(df.iterrows(), total=len(df), desc=f"Writing {output_file}"):
        img_path = os.path.join(image_dir, row["Image Index"])
        if not os.path.exists(img_path):
            missing += 1
            continue

        with open(img_path, "rb") as f:
            img_bytes = f.read()

        labels = row[pathology_cols].values.astype(np.float32)
        feature = {
            "image_raw": _bytes_feature(img_bytes),
            "labels": _float_list_feature(labels),
            "patient_id": _bytes_feature(str(row["Patient ID"]).encode("utf-8")),
        }
        writer.write(tf.train.Example(features=tf.train.Features(feature=feature)).SerializeToString())

    writer.close()
    if missing:
        print(f"Warning: {missing} referenced image files were missing from {image_dir}")


def _parse_tfrecord(example_proto, image_size: int = IMAGE_SIZE):
    feature_description = {
        "image_raw": tf.io.FixedLenFeature([], tf.string),
        "labels": tf.io.FixedLenFeature([len(PATHOLOGIES)], tf.float32),
    }
    example = tf.io.parse_single_example(example_proto, feature_description)

    image = tf.io.decode_image(example["image_raw"], channels=3, expand_animations=False)
    image = tf.image.resize(image, [image_size, image_size])
    image = tf.cast(image, tf.float32) / 255.0

    mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
    std = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)
    image = (image - mean) / std

    return image, example["labels"]

def _parse_tfrecord_with_patient(example_proto, image_size: int = IMAGE_SIZE):
    feature_description = {
        "image_raw": tf.io.FixedLenFeature([], tf.string),
        "labels": tf.io.FixedLenFeature([len(PATHOLOGIES)], tf.float32),
        "patient_id": tf.io.FixedLenFeature([], tf.string),
    }
    example = tf.io.parse_single_example(example_proto, feature_description)

    image = tf.io.decode_image(example["image_raw"], channels=3, expand_animations=False)
    image = tf.image.resize(image, [image_size, image_size])
    image = tf.cast(image, tf.float32) / 255.0

    mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
    std = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)
    image = (image - mean) / std

    return image, example["labels"], example["patient_id"]


def get_tfrecord_dataset(
    filepath: str,
    batch_size: int = 16,
    is_training: bool = True,
    total_epochs: int = 25,
    image_size: int = IMAGE_SIZE,
    seed: int | None = None,
    include_patient_id: bool = False,
) -> tf.data.Dataset:
    dataset = tf.data.TFRecordDataset(filepath)
    parse_fn = _parse_tfrecord_with_patient if include_patient_id else _parse_tfrecord
    dataset = dataset.map(
        lambda ex: parse_fn(ex, image_size), num_parallel_calls=tf.data.AUTOTUNE
    )

    if is_training:
        dataset = dataset.shuffle(buffer_size=1024, seed=seed, reshuffle_each_iteration=True)
        dataset = dataset.repeat(total_epochs)

    dataset = dataset.batch(batch_size, drop_remainder=is_training)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


