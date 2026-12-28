"""Dataset loading and patient-level splitting for the Cheng brain-tumour MRI data.

The dataset (Jun Cheng, figshare, DOI 10.6084/m9.figshare.1512427; CC BY 4.0)
contains 3,064 T1-weighted contrast-enhanced MRI slices from 233 patients,
each slice labelled meningioma, glioma or pituitary tumour, with an expert
tumour mask and a patient ID. I use the Hugging Face parquet conversion
(chehablab/JCBTD) of the same release because it downloads directly without
an account; the raw data is not redistributed in this repo (``data/`` is
gitignored).

Patient IDs matter: slices from one patient are adjacent cuts through the
same tumour on the same scanner, so a random slice-level split leaks
near-duplicates into the test set. All headline numbers here use
patient-level splits with zero patient overlap.
"""
from __future__ import annotations

import io
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

# Original label encoding: 1 = meningioma, 2 = glioma, 3 = pituitary tumour.
CLASSES = ["meningioma", "glioma", "pituitary"]
LABEL_TO_INDEX = {1: 0, 2: 1, 3: 2}


def _decode_image(value) -> Image.Image:
    """Decode an HF parquet image cell ({'bytes': ..., 'path': ...} or bytes)."""
    if isinstance(value, dict):
        raw = value.get("bytes")
        if raw is None:
            raise ValueError("Image cell has no embedded bytes")
    else:
        raw = value
    return Image.open(io.BytesIO(raw)).convert("L")


def load_dataset(parquet_path: str) -> list[dict]:
    """Return [{slice_id, label, patient, image, mask}] for every slice.

    Images/masks are decoded lazily by the caller via ``decode`` so loading
    the index stays cheap; here I keep the raw cells.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    cols = set(table.column_names)
    required = {"slice_id", "image", "label", "patient_id"}
    missing = required - cols
    if missing:
        raise ValueError(f"Parquet is missing columns {missing}; found {sorted(cols)}")
    data = table.to_pylist()
    records = []
    for row in data:
        records.append(
            {
                "slice_id": row["slice_id"],
                "label": LABEL_TO_INDEX[int(row["label"])],
                "patient": str(row["patient_id"]),
                "_image_cell": row["image"],
                "_mask_cell": row.get("mask"),
            }
        )
    return records


def decode_image(record: dict) -> Image.Image:
    return _decode_image(record["_image_cell"])


def decode_mask(record: dict) -> np.ndarray | None:
    if record.get("_mask_cell") is None:
        return None
    mask = np.asarray(_decode_image(record["_mask_cell"]))
    return (mask > 0).astype(np.uint8)


def patient_split(records, seed=42, fractions=(0.70, 0.15, 0.15)):
    """Stratified-by-tumour-type patient-level train/val/test split.

    Each patient has a single tumour type in this dataset (asserted), so I
    stratify patients by that type to keep class mix comparable across
    splits. Zero patient overlap is asserted, not assumed.
    """
    by_patient = defaultdict(list)
    for r in records:
        by_patient[r["patient"]].append(r)
    patient_label = {}
    for patient, rs in by_patient.items():
        labels = {r["label"] for r in rs}
        assert len(labels) == 1, f"Patient {patient} has multiple labels {labels}"
        patient_label[patient] = labels.pop()

    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    split_patients = {"train": [], "val": [], "test": []}
    for cls in range(len(CLASSES)):
        group = sorted(p for p, lab in patient_label.items() if lab == cls)
        order = [group[i] for i in rng.permutation(len(group))]
        n = len(order)
        n_train = int(round(fractions[0] * n))
        n_val = int(round(fractions[1] * n))
        parts = {
            "train": order[:n_train],
            "val": order[n_train : n_train + n_val],
            "test": order[n_train + n_val :],
        }
        for name, patients in parts.items():
            split_patients[name].extend(patients)
            for p in patients:
                splits[name].extend(by_patient[p])

    sets = {k: set(v) for k, v in split_patients.items()}
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])
    return splits, split_patients


def random_split(records, seed=42, fractions=(0.70, 0.15, 0.15)):
    """Naive slice-level split (leaky) — only for the leakage comparison."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(records))
    n = len(records)
    n_train, n_val = int(fractions[0] * n), int(fractions[1] * n)
    return {
        "train": [records[i] for i in idx[:n_train]],
        "val": [records[i] for i in idx[n_train : n_train + n_val]],
        "test": [records[i] for i in idx[n_train + n_val :]],
    }


def summarise(records) -> dict:
    labels = Counter(r["label"] for r in records)
    return {
        "slices": len(records),
        "patients": len({r["patient"] for r in records}),
        **{CLASSES[i]: labels.get(i, 0) for i in range(len(CLASSES))},
    }
