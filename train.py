#!/usr/bin/env python3
"""Train/evaluate brain-tumour MRI classifier with patient-level splits.

Usage:
    python train.py                 # full run (uses cached features if present)
    python train.py --smoke         # tiny subset, verifies the pipeline end-to-end
    python train.py --no-cache      # recompute MobileNetV2 features

Outputs: results/metrics.json, figures/*.svg
Raw data is NOT redistributed; download instructions are in README.md.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data import (
    CLASSES,
    decode_image,
    decode_mask,
    load_dataset,
    patient_split,
    random_split,
    summarise,
)
from src.evaluate import (
    compute_metrics,
    fig_confusion_matrix,
    fig_gradcam,
    fig_roc,
    fig_split_comparison,
)
from src.model import GradCAM, build_backbone, extract_features

ROOT = os.path.dirname(os.path.abspath(__file__))
PARQUET = os.path.join(ROOT, "data", "jcbt.parquet")
CACHE = os.path.join(ROOT, "data", "features_cache.npz")


def get_features(net, records, use_cache=True):
    """Features for all records (+ horizontally flipped copies), cached to disk."""
    ids = [int(r["slice_id"]) for r in records]
    if use_cache and os.path.exists(CACHE):
        z = np.load(CACHE)
        if list(z["slice_ids"]) == ids:
            print("Using cached features:", CACHE)
            return z["feats"], z["feats_flip"]
    images = [decode_image(r) for r in records]
    t0 = time.time()
    feats = extract_features(net, images)
    print(f"Extracted features for {len(records):,} slices in {time.time()-t0:.0f}s")
    t0 = time.time()
    feats_flip = extract_features(net, images, flip=True)
    print(f"Extracted flipped features in {time.time()-t0:.0f}s")
    if use_cache:  # smoke runs must not overwrite the full-run cache
        np.savez_compressed(
            CACHE, feats=feats, feats_flip=feats_flip, slice_ids=np.array(ids)
        )
    return feats, feats_flip


def train_head(X_train, y_train):
    scaler = StandardScaler().fit(X_train)
    # class_weight="balanced": glioma slices outnumber meningioma ~2:1, and I
    # do not want the head to buy accuracy by under-calling the minority class.
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    clf.fit(scaler.transform(X_train), y_train)
    return scaler, clf


def patient_level_accuracy(records, y_prob):
    """Aggregate slice probabilities per patient (mean), then classify."""
    by_patient = defaultdict(list)
    for r, p in zip(records, y_prob):
        by_patient[r["patient"]].append((r["label"], p))
    correct = 0
    for items in by_patient.values():
        true_label = items[0][0]
        mean_prob = np.mean([p for _, p in items], axis=0)
        correct += int(np.argmax(mean_prob) == true_label)
    return {
        "patients": len(by_patient),
        "accuracy_mean_prob_aggregation": correct / len(by_patient),
        "correct_patients": correct,
    }


def run(smoke=False, use_cache=True):
    records = load_dataset(PARQUET)
    if smoke:
        # Deterministic small subset: first 90 slices of each class.
        records = [r for c in range(3)
                   for r in [x for x in records if x["label"] == c][:90]]
        use_cache = False
    index_of = {int(r["slice_id"]): i for i, r in enumerate(records)}
    labels = np.array([r["label"] for r in records])

    splits, split_patients = patient_split(records)
    print("Dataset:", summarise(records))
    for name in ("train", "val", "test"):
        print(name, summarise(splits[name]))

    net = build_backbone()
    feats, feats_flip = get_features(net, records, use_cache=use_cache)

    def XY(split_records, augment=False):
        idx = [index_of[int(r["slice_id"])] for r in split_records]
        X, y = feats[idx], labels[idx]
        if augment:  # horizontal-flip augmentation, training split only
            X = np.concatenate([X, feats_flip[idx]])
            y = np.concatenate([y, y])
        return X, y

    # --- Main model: patient-level split ---
    X_train, y_train = XY(splits["train"], augment=True)
    scaler, clf = train_head(X_train, y_train)
    results = {"dataset": summarise(records), "splits": {}}
    probs = {}
    for name in ("val", "test"):
        X, y = XY(splits[name])
        probs[name] = clf.predict_proba(scaler.transform(X))
        results["splits"][name] = {
            **summarise(splits[name]),
            "metrics": compute_metrics(y, probs[name], CLASSES),
            "patient_level": patient_level_accuracy(splits[name], probs[name]),
        }
        print(name, json.dumps(results["splits"][name]["metrics"], indent=1))
        print(name, "patient-level", results["splits"][name]["patient_level"])
    results["splits"]["train"] = summarise(splits["train"])
    results["split_patients"] = {k: sorted(v) for k, v in split_patients.items()}

    # --- Leakage comparison: naive random slice-level split, same protocol ---
    r_splits = random_split(records)
    rX_train, ry_train = XY(r_splits["train"], augment=True)
    r_scaler, r_clf = train_head(rX_train, ry_train)
    rX_test, ry_test = XY(r_splits["test"])
    r_prob = r_clf.predict_proba(r_scaler.transform(rX_test))
    results["random_split_test"] = {
        **summarise(r_splits["test"]),
        "metrics": compute_metrics(ry_test, r_prob, CLASSES),
        "note": "Naive slice-level split: slices from the same patients appear "
                "in train and test (leakage). Shown only to quantify the "
                "leakage effect.",
    }
    print("random-split test",
          json.dumps(results["random_split_test"]["metrics"], indent=1))

    results["model"] = {
        "backbone": "MobileNetV2 (ImageNet-pretrained, frozen), 224x224 input",
        "head": "Multinomial logistic regression (C=1.0, class_weight=balanced) "
                "on standardised 1280-d pooled features",
        "augmentation": "Horizontal flip (training split only, via flipped features)",
        "seed": 42,
        "smoke_run": smoke,
    }

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    out_json = os.path.join(ROOT, "results",
                            "metrics_smoke.json" if smoke else "metrics.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print("Wrote", out_json)
    if smoke:
        return results

    # --- Figures ---
    test_y = labels[[index_of[int(r["slice_id"])] for r in splits["test"]]]
    fig_confusion_matrix(results["splits"]["test"]["metrics"],
                         os.path.join(ROOT, "figures", "confusion_matrix.svg"),
                         "Test set (held-out patients)")
    fig_roc(test_y, probs["test"], CLASSES,
            os.path.join(ROOT, "figures", "roc_curve.svg"),
            "ROC, one-vs-rest — test set (held-out patients)")
    fig_split_comparison(results["splits"]["test"]["metrics"],
                         results["random_split_test"]["metrics"],
                         os.path.join(ROOT, "figures", "split_comparison.svg"))

    # --- Grad-CAM against the exact evaluated classifier ---
    # Fold the scaler into the head: logit = w.((f-mu)/sigma)+b
    #                                 = (w/sigma).f + (b - sum(w*mu/sigma))
    w = clf.coef_ / scaler.scale_
    b = clf.intercept_ - np.sum(clf.coef_ * scaler.mean_ / scaler.scale_, axis=1)
    cam = GradCAM(net, w, b)

    test_records = splits["test"]
    y_pred = np.argmax(probs["test"], axis=1)
    conf = probs["test"].max(axis=1)
    picks_spec = []
    for c, cls in enumerate(CLASSES):
        correct = [i for i in range(len(test_records))
                   if test_y[i] == c and y_pred[i] == c]
        if correct:
            picks_spec.append((f"{cls}, correct",
                               max(correct, key=lambda i: conf[i])))
    wrong = [i for i in range(len(test_records)) if y_pred[i] != test_y[i]]
    if wrong:
        i = max(wrong, key=lambda i: conf[i])
        picks_spec.append(
            (f"{CLASSES[test_y[i]]} read as {CLASSES[y_pred[i]]} (mistake)", i))

    examples, picks = [], []
    for caption, i in picks_spec:
        img = decode_image(test_records[i])
        mask = decode_mask(test_records[i])
        p, cam_map, used = cam(img)
        examples.append((img, cam_map, mask,
                         f"{caption}\np({CLASSES[used]})={p[used]:.2f}"))
        picks.append({
            "caption": caption,
            "slice_id": int(test_records[i]["slice_id"]),
            "patient": test_records[i]["patient"],
            "true_class": CLASSES[test_y[i]],
            "predicted_class": CLASSES[used],
            "probabilities": {CLASSES[k]: float(p[k]) for k in range(3)},
        })
    fig_gradcam(examples, os.path.join(ROOT, "figures", "gradcam_examples.svg"))
    results["gradcam_examples"] = picks

    # --- Does the saliency actually land on the tumour? ---
    # For every test slice: fraction of Grad-CAM mass inside the expert mask,
    # and whether the CAM peak falls inside the mask (pointing game). The
    # mask-area fraction is the chance baseline for the mass fraction.
    t0 = time.time()
    mass_in, peak_in, mask_area = [], [], []
    for r in test_records:
        img = decode_image(r)
        mask = decode_mask(r)
        if mask is None or mask.sum() == 0:
            continue
        _, cam_map, _ = cam(img)
        if cam_map.shape != mask.shape:
            from PIL import Image as PILImage
            cam_map = np.asarray(
                PILImage.fromarray((cam_map * 255).astype(np.uint8)).resize(
                    (mask.shape[1], mask.shape[0]), PILImage.BILINEAR)) / 255.0
        total = cam_map.sum()
        if total <= 0:
            continue
        mass_in.append(float(cam_map[mask > 0].sum() / total))
        peak = np.unravel_index(np.argmax(cam_map), cam_map.shape)
        peak_in.append(bool(mask[peak] > 0))
        mask_area.append(float(mask.mean()))
    results["gradcam_mask_agreement_test"] = {
        "slices": len(mass_in),
        "mean_cam_mass_fraction_inside_mask": float(np.mean(mass_in)),
        "median_cam_mass_fraction_inside_mask": float(np.median(mass_in)),
        "mean_mask_area_fraction_chance_baseline": float(np.mean(mask_area)),
        "pointing_game_peak_inside_mask_rate": float(np.mean(peak_in)),
        "note": "Grad-CAM for the predicted class, compared with the expert "
                "tumour mask on held-out patients. Agreement is a sanity "
                "check, not proof the model reasons like a clinician.",
    }
    print("Grad-CAM/mask agreement", results["gradcam_mask_agreement_test"],
          f"({time.time()-t0:.0f}s)")

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print("Figures written to figures/")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny subset pipeline check")
    ap.add_argument("--no-cache", action="store_true", help="recompute features")
    args = ap.parse_args()
    run(smoke=args.smoke, use_cache=not args.no_cache)
