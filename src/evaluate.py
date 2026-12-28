"""Multiclass metrics and SVG figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def compute_metrics(y_true, y_prob, classes) -> dict:
    """y_prob: (n, n_classes) predicted probabilities."""
    y_pred = np.argmax(y_prob, axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    per_class = {}
    for i, cls in enumerate(classes):
        tp = int(cm[i, i])
        fn = int(cm[i].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        per_class[cls] = {
            "support": int(cm[i].sum()),
            "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "recall_sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
            "specificity_one_vs_rest": float(tn / (tn + fp)) if (tn + fp) else 0.0,
            "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        }
    y_bin = label_binarize(y_true, classes=list(range(len(classes))))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc_macro_ovr": float(roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr")),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(classes),
            "matrix_rows_true_cols_pred": cm.tolist(),
        },
    }


def fig_confusion_matrix(metrics, path, title):
    cm = np.array(metrics["confusion_matrix"]["matrix_rows_true_cols_pred"])
    labels = metrics["confusion_matrix"]["labels"]
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks(range(len(labels)), [f"Pred. {c}" for c in labels], fontsize=8)
    ax.set_yticks(range(len(labels)), [f"True {c}" for c in labels], fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_roc(y_true, y_prob, classes, path, title):
    y_bin = label_binarize(y_true, classes=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        auc = roc_auc_score(y_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, label=f"{cls} vs rest (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_split_comparison(patient_metrics, random_metrics, path):
    labels = ["Accuracy", "Balanced\naccuracy", "Macro F1", "ROC-AUC\n(macro OvR)"]
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro_ovr"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.bar(x - 0.2, [patient_metrics[k] for k in keys], 0.4,
           label="Patient-level split (honest)")
    ax.bar(x + 0.2, [random_metrics[k] for k in keys], 0.4,
           label="Random slice split (leaky)")
    ax.set_xticks(x, labels, fontsize=8)
    lo = min(min(patient_metrics[k], random_metrics[k]) for k in keys)
    ax.set_ylim(max(0.0, lo - 0.08), 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Leakage effect: random vs patient-level split (test set)", fontsize=10)
    ax.legend(fontsize=8)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_gradcam(examples, path):
    """examples: list of (PIL image, cam array, mask array or None, caption).

    Rows: MRI slice, Grad-CAM overlay, and (where a tumour mask exists) the
    expert mask outline over the slice, so a reader can judge whether the
    saliency actually lands on the tumour.
    """
    n = len(examples)
    has_mask = any(m is not None for _, _, m, _ in examples)
    rows = 3 if has_mask else 2
    fig, axes = plt.subplots(rows, n, figsize=(2.3 * n, 2.3 * rows))
    axes = np.atleast_2d(axes)
    for j, (img, cam, mask, caption) in enumerate(examples):
        axes[0, j].imshow(img, cmap="gray")
        axes[0, j].set_title(caption, fontsize=7.5)
        axes[0, j].axis("off")
        axes[1, j].imshow(img, cmap="gray")
        axes[1, j].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[1, j].axis("off")
        if has_mask:
            axes[2, j].imshow(img, cmap="gray")
            if mask is not None:
                axes[2, j].contour(mask, levels=[0.5], colors="lime", linewidths=1.2)
            axes[2, j].axis("off")
    axes[0, 0].set_ylabel("MRI slice", fontsize=9)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=9)
    if has_mask:
        axes[2, 0].set_ylabel("Expert mask", fontsize=9)
    fig.suptitle("Grad-CAM saliency (held-out patients)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)
