"""Metrik, pemilihan ambang, dan plot evaluasi."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metrics(y, proba, threshold: float, prefix: str = "") -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    out = {
        "f1": f1_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "pr_auc": average_precision_score(y, proba) if len(np.unique(y)) > 1 else float("nan"),
        "roc_auc": roc_auc_score(y, proba) if len(np.unique(y)) > 1 else float("nan"),
        "positive_rate": float(np.mean(y)),
    }
    return {f"{prefix}{k}": round(float(v), 4) for k, v in out.items()}


def best_threshold(y, proba, min_recall: float = 0.0) -> float:
    """Ambang dengan F1 tertinggi di antara ambang yang recall-nya >= min_recall (cadangan: F1 tertinggi)."""
    prec, rec, thr = precision_recall_curve(y, proba)
    prec, rec = prec[:-1], rec[:-1]
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    ok = rec >= min_recall
    idx = np.argmax(np.where(ok, f1, -1)) if ok.any() else np.argmax(f1)
    return float(np.floor(thr[idx] * 1e4) / 1e4)   # bulatkan ke bawah agar recall tetap >= syarat


def save_plots(y, proba, threshold: float, out_dir: Path, tag: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_path, pr_path = out_dir / f"confusion_matrix_{tag}.png", out_dir / f"pr_curve_{tag}.png"
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(y, (proba >= threshold).astype(int), ax=ax, colorbar=False,
                                            display_labels=["tidak ada", "hotspot"])
    ax.set_title(f"Confusion matrix ({tag}), ambang {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=110)
    plt.close(fig)
    prec, rec, _ = precision_recall_curve(y, proba)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(rec, prec)
    ax.axhline(np.mean(y), ls="--", lw=1, color="gray", label="acak")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Kurva PR ({tag}), AP={average_precision_score(y, proba):.3f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(pr_path, dpi=110)
    plt.close(fig)
    return [cm_path, pr_path]
