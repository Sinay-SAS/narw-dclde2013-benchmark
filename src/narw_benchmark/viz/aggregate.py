"""
Aggregate evaluation curves across multiple runs (seeds / pairs).

Curves are aligned on a common threshold grid (linspace 0..1) so that mean and
standard deviation can be computed pointwise.  For display, PR and FP/h curves
are re-sorted by recall; ROC curves are sorted by FPR.
"""

from __future__ import annotations

import numpy as np


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal integration (numpy 1.x trapz / 2.x trapezoid)."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def average_precision(rec: np.ndarray, prec: np.ndarray) -> float:
    """AP via trapezoidal integration after sorting by recall."""
    if rec.size == 0:
        return 0.0
    idx = np.argsort(rec)
    return _trapz(prec[idx], rec[idx])


def roc_auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    if fpr.size == 0:
        return 0.0
    idx = np.argsort(fpr)
    return _trapz(tpr[idx], fpr[idx])


def recall_at_fp_targets(
    fp_h: np.ndarray,
    rec: np.ndarray,
    targets: tuple[float, ...] = (5.0, 20.0, 80.0),
) -> dict[float, float]:
    out: dict[float, float] = {}
    if fp_h.size == 0:
        return out
    idx = np.argsort(fp_h)
    fp_s, rec_s = fp_h[idx], rec[idx]
    for ft in targets:
        if fp_s.min() <= ft <= fp_s.max():
            out[ft] = float(np.interp(ft, fp_s, rec_s))
    return out


def aggregate_curves_threshold_aligned(
    curve_list: list[dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Pointwise mean and std on the shared threshold index."""
    if not curve_list:
        return {}
    keys = ("prec", "rec", "fp_h", "fpr", "tpr")
    stacked = {
        k: np.stack([c[k] for c in curve_list if c[k].size > 0], axis=0)
        for k in keys
    }
    out: dict[str, np.ndarray] = {}
    for k, arr in stacked.items():
        if arr.size == 0:
            out[k] = np.array([])
            out[f"{k}_std"] = np.array([])
            continue
        out[k] = arr.mean(axis=0)
        out[f"{k}_std"] = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(out[k])
    out["ap"] = average_precision(out["rec"], out["prec"])
    out["auc"] = roc_auc(out["fpr"], out["tpr"])
    ap_vals = [average_precision(c["rec"], c["prec"]) for c in curve_list]
    auc_vals = [roc_auc(c["fpr"], c["tpr"]) for c in curve_list]
    out["ap_std"] = float(np.std(ap_vals, ddof=1)) if len(ap_vals) > 1 else 0.0
    out["auc_std"] = float(np.std(auc_vals, ddof=1)) if len(auc_vals) > 1 else 0.0
    out["recall_at_fp"] = recall_at_fp_targets(out["fp_h"], out["rec"])
    out["n"] = len(curve_list)
    return out


def sort_pr_for_plot(rec: np.ndarray, prec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.argsort(rec)
    return rec[idx], prec[idx]


def sort_fp_for_plot(rec: np.ndarray, fp_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.argsort(fp_h)
    return rec[idx], fp_h[idx]


def sort_roc_for_plot(fpr: np.ndarray, tpr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.argsort(fpr)
    return fpr[idx], tpr[idx]
