"""Shared evaluation pipeline: DB loading, GT prep, curve computation."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from narw_benchmark.data.annotations import load_ground_truth_from_csv
from narw_benchmark.data.db import ensure_db_file
from narw_benchmark.data.models import split_pair_name
from narw_benchmark.data.possibly_policy import (
    PossiblyPolicy,
    load_possibly_intervals,
    parse_possibly_policy,
)
from narw_benchmark.utils import datetime64_to_epoch_sec, timestamp_to_epoch_sec
from narw_benchmark.scoring.curves import (
    apply_moving_average,
    apply_nms_1d,
    build_discard_mask_for_segments,
    compute_variable_length_curves,
    compute_segment_roc_from_gt,
    compute_fixed_window_curves,
)
from narw_benchmark.viz.aggregate import (
    average_precision,
    recall_at_fp_targets,
    roc_auc,
)


@dataclass(frozen=True)
class EvaluationContext:
    """Prepared inference data and ground truth for one evaluation run."""

    df: pd.DataFrame
    gt_starts_sec: np.ndarray
    gt_ends_sec: np.ndarray
    total_hours: float
    policy: PossiblyPolicy = PossiblyPolicy.DEFAULT
    negative_starts_sec: np.ndarray | None = None
    negative_ends_sec: np.ndarray | None = None


def load_inference_df(db_path: Path) -> pd.DataFrame:
    """Load all inference rows from the SQLite DB."""
    db_path = ensure_db_file(Path(db_path))
    conn = sqlite3.connect(str(db_path))
    df = pd.read_sql_query(
        "SELECT date, call, models FROM inference_results", conn,
    )
    conn.close()
    df["date_dt"] = pd.to_datetime(df["date"], format="mixed")
    return df


def prepare_evaluation_context(
    db_path: Path,
    gt_csv: Path,
    *,
    include_possibly: bool = False,
    mask_possibly: bool = False,
    strict_possibly: bool = False,
    policy: PossiblyPolicy | None = None,
) -> EvaluationContext:
    """Load DB + GT and apply the selected ``Possibly_Detected`` policy."""
    if policy is None:
        policy = parse_possibly_policy(
            include_possibly=include_possibly,
            mask_possibly=mask_possibly,
            strict_possibly=strict_possibly,
        )

    if policy == PossiblyPolicy.INCLUDE:
        confidences = ("Detected", "Possibly_Detected")
    else:
        confidences = ("Detected",)

    gt_s_sec, gt_e_sec = load_ground_truth_from_csv(
        gt_csv, species="RIWH", confidences=confidences,
    )

    df = load_inference_df(db_path).sort_values("date_dt").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"Empty inference DB: {db_path}")

    t_min, t_max = df["date_dt"].min(), df["date_dt"].max()
    total_hours = (t_max - t_min).total_seconds() / 3600.0
    db_start_sec = timestamp_to_epoch_sec(t_min)
    db_end_sec = timestamp_to_epoch_sec(t_max)

    mask_span = (gt_s_sec < db_end_sec) & (gt_e_sec > db_start_sec)
    gt_s_sec, gt_e_sec = gt_s_sec[mask_span], gt_e_sec[mask_span]

    negative_starts: np.ndarray | None = None
    negative_ends: np.ndarray | None = None

    if policy == PossiblyPolicy.MASK:
        poss_s, poss_e = load_possibly_intervals(gt_csv, db_start_sec, db_end_sec)
        if poss_s.size > 0:
            discard = build_discard_mask_for_segments(df["date_dt"], poss_s, poss_e)
            n_disc = int(discard.sum())
            if n_disc:
                print(f"Masked {n_disc} segments (Possibly_Detected).")
                df = df.loc[~discard].reset_index(drop=True)
    elif policy == PossiblyPolicy.STRICT:
        poss_s, poss_e = load_possibly_intervals(gt_csv, db_start_sec, db_end_sec)
        if poss_s.size > 0:
            negative_starts, negative_ends = poss_s, poss_e
            print(
                f"Strict policy: {poss_s.size} Possibly_Detected intervals "
                "treated as negative zones."
            )

    return EvaluationContext(
        df=df,
        gt_starts_sec=gt_s_sec,
        gt_ends_sec=gt_e_sec,
        total_hours=total_hours,
        policy=policy,
        negative_starts_sec=negative_starts,
        negative_ends_sec=negative_ends,
    )


def compose_ensemble_df(
    df: pd.DataFrame,
    model_a: str,
    model_b: str,
    ensemble_name: str,
) -> pd.DataFrame:
    """Average ``call`` scores of two singles at matching timestamps."""
    da = df.loc[df["models"] == model_a, ["date_dt", "date", "call"]].copy()
    db = df.loc[df["models"] == model_b, ["date_dt", "call"]].copy()
    if da.empty or db.empty:
        return pd.DataFrame()
    merged = da.merge(db, on="date_dt", how="inner", suffixes=("_a", "_b"))
    if merged.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        "date": merged["date"],
        "date_dt": merged["date_dt"],
        "call": (merged["call_a"].astype(float) + merged["call_b"].astype(float)) / 2.0,
        "models": ensemble_name,
    }).sort_values("date_dt").reset_index(drop=True)


def get_model_df(df: pd.DataFrame, model: str) -> pd.DataFrame:
    """Rows for *model*: DB singles, or on-the-fly score-level mean for ``a+b``."""
    pair = split_pair_name(model)
    if pair is not None:
        return compose_ensemble_df(df, pair[0], pair[1], model)
    stored = df.loc[df["models"] == model]
    if not stored.empty:
        return stored.copy().sort_values("date_dt").reset_index(drop=True)
    return pd.DataFrame()


def compute_curves_for_model(
    model: str,
    df: pd.DataFrame,
    gt_s_sec: np.ndarray,
    gt_e_sec: np.ndarray,
    total_hours: float,
    *,
    with_nms: bool = False,
    nms_base_thr: float = 0.05,
    n_thresholds: int = 200,
    variable_length: bool = False,
    moving_avg: int = 2,
    min_frames: int = 2,
    max_frames: int = 50,
    window_sec: float = 2.0,
    negative_starts_sec: np.ndarray | None = None,
    negative_ends_sec: np.ndarray | None = None,
) -> dict[str, np.ndarray] | None:
    """Compute PR, FP/h, and ROC curves for one model."""
    df_m = get_model_df(df, model)
    if df_m.empty:
        print(f"  Skip {model}: not in DB and cannot compose from constituents")
        return None
    if split_pair_name(model):
        print("  Composed on-the-fly from constituents")

    neg_kw = {
        "negative_starts_sec": negative_starts_sec,
        "negative_ends_sec": negative_ends_sec,
    }

    if variable_length:
        raw_scores = df_m["call"].astype(float).values
        smoothed = apply_moving_average(raw_scores, moving_avg)
        times_sec = datetime64_to_epoch_sec(df_m["date_dt"].values)
        prec, rec, fp_h = compute_variable_length_curves(
            gt_s_sec, gt_e_sec, times_sec, smoothed, total_hours,
            n_thresholds=n_thresholds,
            min_frames=min_frames, max_frames=max_frames,
            **neg_kw,
        )
        df_roc = df_m.copy()
        df_roc["call"] = smoothed
    else:
        if with_nms:
            df_m = apply_nms_1d(df_m, window_sec=window_sec, base_threshold=nms_base_thr)
        prec, rec, fp_h = compute_fixed_window_curves(
            gt_s_sec, gt_e_sec, df_m, total_hours,
            n_thresholds=n_thresholds, window_sec=window_sec,
            **neg_kw,
        )
        df_roc = get_model_df(df, model)

    fpr, tpr = compute_segment_roc_from_gt(
        gt_s_sec, gt_e_sec, df_roc,
        n_thresholds=n_thresholds, window_sec=window_sec,
        **neg_kw,
    )

    return {
        "prec": prec,
        "rec": rec,
        "fp_h": fp_h,
        "fpr": fpr,
        "tpr": tpr,
        "ap": average_precision(rec, prec),
        "auc": roc_auc(fpr, tpr),
        "recall_at_fp": recall_at_fp_targets(fp_h, rec),
    }


def attach_scalar_stats(agg: dict, curves: list[dict]) -> dict:
    """Add ap_mean/auc_mean from per-run scalars (matches paper tables)."""
    if not agg or not curves:
        return agg
    out = dict(agg)
    ap_vals = [c["ap"] for c in curves]
    auc_vals = [c["auc"] for c in curves]
    out["ap_mean"] = float(np.mean(ap_vals))
    out["auc_mean"] = float(np.mean(auc_vals))
    if len(ap_vals) > 1:
        out["ap_std"] = float(np.std(ap_vals, ddof=1))
        out["auc_std"] = float(np.std(auc_vals, ddof=1))
    else:
        out["ap_std"] = 0.0
        out["auc_std"] = 0.0
    return out
