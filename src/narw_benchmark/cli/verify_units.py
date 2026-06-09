#!/usr/bin/env python3
"""Verify scoring units (N_gt) and Recall@FP/h consistency."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from narw_benchmark.config import (
    APPENDIX_DETECTED,
    DEFAULT_DEMO_DB,
    DEFAULT_GT_CSV,
    DEFAULT_OUTPUT_DIR,
    TEST_DAYS,
)
from narw_benchmark.data.models import list_models
from narw_benchmark.data.annotations import load_ground_truth_from_csv
from narw_benchmark.data.possibly_policy import add_possibly_policy_args, policy_label, possibly_policy_from_args
from narw_benchmark.pipeline import compute_curves_for_model, load_inference_df, prepare_evaluation_context
from narw_benchmark.scoring.curves import apply_nms_1d, segments_to_intervals_sec
from narw_benchmark.scoring.dclde2015 import dclde2015_score
from narw_benchmark.utils import timestamp_to_epoch_sec
from narw_benchmark.viz.aggregate import aggregate_curves_threshold_aligned, recall_at_fp_targets


def _load_gt_rows(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    sp = df["Species"].astype(str).str.strip()
    conf = df["Detection_Confidence"].astype(str).str.strip()
    mask = (sp == "RIWH") & (conf == "Detected")
    df = df.loc[mask].copy()
    start = pd.to_datetime(df["Start_DateTime_ISO8601"])
    end = pd.to_datetime(df["End_DateTime_ISO8601"])
    if start.dt.tz is not None:
        start = start.dt.tz_localize(None)
        end = end.dt.tz_localize(None)
    valid = (~start.isna()) & (~end.isna()) & (end > start)
    df = df.loc[valid].copy()
    df["start_dt"] = start[valid].values
    df["end_dt"] = end[valid].values
    df["day"] = pd.to_datetime(df["start_dt"]).dt.strftime("%Y-%m-%d")
    df["start_sec"] = df["start_dt"].values.astype("datetime64[ns]").astype(np.int64) / 1e9
    df["end_sec"] = df["end_dt"].values.astype("datetime64[ns]").astype(np.int64) / 1e9
    return df


def _gt_for_scoring(gt_df, db_start_sec, db_end_sec, *, test_days_only: bool):
    sub = gt_df
    if test_days_only:
        sub = sub[sub["day"].isin(TEST_DAYS)].copy()
    mask = (sub["start_sec"].values < db_end_sec) & (sub["end_sec"].values > db_start_sec)
    sub = sub.loc[mask].copy()
    return sub["start_sec"].values, sub["end_sec"].values, sub


def _recall_at_threshold(gt_s, gt_e, df_m, thr, total_hours, *, window_sec=2.0):
    scores = df_m["call"].astype(float).values
    sel = df_m[scores >= thr]
    if sel.empty:
        res = dclde2015_score(gt_s, gt_e, np.array([]), np.array([]))
    else:
        det_s, det_e = segments_to_intervals_sec(sel["date_dt"], window_sec)
        res = dclde2015_score(gt_s, gt_e, det_s, det_e)
    n_matched = int((res["truthMatches"] > 0).sum())
    n_gt = int(res["N_gt"])
    recall = float(res["recall"])
    n_fp = int(res["falsePosI"].sum())
    fp_h = n_fp / total_hours if total_hours > 0 else 0.0
    return {
        "recall": recall, "n_matched": n_matched, "n_gt": n_gt,
        "n_fp": n_fp, "fp_h": fp_h, "precision": float(res["precision"]),
    }


def main() -> None:
    default_out = DEFAULT_OUTPUT_DIR / "scoring_verification.txt"

    ap = argparse.ArgumentParser(description="Verify N_gt and Recall@FP/h units.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DEMO_DB)
    ap.add_argument("--gt-csv", type=Path, default=DEFAULT_GT_CSV)
    ap.add_argument("--out", type=Path, default=default_out)
    ap.add_argument("--with-nms", action="store_true")
    add_possibly_policy_args(ap)
    ap.add_argument("--export-gt-csv", action="store_true")
    ap.add_argument(
        "--models", nargs="*", default=None,
        help="Models to check (default: all in the DB).",
    )
    ap.add_argument("--skip-curves", action="store_true")
    args = ap.parse_args()

    policy = possibly_policy_from_args(args)
    lines = [
        "Scoring unit verification (DCLDE 2015 reimplementation)",
        f"DB: {args.db}",
        f"GT CSV: {args.gt_csv}",
        f"NMS={args.with_nms}  possibly_policy={policy_label(policy)}",
        "",
    ]

    gt_df = _load_gt_rows(args.gt_csv)
    lines.append(f"All RIWH Detected rows in CSV (valid intervals): {len(gt_df)}")

    df = load_inference_df(args.db).sort_values("date_dt").reset_index(drop=True)
    t_min, t_max = df["date_dt"].min(), df["date_dt"].max()
    total_hours = (t_max - t_min).total_seconds() / 3600.0
    db_start = timestamp_to_epoch_sec(t_min)
    db_end = timestamp_to_epoch_sec(t_max)
    lines.append(f"Inference span: {t_min} → {t_max}  ({total_hours:.2f} h)")
    lines.append("")

    lines.append("=== N_gt: one Detected annotation → one [t^gt_s, t^gt_e] interval ===")
    gt_s, gt_e, gt_sub = _gt_for_scoring(gt_df, db_start, db_end, test_days_only=True)
    n_gt = len(gt_s)
    lines.append(f"Test days {TEST_DAYS}: {n_gt} intervals")
    day_ok = True
    for day in TEST_DAYS:
        n_day = int((gt_sub["day"] == day).sum())
        ref = APPENDIX_DETECTED[day]
        ok = n_day == ref
        day_ok = day_ok and ok
        lines.append(f"  {day}: {n_day}  (appendix Events={ref})  {'OK' if ok else 'MISMATCH'}")
    lines.append(f"Sum per day: {sum(APPENDIX_DETECTED.values())}  (expected 1413)")
    lines.append(f"Match appendix total: {'YES' if n_gt == 1413 and day_ok else 'CHECK'}")
    lines.append("")

    if args.export_gt_csv:
        export_path = args.out.parent / "gt_intervals_test_detected.csv"
        gt_sub.to_csv(export_path, index=False)
        lines.append(f"Exported GT intervals: {export_path}")
        lines.append("")

    ctx = None
    if policy.value != "default":
        ctx = prepare_evaluation_context(args.db, args.gt_csv, policy=policy)
        df = ctx.df
        gt_s, gt_e, total_hours = ctx.gt_starts_sec, ctx.gt_ends_sec, ctx.total_hours
        lines.append(f"Applied Possibly_Detected policy: {policy_label(policy)}")
        lines.append("")

    if args.skip_curves:
        text = "\n".join(lines) + "\n"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(text)
        return

    lines.append("=== Recall@FP/h: linear interp on (FP/h, recall) curve ===")
    lines.append("")

    models_to_check = args.models or list_models(df)
    for model in models_to_check:
        if model not in df["models"].unique():
            lines.append(f"{model}: not in DB, skipped")
            continue
        curves = compute_curves_for_model(
            model, df, gt_s, gt_e, total_hours,
            with_nms=args.with_nms, nms_base_thr=0.05,
            negative_starts_sec=ctx.negative_starts_sec if ctx else None,
            negative_ends_sec=ctx.negative_ends_sec if ctx else None,
        )
        if not curves:
            continue
        fp_h, rec = curves["fp_h"], curves["rec"]
        r_at = recall_at_fp_targets(fp_h, rec, targets=(5.0, 20.0))
        lines.append(f"--- {model} ---")
        lines.append(f"  AP={curves['ap']:.4f}  AUC={curves['auc']:.4f}")
        for ft in (5.0, 20.0):
            rv = r_at.get(ft, float("nan"))
            lines.append(f"  Recall@{int(ft)} FP/h: interp={rv:.4f}")
        lines.append("")

    text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
