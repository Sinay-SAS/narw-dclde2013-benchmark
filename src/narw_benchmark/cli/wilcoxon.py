#!/usr/bin/env python3
"""One-sided Wilcoxon signed-rank tests for ensemble vs single models."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy import stats

from narw_benchmark.config import DEFAULT_DEMO_DB, DEFAULT_GT_CSV, DEFAULT_OUTPUT_DIR
from narw_benchmark.data.models import (
    add_seed_group_args,
    list_models,
    pairs_among_singles,
    resolve_evaluation_models,
    seeds_from_args,
)
from narw_benchmark.data.possibly_policy import add_possibly_policy_args, possibly_policy_from_args
from narw_benchmark.pipeline import compute_curves_for_model, prepare_evaluation_context

METRICS = ("ap", "recall_5", "recall_20", "auc")
METRIC_LABELS = {
    "ap": "AP",
    "recall_5": "Recall@5 FP/h",
    "recall_20": "Recall@20 FP/h",
    "auc": "AUC",
}


def _metric_from_curve(c: dict, name: str) -> float:
    if name == "ap":
        return float(c["ap"])
    if name == "auc":
        return float(c["auc"])
    ft = 5.0 if name == "recall_5" else 20.0
    return float(c.get("recall_at_fp", {}).get(ft, np.nan))


def _eval_models(
    models, df, gt_s, gt_e, total_hours, with_nms, *, neg_s=None, neg_e=None,
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for m in models:
        c = compute_curves_for_model(
            m, df, gt_s, gt_e, total_hours, with_nms=with_nms, nms_base_thr=0.05,
            negative_starts_sec=neg_s, negative_ends_sec=neg_e,
        )
        if c:
            out[m] = c
    return out


def _wilcoxon_greater(deltas: np.ndarray) -> tuple[int, int, float, float]:
    d = np.asarray(deltas, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    wins = int(np.sum(d > 0))
    med = float(np.median(d)) if n else float("nan")
    if n == 0:
        return wins, n, med, float("nan")
    if np.all(d == 0):
        return wins, n, med, 1.0
    try:
        res = stats.wilcoxon(d, alternative="greater", method="exact")
        p = float(res.pvalue)
    except ValueError:
        res = stats.wilcoxon(d, alternative="greater", method="asymptotic")
        p = float(res.pvalue)
    return wins, n, med, p


def run_tests(
    curves: dict[str, dict],
    single_ids: list[str],
    *,
    reference_id: str | None = None,
) -> dict:
    pairs = list(itertools.combinations(single_ids, 2))
    ref_metrics = (
        {k: _metric_from_curve(curves[reference_id], k) for k in METRICS}
        if reference_id and reference_id in curves else None
    )

    results: dict = {
        "pairs": [],
        "vs_mean_single": {},
        "vs_reference_e2": {},
        "vs_reference_single": {},
    }
    deltas_mean = {k: [] for k in METRICS}
    deltas_ref_e2 = {k: [] for k in METRICS}

    for a, b in pairs:
        en = pair_name(a, b)
        if en not in curves or a not in curves or b not in curves:
            continue
        row = {"pair": en, "metrics": {}}
        for k in METRICS:
            e2 = _metric_from_curve(curves[en], k)
            s1 = _metric_from_curve(curves[a], k)
            s2 = _metric_from_curve(curves[b], k)
            mean_s = 0.5 * (s1 + s2)
            d_mean = e2 - mean_s
            deltas_mean[k].append(d_mean)
            row["metrics"][k] = {"e2": e2, "mean_single": mean_s, "delta_vs_mean": d_mean}
            if ref_metrics is not None:
                d_ref = e2 - ref_metrics[k]
                deltas_ref_e2[k].append(d_ref)
                row["metrics"][k]["delta_vs_reference"] = d_ref
        results["pairs"].append(row)

    deltas_ref_single = {k: [] for k in METRICS}
    if ref_metrics is not None:
        for sid in single_ids:
            if sid not in curves or sid == reference_id:
                continue
            for k in METRICS:
                deltas_ref_single[k].append(
                    _metric_from_curve(curves[sid], k) - ref_metrics[k],
                )

    for k in METRICS:
        results["vs_mean_single"][k] = _wilcoxon_greater(np.array(deltas_mean[k]))
        if ref_metrics is not None:
            results["vs_reference_e2"][k] = _wilcoxon_greater(np.array(deltas_ref_e2[k]))
            results["vs_reference_single"][k] = _wilcoxon_greater(np.array(deltas_ref_single[k]))

    return results


def format_report(results: dict, *, reference_id: str | None) -> str:
    lines = ["Wilcoxon signed-rank tests (one-sided greater)", ""]

    lines.append("Ensemble vs mean of constituent singles (per pair):")
    for k in METRICS:
        wins, n, med, p = results["vs_mean_single"][k]
        lines.append(f"  {METRIC_LABELS[k]}: {wins}/{n} pairs improve, median Δ={med:+.4f}, p={p:.4g}")

    if reference_id:
        lines.append("")
        lines.append(f"Ensemble vs {reference_id} (per pair):")
        for k in METRICS:
            wins, n, med, p = results["vs_reference_e2"][k]
            lines.append(
                f"  {METRIC_LABELS[k]}: {wins}/{n} pairs above {reference_id}, "
                f"median Δ={med:+.4f}, p={p:.4g}"
            )
        _, n_single, _, _ = results["vs_reference_single"]["ap"]
        lines.append("")
        lines.append(f"Singles vs {reference_id} (n={n_single}):")
        for k in METRICS:
            wins, n, med, p = results["vs_reference_single"][k]
            lines.append(
                f"  {METRIC_LABELS[k]}: {wins}/{n} above {reference_id}, "
                f"median Δ={med:+.4f}, p={p:.4g}"
            )

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Wilcoxon tests comparing ensemble and single models from the DB.",
    )
    ap.add_argument("--db", type=Path, default=DEFAULT_DEMO_DB)
    ap.add_argument("--gt-csv", type=Path, default=DEFAULT_GT_CSV)
    ap.add_argument("--with-nms", action="store_true")
    add_possibly_policy_args(ap)
    add_seed_group_args(ap, include_aggregate=False)
    ap.add_argument(
        "--reference-model", default=None,
        help="Baseline model ID (optional; enables vs-reference tests).",
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR / "wilcoxon.txt")
    args = ap.parse_args()

    ctx = prepare_evaluation_context(
        args.db, args.gt_csv, policy=possibly_policy_from_args(args),
    )
    db_models = list_models(ctx.df)
    single_ids = seeds_from_args(args, db_models)
    if args.reference_model and args.reference_model not in db_models:
        raise SystemExit(f"Reference model not in DB: {args.reference_model}")

    pair_names = pairs_among_singles(single_ids)
    models = resolve_evaluation_models(
        db_models,
        seeds=args.seeds,
        seed_prefix=args.seed_prefix,
        with_ensembles=args.with_ensembles or bool(pair_names),
    )
    if args.reference_model and args.reference_model not in models:
        models = [args.reference_model] + [m for m in models if m != args.reference_model]

    print(f"Loading {args.db} ...")
    print(f"Evaluating {len(models)} model(s) (NMS={args.with_nms}) ...")
    curves = _eval_models(
        models, ctx.df, ctx.gt_starts_sec, ctx.gt_ends_sec, ctx.total_hours,
        args.with_nms, neg_s=ctx.negative_starts_sec, neg_e=ctx.negative_ends_sec,
    )

    results = run_tests(curves, single_ids, reference_id=args.reference_model)
    text = format_report(results, reference_id=args.reference_model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
