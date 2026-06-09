#!/usr/bin/env python3
"""Evaluate detectors on the DCLDE 2013 RIWH benchmark."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from narw_benchmark.config import DEFAULT_DEMO_DB, DEFAULT_GT_CSV, DEFAULT_OUTPUT_DIR
from narw_benchmark.data.models import (
    add_seed_group_args,
    list_models,
    resolve_evaluation_models,
    seed_group_label,
    seeds_from_args,
)
from narw_benchmark.data.possibly_policy import add_possibly_policy_args, policy_label, possibly_policy_from_args
from narw_benchmark.pipeline import compute_curves_for_model, prepare_evaluation_context
from narw_benchmark.viz.plots import (
    build_aggregate_series,
    plot_aggregate_figures,
    plot_eval_figures,
    write_summary_log,
)

def _write_per_model_log(
    curves: dict[str, dict],
    out_path: Path,
    *,
    total_hours: float,
    n_gt: int,
    models: list[str],
    mode_desc: str,
    possibly_policy: str,
) -> None:
    policy_str = f"possibly={possibly_policy}"
    lines = [
        f"DCLDE 2015 evaluation ({mode_desc}; {policy_str})".strip(),
        f"Duration covered: {total_hours:.2f} h",
        f"GT annotations (RIWH): {n_gt}",
        f"Models: {', '.join(models)}",
        "",
    ]
    for model, c in curves.items():
        lines.append(f"{model}:")
        lines.append(f"  AP = {c['ap']:.4f}")
        for ft, rv in sorted(c.get("recall_at_fp", {}).items()):
            lines.append(f"  Recall @ {ft:.0f} FP/h = {rv:.4f}")
        lines.append(f"  AUC ROC = {c['auc']:.4f}")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {out_path}")


def _write_latex_table(curves: dict[str, dict], out_path: Path, method_str: str) -> None:
    import numpy as np

    fp_cols = sorted({ft for c in curves.values() for ft in c.get("recall_at_fp", {})})
    best_ap = max(c["ap"] for c in curves.values()) if curves else 0.0
    best_auc = max(c["auc"] for c in curves.values()) if curves else 0.0
    best_recall_at: dict[float, float] = {}
    for ft in fp_cols:
        vals = [c["recall_at_fp"].get(ft, -1.0) for c in curves.values()]
        best_recall_at[ft] = max(vals)

    def _bold_if_best(val: float, best: float) -> str:
        s = f"{val:.3f}"
        return f"\\textbf{{{s}}}" if abs(val - best) < 1e-6 else s

    tex_lines = [
        r"\begin{table*}[ht]",
        r"\centering",
        r"\caption{Evaluation results on the DCLDE 2013 72-hour test set under the "
        r"DCLDE 2015 overlap-based scoring protocol "
        + method_str
        + r". Recall is reported at standard FP/h operating points via linear "
        r"interpolation. The segment-level ROC AUC is computed on balanced "
        r"positive/negative classes. Best result in each column is shown in "
        r"\textbf{bold}.}",
        r"\label{tab:results}",
        r"\setlength{\tabcolsep}{10pt}",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\begin{tabular}{l" + "c" * (2 + len(fp_cols)) + "}",
        r"\hline",
        " & ".join(
            ["\\textbf{Model}", "\\textbf{AP}"]
            + [f"\\textbf{{Recall @ {ft:.0f}\\,FP/h}}" for ft in fp_cols]
            + ["\\textbf{AUC ROC}"]
        ) + r" \\",
        r"\hline",
    ]

    for model, c in curves.items():
        ap_s = _bold_if_best(c["ap"], best_ap)
        auc_s = _bold_if_best(c["auc"], best_auc)
        recall_cells = []
        for ft in fp_cols:
            rv = c["recall_at_fp"].get(ft, float("nan"))
            if np.isnan(rv):
                recall_cells.append("---")
            else:
                recall_cells.append(_bold_if_best(rv, best_recall_at[ft]))
        tex_lines.append(
            f"{model:30s} & {ap_s} & {' & '.join(recall_cells)} & {auc_s} \\\\"
        )

    tex_lines.extend([r"\hline", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"Saved: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate models on the DCLDE 2013 RIWH benchmark.",
    )
    ap.add_argument("--db", type=Path, default=DEFAULT_DEMO_DB)
    ap.add_argument("--gt-csv", type=Path, default=DEFAULT_GT_CSV)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    add_possibly_policy_args(ap)
    ap.add_argument("--with-nms", action="store_true")
    ap.add_argument("--nms-base-thr", type=float, default=0.05)
    ap.add_argument(
        "--variable-length", action="store_true",
        help="Moving-average smoothing + variable-length detections.",
    )
    ap.add_argument("--moving-avg", type=int, default=2)
    ap.add_argument("--min-frames", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=50)
    ap.add_argument(
        "--models", nargs="*", default=None,
        help="Subset of model IDs (default: all models in the DB).",
    )
    ap.add_argument(
        "--no-figures", action="store_true",
        help="Skip PNG figures.",
    )
    add_seed_group_args(ap, include_aggregate=True)
    args = ap.parse_args()

    if args.variable_length and args.with_nms:
        print("Warning: --variable-length and --with-nms are mutually exclusive. Using --variable-length.")
        args.with_nms = False

    policy = possibly_policy_from_args(args)
    ctx = prepare_evaluation_context(args.db, args.gt_csv, policy=policy)
    df, gt_s_sec, gt_e_sec, total_hours = (
        ctx.df, ctx.gt_starts_sec, ctx.gt_ends_sec, ctx.total_hours,
    )
    print(f"Duration covered: {total_hours:.2f} h")
    if gt_s_sec.size == 0:
        print("No GT annotations within the DB time span.")
        return

    db_models = list_models(df)
    models = resolve_evaluation_models(
        db_models,
        models=args.models,
        seeds=args.seeds,
        seed_prefix=args.seed_prefix,
        with_ensembles=args.with_ensembles,
    )

    run_stamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    run_dir = args.out_dir / run_stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {run_dir}")
    print(f"DB singles ({len(db_models)}): {', '.join(db_models)}")
    print(f"Evaluating {len(models)} model(s): {', '.join(models)}")

    mode_label = (
        "variable-length" if args.variable_length
        else ("NMS" if args.with_nms else "fixed-window")
    )
    print(f"Post-processing: {mode_label}")

    curves: dict[str, dict] = {}
    for mi, model in enumerate(models, 1):
        print(f"\n[{mi}/{len(models)}] {model}")
        c = compute_curves_for_model(
            model, df, gt_s_sec, gt_e_sec, total_hours,
            with_nms=args.with_nms,
            nms_base_thr=args.nms_base_thr,
            variable_length=args.variable_length,
            moving_avg=args.moving_avg,
            min_frames=args.min_frames,
            max_frames=args.max_frames,
            negative_starts_sec=ctx.negative_starts_sec,
            negative_ends_sec=ctx.negative_ends_sec,
        )
        if c:
            curves[model] = c
            print(f"  AP={c['ap']:.4f}  AUC={c['auc']:.4f}")

    seed_ids: list[str] = []
    if args.aggregate and curves:
        seed_ids = seeds_from_args(args, list(curves.keys()))
        if len(seed_ids) < 2:
            print(
                f"Warning: seed group has {len(seed_ids)} run(s); "
                "SD needs ≥2 seeds. Use --seeds or --seed-prefix."
            )
        print(f"Seed group ({len(seed_ids)}): {', '.join(seed_ids) or '(none)'}")
        agg, series_meta = build_aggregate_series(
            curves,
            reference_id=args.reference_model,
            single_ids=seed_ids,
            seeds_label=seed_group_label(seed_ids, seed_prefix=args.seed_prefix),
        )
        if not args.no_figures:
            plot_aggregate_figures(
                paper=agg, series_meta=series_meta,
                curves_by_model=curves, figs_dir=run_dir,
                show_individual=False, single_ids=seed_ids,
            )
        write_summary_log(
            agg, series_meta, curves,
            run_dir / "results_aggregate.txt",
            with_nms=args.with_nms,
            possibly_policy=policy_label(policy),
            single_ids=seed_ids,
        )
    elif not args.no_figures and curves:
        plot_eval_figures(curves, run_dir)

    if args.variable_length:
        mode_desc = (
            f"variable-length (moving_avg={args.moving_avg}, "
            f"min_frames={args.min_frames}, max_frames={args.max_frames})"
        )
        method_str = (
            f"with moving-average post-processing (window={args.moving_avg}, "
            f"min\\_frames={args.min_frames}, max\\_frames={args.max_frames})"
        )
    elif args.with_nms:
        mode_desc = "with NMS"
        method_str = "with temporal NMS"
    else:
        mode_desc = "fixed-window (no NMS)"
        method_str = "with fixed 2\\,s windows"

    _write_per_model_log(
        curves, run_dir / "results_eval.txt",
        total_hours=total_hours, n_gt=gt_s_sec.size,
        models=models, mode_desc=mode_desc,
        possibly_policy=policy_label(policy),
    )
    if curves:
        _write_latex_table(curves, run_dir / "results_eval.tex", method_str)


if __name__ == "__main__":
    main()
