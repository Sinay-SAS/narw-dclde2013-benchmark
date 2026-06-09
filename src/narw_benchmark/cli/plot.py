#!/usr/bin/env python3
"""Plot evaluation figures from the inference DB or a saved curve bundle."""

from __future__ import annotations

import argparse
import sys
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
from narw_benchmark.data.possibly_policy import add_possibly_policy_args, possibly_policy_from_args
from narw_benchmark.pipeline import compute_curves_for_model, prepare_evaluation_context
from narw_benchmark.viz.io import load_curve_bundle
from narw_benchmark.viz.plots import (
    apply_style,
    build_aggregate_series,
    export_paper_curves,
    plot_aggregate_figures,
    plot_eval_figures,
    prepare_meta,
    replot_from_bundle,
    write_summary_log,
)


def _plot_from_db(args: argparse.Namespace) -> None:
    if not args.db.exists():
        print(f"DB not found: {args.db}")
        sys.exit(1)

    policy = possibly_policy_from_args(args)
    ctx = prepare_evaluation_context(args.db, args.gt_csv, policy=policy)
    df, gt_s_sec, gt_e_sec, total_hours = (
        ctx.df, ctx.gt_starts_sec, ctx.gt_ends_sec, ctx.total_hours,
    )
    print(f"GT intervals: {gt_s_sec.size}")

    db_models = list_models(df)
    target = resolve_evaluation_models(
        db_models,
        models=args.models,
        seeds=args.seeds,
        seed_prefix=args.seed_prefix,
        with_ensembles=args.with_ensembles,
    )

    print(
        f"Duration: {total_hours:.2f} h  |  "
        f"DB: {len(db_models)}  |  to plot: {len(target)}"
    )
    curves_by_model: dict[str, dict] = {}
    for i, model in enumerate(target, 1):
        print(f"\n[{i}/{len(target)}] {model}")
        c = compute_curves_for_model(
            model, df, gt_s_sec, gt_e_sec, total_hours,
            with_nms=args.with_nms, nms_base_thr=0.05,
            negative_starts_sec=ctx.negative_starts_sec,
            negative_ends_sec=ctx.negative_ends_sec,
        )
        if c:
            curves_by_model[model] = c
            print(f"  AP={c['ap']:.4f}  AUC={c['auc']:.4f}")

    stamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    run_dir = args.figs_dir.parent / f"curves_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate:
        seed_ids = seeds_from_args(args, list(curves_by_model.keys()))
        if len(seed_ids) < 2:
            print(
                f"Warning: seed group has {len(seed_ids)} run(s); "
                "SD bands need ≥2 seeds. Use --seeds or --seed-prefix."
            )
        print(f"Seed group ({len(seed_ids)}): {', '.join(seed_ids) or '(none)'}")
        agg, series_meta = build_aggregate_series(
            curves_by_model,
            reference_id=args.reference_model,
            single_ids=seed_ids,
            seeds_label=seed_group_label(seed_ids, seed_prefix=args.seed_prefix),
        )
        if not args.no_export:
            npz_path, meta_path = export_paper_curves(
                agg, series_meta, stem=args.curve_stem,
                with_nms=args.with_nms,
                possibly_policy=policy.value,
            )
            print(f"Saved curve bundle: {npz_path}")
            print(f"Saved curve meta:   {meta_path}")
        plot_aggregate_figures(
            paper=agg, series_meta=series_meta,
            curves_by_model=curves_by_model, figs_dir=args.figs_dir,
            show_individual=args.show_individual, single_ids=seed_ids,
            dpi=args.dpi,
        )
        write_summary_log(
            agg, series_meta, curves_by_model,
            run_dir / "results_curves.txt",
            with_nms=args.with_nms, possibly_policy=policy.value, single_ids=seed_ids,
        )
        write_summary_log(
            agg, series_meta, curves_by_model,
            args.figs_dir / "results_curves.txt",
            with_nms=args.with_nms, possibly_policy=policy.value, single_ids=seed_ids,
        )
    else:
        plot_eval_figures(curves_by_model, args.figs_dir, dpi=args.dpi)


def _plot_from_bundle(args: argparse.Namespace) -> None:
    meta, series, _ = load_curve_bundle(args.from_bundle)
    meta = prepare_meta(meta, style=args.style)
    apply_style(args.style)

    out_dir = args.figs_dir if args.style == "default" else args.figs_dir / f"styled_{args.style}"

    if not args.band_only:
        replot_from_bundle(
            meta=meta, series=series, out_dir=out_dir, dpi=args.dpi,
            show_band=False, style=args.style,
        )
    if not args.mean_only:
        replot_from_bundle(
            meta=meta, series=series, out_dir=out_dir, dpi=args.dpi,
            show_band=True, style=args.style,
        )


def main() -> None:
    default_figs = DEFAULT_OUTPUT_DIR / "figs"
    default_curve_stem = default_figs / "curve_data" / "curves"

    ap = argparse.ArgumentParser(
        description="Plot evaluation figures from the inference DB.",
    )
    ap.add_argument(
        "--from-bundle", type=Path, default=None, metavar="STEM",
        help="Replot from a saved curve bundle (skip DB recompute). Stem without extension.",
    )
    ap.add_argument("--db", type=Path, default=DEFAULT_DEMO_DB)
    ap.add_argument("--gt-csv", type=Path, default=DEFAULT_GT_CSV)
    ap.add_argument("--figs-dir", type=Path, default=default_figs)
    ap.add_argument("--with-nms", action="store_true")
    add_possibly_policy_args(ap)
    add_seed_group_args(ap, include_aggregate=True)
    ap.add_argument("--show-individual", action="store_true")
    ap.add_argument("--curve-stem", type=Path, default=default_curve_stem)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument(
        "--style", choices=("default", "paper", "accessible"),
        default="accessible",
        help="Plot style (--from-bundle only).",
    )
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--band-only", action="store_true", help="--from-bundle only.")
    ap.add_argument("--mean-only", action="store_true", help="--from-bundle only.")
    args = ap.parse_args()

    if args.from_bundle is not None:
        _plot_from_bundle(args)
    else:
        _plot_from_db(args)


if __name__ == "__main__":
    main()
