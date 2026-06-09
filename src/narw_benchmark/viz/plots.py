"""Figure generation for PR, FP/h, and ROC curves."""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from narw_benchmark.config import PLOT_COLOR_CYCLE
from narw_benchmark.data.models import pair_models, single_models
from narw_benchmark.pipeline import attach_scalar_stats
from narw_benchmark.viz.aggregate import (
    aggregate_curves_threshold_aligned,
    sort_fp_for_plot,
    sort_pr_for_plot,
    sort_roc_for_plot,
)
from narw_benchmark.viz.io import save_curve_bundle

SINGLES_MEAN_KEY = "__singles_mean__"
PAIRS_MEAN_KEY = "__pairs_mean__"

SQUARE_FIGSIZE = (6, 6)


def _color_for_index(i: int) -> str:
    return PLOT_COLOR_CYCLE[i % len(PLOT_COLOR_CYCLE)]


def _legend_ap(agg: dict, label: str) -> str:
    ap_m = agg.get("ap_mean", agg.get("ap", 0.0))
    ap_s = agg.get("ap_std", 0.0)
    if agg.get("n", 1) > 1 and ap_s:
        return f"{label}, AP {ap_m:.3f} ± {ap_s:.3f}"
    return f"{label}, AP {ap_m:.3f}"


def _legend_auc(agg: dict, label: str) -> str:
    auc_m = agg.get("auc_mean", agg.get("auc", 0.0))
    auc_s = agg.get("auc_std", 0.0)
    if agg.get("n", 1) > 1 and auc_s:
        return f"{label}, AUC {auc_m:.3f} ± {auc_s:.3f}"
    return f"{label}, AUC {auc_m:.3f}"


def build_aggregate_series(
    curves_by_model: dict[str, dict],
    *,
    reference_id: str | None = None,
    single_ids: list[str] | None = None,
    seeds_label: str | None = None,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Build optional reference + seed mean±SD + pairs mean±SD from DB model IDs."""
    available = list(curves_by_model.keys())
    singles = single_ids or single_models(available)
    if reference_id:
        singles = [m for m in singles if m != reference_id]
    pair_ids = pair_models(available)

    series: dict[str, dict] = {}
    meta: dict[str, dict] = {}
    color_i = 0

    if reference_id and reference_id in curves_by_model:
        ref = curves_by_model[reference_id]
        ref_out = dict(ref)
        ref_out["ap_mean"] = ref["ap"]
        ref_out["auc_mean"] = ref["auc"]
        ref_out["n"] = 1
        series[reference_id] = ref_out
        meta[reference_id] = {
            "display": reference_id,
            "color": _color_for_index(color_i),
            "n": 1,
            "ap_mean": ref["ap"],
            "auc_mean": ref["auc"],
        }
        color_i += 1

    seed_curves = [curves_by_model[m] for m in singles if m in curves_by_model]
    if seed_curves:
        agg = attach_scalar_stats(
            aggregate_curves_threshold_aligned(seed_curves), seed_curves,
        )
        series[SINGLES_MEAN_KEY] = agg
        display = seeds_label or f"seeds mean (n={len(seed_curves)})"
        meta[SINGLES_MEAN_KEY] = {
            "display": display,
            "color": _color_for_index(color_i),
            "n": agg.get("n", len(seed_curves)),
            "ap_mean": agg["ap_mean"],
            "ap_std": agg["ap_std"],
            "auc_mean": agg["auc_mean"],
            "auc_std": agg["auc_std"],
        }
        color_i += 1

    pair_curves = [curves_by_model[m] for m in pair_ids if m in curves_by_model]
    if pair_curves:
        agg = attach_scalar_stats(
            aggregate_curves_threshold_aligned(pair_curves), pair_curves,
        )
        series[PAIRS_MEAN_KEY] = agg
        meta[PAIRS_MEAN_KEY] = {
            "display": f"pairs mean (n={len(pair_curves)})",
            "color": _color_for_index(color_i),
            "n": agg.get("n", len(pair_curves)),
            "ap_mean": agg["ap_mean"],
            "ap_std": agg["ap_std"],
            "auc_mean": agg["auc_mean"],
            "auc_std": agg["auc_std"],
        }

    return series, meta


# Backward-compatible alias
build_paper_series = build_aggregate_series


def _plot_pr_band(ax, agg: dict, color: str, label: str, *, zorder: int = 2) -> None:
    rec, prec = agg["rec"], agg["prec"]
    if rec.size == 0:
        return
    idx = np.argsort(rec)
    rec_s, prec_s = rec[idx], prec[idx]
    ps = agg.get("prec_std")
    if ps is not None and ps.size and agg.get("n", 1) > 1:
        ps_s = ps[idx]
        ax.fill_between(
            rec_s,
            np.clip(prec_s - ps_s, 0, 1),
            np.clip(prec_s + ps_s, 0, 1),
            color=color, alpha=0.2, linewidth=0, zorder=zorder - 1,
        )
    ax.plot(rec_s, prec_s, color=color, label=label, linewidth=2, zorder=zorder)


def _plot_fp_band(ax, agg: dict, color: str, label: str, *, zorder: int = 2) -> None:
    rec, fp_h = agg["rec"], agg["fp_h"]
    if rec.size == 0:
        return
    idx = np.argsort(fp_h)
    rec_s, fp_s = rec[idx], fp_h[idx]
    fs = agg.get("fp_h_std")
    if fs is not None and fs.size and agg.get("n", 1) > 1:
        fs_s = fs[idx]
        ax.fill_between(
            rec_s,
            np.maximum(fp_s - fs_s, 1e-3),
            fp_s + fs_s,
            color=color, alpha=0.2, linewidth=0, zorder=zorder - 1,
        )
    ax.plot(rec_s, fp_s, color=color, label=label, linewidth=2, zorder=zorder)


def _plot_roc_band(ax, agg: dict, color: str, label: str, *, zorder: int = 2) -> None:
    fpr, tpr = agg["fpr"], agg["tpr"]
    if fpr.size == 0:
        return
    idx = np.argsort(fpr)
    fpr_s, tpr_s = fpr[idx], tpr[idx]
    ts = agg.get("tpr_std")
    if ts is not None and ts.size and agg.get("n", 1) > 1:
        ts_s = ts[idx]
        ax.fill_between(
            fpr_s,
            np.clip(tpr_s - ts_s, 0, 1),
            np.clip(tpr_s + ts_s, 0, 1),
            color=color, alpha=0.2, linewidth=0, zorder=zorder - 1,
        )
    ax.plot(fpr_s, tpr_s, color=color, label=label, linewidth=2, zorder=zorder)


def plot_aggregate_figures(
    *,
    paper: dict[str, dict],
    series_meta: dict[str, dict],
    curves_by_model: dict[str, dict],
    figs_dir: Path,
    show_individual: bool = False,
    single_ids: list[str] | None = None,
    dpi: int = 150,
) -> None:
    """Write PR, FP/h, and ROC PNGs for aggregate series (mean and mean±SD)."""
    single_ids = single_ids or single_models(list(curves_by_model.keys()))
    plot_order = list(paper.keys())
    figs_dir.mkdir(parents=True, exist_ok=True)

    def _series_for_pr() -> list[tuple[dict, str, str]]:
        out = []
        for sid in plot_order:
            if sid not in paper:
                continue
            sm = series_meta[sid]
            out.append((paper[sid], sm["color"], _legend_ap(paper[sid], sm["display"])))
        return out

    def _series_for_roc() -> list[tuple[dict, str, str]]:
        out = []
        for sid in plot_order:
            if sid not in paper:
                continue
            sm = series_meta[sid]
            out.append((paper[sid], sm["color"], _legend_auc(paper[sid], sm["display"])))
        return out

    series = _series_for_pr()
    roc_series = _series_for_roc()

    for band_suffix, use_band in [("", False), ("_band", True)]:
        # PR
        fig, ax = plt.subplots(figsize=(6, 6))
        if show_individual and use_band:
            for m in single_ids:
                c = curves_by_model.get(m)
                if c and c["rec"].size:
                    r, p = sort_pr_for_plot(c["rec"], c["prec"])
                    ax.plot(r, p, color="#999999", alpha=0.25, linewidth=0.8)
        for agg, color, lab in series:
            if use_band:
                _plot_pr_band(ax, agg, color, lab)
            else:
                r, p = sort_pr_for_plot(agg["rec"], agg["prec"])
                if r.size:
                    ax.plot(r, p, color=color, label=lab, linewidth=2)
        ax.set_xlabel("Recall (RIWH, DCLDE 2015 overlap)")
        ax.set_ylabel("Precision")
        title = "Precision vs Recall (DCLDE 2015)"
        if use_band:
            title += " — mean ± SD"
        ax.set_title(title)
        ax.set_xlim(0.7, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        out = figs_dir / f"dclde_precision_recall_riwh{band_suffix}.png"
        fig.savefig(out, dpi=dpi)
        plt.close(fig)
        print(f"Saved: {out}")

        # FP/h vs Recall
        fig, ax = plt.subplots(figsize=(6, 6))
        fp_series = [
            (paper[sid], series_meta[sid]["color"], series_meta[sid]["display"])
            for sid in plot_order
            if sid in paper
        ]
        for agg, color, lab in fp_series:
            if use_band:
                _plot_fp_band(ax, agg, color, lab)
            else:
                r, f = sort_fp_for_plot(agg["rec"], agg["fp_h"])
                if r.size:
                    ax.plot(r, f, color=color, label=lab, linewidth=2)
        ax.set_xlabel("Recall (RIWH, DCLDE 2015 overlap)")
        ax.set_ylabel("False positives per hour")
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.1)
        ax.set_xlim(0.7, 1.0)
        ax.set_title("FP/h vs Recall (DCLDE 2015)" + (" — mean ± SD" if use_band else ""))
        ax.legend(fontsize=8)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        fig.tight_layout()
        out = figs_dir / f"dclde_fp_vs_recall_riwh{band_suffix}.png"
        fig.savefig(out, dpi=dpi)
        plt.close(fig)
        print(f"Saved: {out}")

        # ROC
        fig, ax = plt.subplots(figsize=(6, 6))
        for agg, color, lab in roc_series:
            if use_band:
                _plot_roc_band(ax, agg, color, lab)
            else:
                f, t = sort_roc_for_plot(agg["fpr"], agg["tpr"])
                if f.size:
                    ax.plot(f, t, color=color, label=lab, linewidth=2)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="random")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.set_title("Segment-level ROC" + (" — mean ± SD" if use_band else ""))
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        out = figs_dir / f"dclde_roc_riwh{band_suffix}.png"
        fig.savefig(out, dpi=dpi)
        plt.close(fig)
        print(f"Saved: {out}")


plot_paper_figures = plot_aggregate_figures


def plot_eval_figures(
    curves: dict[str, dict],
    out_dir: Path,
    *,
    dpi: int = 150,
) -> None:
    """Plot per-model PR, FP/h, and ROC figures."""
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 6))
    for model, c in curves.items():
        if c["prec"].size == 0:
            continue
        idx = np.argsort(c["rec"])
        plt.plot(c["rec"][idx], c["prec"][idx], label=f"{model} (AP={c['ap']:.3f})")
    plt.xlabel("Recall (RIWH, DCLDE 2015 overlap)")
    plt.ylabel("Precision")
    plt.title("Precision vs Recall (DCLDE 2015)")
    plt.xlim(0.7, 1.0)
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    out_pr = out_dir / "dclde_precision_recall_riwh.png"
    plt.savefig(out_pr, dpi=dpi)
    plt.close()
    print(f"Saved: {out_pr}")

    plt.figure(figsize=(8, 6))
    for model, c in curves.items():
        if c["fp_h"].size == 0:
            continue
        idx = np.argsort(c["fp_h"])
        plt.plot(c["rec"][idx], c["fp_h"][idx], label=model)
    plt.xlabel("Recall (RIWH, DCLDE 2015 overlap)")
    plt.ylabel("False positives per hour")
    plt.yscale("log")
    plt.gca().set_ylim(bottom=0.1)
    plt.gca().set_xlim(0.7, 1.0)
    plt.title("FP/h vs Recall (DCLDE 2015)")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out_fp = out_dir / "dclde_fp_vs_recall_riwh.png"
    plt.savefig(out_fp, dpi=dpi)
    plt.close()
    print(f"Saved: {out_fp}")

    plt.figure(figsize=(6, 6))
    for model, c in curves.items():
        if c["fpr"].size == 0:
            continue
        plt.plot(c["fpr"], c["tpr"], label=f"{model} (AUC={c['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="random")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("Segment-level ROC")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    out_roc = out_dir / "dclde_roc_riwh.png"
    plt.savefig(out_roc, dpi=dpi)
    plt.close()
    print(f"Saved: {out_roc}")


def export_paper_curves(
    paper: dict[str, dict],
    series_meta: dict[str, dict],
    *,
    stem: Path,
    with_nms: bool,
    possibly_policy: str = "default",
) -> tuple[Path, Path]:
    """Export curve bundle for fast replotting."""
    bundle_meta = {
        "description": "Aggregate evaluation curves (reference / singles mean / pairs mean)",
        "with_nms": with_nms,
        "possibly_policy": possibly_policy,
        "include_possibly": possibly_policy == "include",
        "mask_possibly": possibly_policy == "mask",
        "strict_possibly": possibly_policy == "strict",
        "plot_order": list(paper.keys()),
        "series": series_meta,
        "xlim_recall": [0.7, 1.0],
        "ylim_precision": [0.0, 1.0],
        "fp_yscale": "log",
        "fp_ylim": [0.1, None],
        "figsize_pr": [6, 6],
        "figsize_fp": [6, 6],
        "figsize_roc": [6, 6],
        "legend_loc_pr": "lower left",
        "legend_loc_fp": "upper left",
        "legend_loc_roc": "lower right",
    }
    return save_curve_bundle(stem, meta=bundle_meta, series=paper)


def write_summary_log(
    paper: dict[str, dict],
    series_meta: dict[str, dict],
    curves_by_model: dict[str, dict],
    out_path: Path,
    *,
    with_nms: bool,
    possibly_policy: str = "default",
    single_ids: list[str] | None = None,
) -> None:
    """Write numeric summary of aggregate curves."""
    single_ids = single_ids or single_models(list(curves_by_model.keys()))
    lines = [
        "Figure summary (aggregate curves)",
        f"NMS: {with_nms}  possibly_policy: {possibly_policy}",
        "Legend AP/AUC: mean of per-run scalars.",
        "",
    ]
    for sid, sm in series_meta.items():
        if sid not in paper:
            continue
        c = paper[sid]
        if sm.get("n", 1) > 1:
            lines.append(
                f"{sm['display']} (n={sm['n']}): "
                f"AP={sm['ap_mean']:.4f}±{sm['ap_std']:.4f}  "
                f"AUC={sm['auc_mean']:.4f}±{sm['auc_std']:.4f}  "
                f"(mean-curve AP={c['ap']:.4f})"
            )
        else:
            lines.append(
                f"{sm['display']}: AP={sm['ap_mean']:.4f}  AUC={sm['auc_mean']:.4f}"
            )
        for ft, rv in sorted(c.get("recall_at_fp", {}).items()):
            lines.append(f"  Recall @ {ft:.0f} FP/h = {rv:.4f}")
    lines.append("")
    lines.append("Per-model:")
    for m in sorted(curves_by_model):
        c = curves_by_model[m]
        lines.append(f"  {m}: AP={c['ap']:.4f}  AUC={c['auc']:.4f}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Replot from bundle (style-aware)
# ---------------------------------------------------------------------------

def apply_style(style: str) -> None:
    if style == "accessible":
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.titlesize": 14,
            "legend.fontsize": 11,
            "lines.linewidth": 2.6,
            "axes.linewidth": 1.0,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": ":",
            "figure.dpi": 100,
            "savefig.bbox": "tight",
        })
    elif style == "paper":
        plt.rcParams.update({
            "font.family": "serif",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "legend.fontsize": 9,
            "lines.linewidth": 2.2,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": ":",
            "figure.dpi": 100,
            "savefig.bbox": "tight",
        })
    else:
        plt.rcParams.update({
            "lines.linewidth": 2.0,
            "axes.grid": True,
            "grid.alpha": 0.4,
            "grid.linestyle": "--",
            "legend.fontsize": 8,
            "savefig.bbox": "tight",
        })


def strip_parentheses(text: str) -> str:
    out = re.sub(r"\s*\([^)]*\)", "", text)
    return re.sub(r"\s{2,}", " ", out).strip()


def display_name(sid: str, meta_entry: dict, *, style: str) -> str:
    label = meta_entry.get("display", sid)
    if style == "accessible":
        return strip_parentheses(label)
    return label


def _legend_ap_styled(meta_entry: dict, sid: str, *, style: str) -> str:
    ap_m = meta_entry.get("ap_mean", meta_entry.get("ap", 0.0))
    ap_s = meta_entry.get("ap_std", 0.0)
    label = display_name(sid, meta_entry, style=style)
    if style == "accessible":
        if meta_entry.get("n", 1) > 1 and ap_s:
            return f"{label}, AP {ap_m:.3f} ± {ap_s:.3f}"
        return f"{label}, AP {ap_m:.3f}"
    if meta_entry.get("n", 1) > 1 and ap_s:
        return f"{label} (AP={ap_m:.3f}±{ap_s:.3f})"
    return f"{label} (AP={ap_m:.3f})"


def _legend_auc_styled(meta_entry: dict, sid: str, *, style: str) -> str:
    auc_m = meta_entry.get("auc_mean", meta_entry.get("auc", 0.0))
    auc_s = meta_entry.get("auc_std", 0.0)
    label = display_name(sid, meta_entry, style=style)
    if style == "accessible":
        if meta_entry.get("n", 1) > 1 and auc_s:
            return f"{label}, AUC {auc_m:.3f} ± {auc_s:.3f}"
        return f"{label}, AUC {auc_m:.3f}"
    if meta_entry.get("n", 1) > 1 and auc_s:
        return f"{label} (AUC={auc_m:.3f}±{auc_s:.3f})"
    return f"{label} (AUC={auc_m:.3f})"


def _series_color(sid: str, meta_entry: dict, *, style: str) -> str:
    return meta_entry.get("color", _color_for_index(hash(sid) % len(PLOT_COLOR_CYCLE)))


def _series_linestyle(sid: str, *, style: str) -> str:
    if sid == SINGLES_MEAN_KEY:
        return "--"
    if sid == PAIRS_MEAN_KEY:
        return "-."
    return "-"


def prepare_meta(meta: dict, *, style: str) -> dict:
    out = deepcopy(meta)
    if style == "accessible":
        for sid, sm in out.get("series", {}).items():
            sm["display"] = display_name(sid, sm, style=style)
            sm["color"] = _series_color(sid, sm, style=style)
        out["figsize_pr"] = list(SQUARE_FIGSIZE)
        out["figsize_fp"] = list(SQUARE_FIGSIZE)
        out["figsize_roc"] = list(SQUARE_FIGSIZE)
    return out


def _plot_band_styled(
    ax,
    x,
    y,
    y_std,
    color: str,
    linestyle: str,
    *,
    log_y: bool = False,
) -> None:
    lw = plt.rcParams["lines.linewidth"]
    if y_std is not None and y_std.size and np.any(y_std > 0):
        lo = y - y_std
        hi = y + y_std
        if log_y:
            lo = np.maximum(lo, 1e-3)
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0, zorder=1)
    ax.plot(x, y, color=color, linestyle=linestyle, linewidth=lw, zorder=2)


def replot_from_bundle(
    *,
    meta: dict,
    series: dict[str, dict[str, np.ndarray]],
    out_dir: Path,
    dpi: int,
    show_band: bool,
    style: str,
) -> None:
    """Replot figures from an exported curve bundle."""
    plot_order = meta.get("plot_order", list(series.keys()))
    series_meta = meta.get("series", {})
    xlim_pr = meta.get("xlim_recall", [0.7, 1.0])
    fp_yscale = meta.get("fp_yscale", "log")
    fp_ylim = meta.get("fp_ylim", [0.1, None])

    if style == "accessible":
        xlabel_rec = meta.get("xlabel_recall_accessible", "Recall")
        title_pr = "Precision vs recall"
        title_fp = "False positives per hour vs recall"
        title_roc = "Segment-level ROC"
    else:
        xlabel_rec = meta.get("xlabel_recall", "Recall (RIWH, DCLDE 2015 overlap)")
        title_pr = "Precision vs Recall (DCLDE 2015)"
        title_fp = "FP/h vs Recall (DCLDE 2015)"
        title_roc = "Segment-level ROC"

    band_note = " — mean ± SD" if show_band else ""
    if show_band:
        title_pr += band_note
        title_fp += band_note
        title_roc += band_note

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_band" if show_band else ""

    # PR
    fig, ax = plt.subplots(figsize=SQUARE_FIGSIZE)
    for sid in plot_order:
        if sid not in series:
            continue
        c = series[sid]
        sm = series_meta.get(sid, {})
        color = _series_color(sid, sm, style=style)
        ls = _series_linestyle(sid, style=style)
        r, p = sort_pr_for_plot(c["rec"], c["prec"])
        label = _legend_ap_styled(sm, sid, style=style)
        if show_band and "prec_std" in c:
            idx = np.argsort(c["rec"])
            _plot_band_styled(ax, r, p, c["prec_std"][idx], color, ls)
            ax.plot([], [], color=color, linestyle=ls, label=label)
        else:
            ax.plot(r, p, color=color, linestyle=ls, label=label)
    ax.set_xlabel(xlabel_rec)
    ax.set_ylabel("Precision")
    ax.set_title(title_pr)
    ax.set_xlim(*xlim_pr)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc=meta.get("legend_loc_pr", "lower left"), framealpha=0.92)
    fig.tight_layout()
    out_pr = out_dir / f"dclde_precision_recall_riwh{suffix}.png"
    fig.savefig(out_pr, dpi=dpi)
    plt.close(fig)
    print(f"Saved: {out_pr}")

    # FP/h
    fig, ax = plt.subplots(figsize=SQUARE_FIGSIZE)
    for sid in plot_order:
        if sid not in series:
            continue
        c = series[sid]
        sm = series_meta.get(sid, {})
        color = _series_color(sid, sm, style=style)
        ls = _series_linestyle(sid, style=style)
        r, f = sort_fp_for_plot(c["rec"], c["fp_h"])
        label = display_name(sid, sm, style=style)
        if show_band and "fp_h_std" in c:
            idx = np.argsort(c["fp_h"])
            _plot_band_styled(ax, r, f, c["fp_h_std"][idx], color, ls, log_y=(fp_yscale == "log"))
            ax.plot([], [], color=color, linestyle=ls, label=label)
        else:
            ax.plot(r, f, color=color, linestyle=ls, label=label)
    ax.set_xlabel(xlabel_rec)
    ax.set_ylabel("False positives per hour")
    if fp_yscale == "log":
        ax.set_yscale("log")
    if fp_ylim[0] is not None:
        ax.set_ylim(bottom=fp_ylim[0])
    ax.set_xlim(*xlim_pr)
    ax.set_title(title_fp)
    ax.legend(loc=meta.get("legend_loc_fp", "upper left"), framealpha=0.92)
    fig.tight_layout()
    out_fp = out_dir / f"dclde_fp_vs_recall_riwh{suffix}.png"
    fig.savefig(out_fp, dpi=dpi)
    plt.close(fig)
    print(f"Saved: {out_fp}")

    # ROC
    fig, ax = plt.subplots(figsize=SQUARE_FIGSIZE)
    for sid in plot_order:
        if sid not in series:
            continue
        c = series[sid]
        sm = series_meta.get(sid, {})
        color = _series_color(sid, sm, style=style)
        ls = _series_linestyle(sid, style=style)
        f, t = sort_roc_for_plot(c["fpr"], c["tpr"])
        label = _legend_auc_styled(sm, sid, style=style)
        if show_band and "tpr_std" in c:
            idx = np.argsort(c["fpr"])
            _plot_band_styled(ax, f, t, c["tpr_std"][idx], color, ls)
            ax.plot([], [], color=color, linestyle=ls, label=label)
        else:
            ax.plot(f, t, color=color, linestyle=ls, label=label)
    random_ls = ":" if style == "accessible" else "--"
    ax.plot(
        [0, 1], [0, 1], color="#666666", linestyle=random_ls,
        alpha=0.7, linewidth=1.2, label="random", zorder=0,
    )
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title(title_roc)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc=meta.get("legend_loc_roc", "lower right"), framealpha=0.92)
    fig.tight_layout()
    out_roc = out_dir / f"dclde_roc_riwh{suffix}.png"
    fig.savefig(out_roc, dpi=dpi)
    plt.close(fig)
    print(f"Saved: {out_roc}")
