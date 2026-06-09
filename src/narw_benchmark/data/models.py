"""Helpers for model identifiers stored in the inference DB."""

from __future__ import annotations

import argparse
import itertools

import pandas as pd


def list_models(df: pd.DataFrame) -> list[str]:
    """Return sorted unique ``models`` IDs present in an inference DataFrame."""
    if df.empty or "models" not in df.columns:
        return []
    return sorted(df["models"].astype(str).unique())


def single_models(model_ids: list[str]) -> list[str]:
    """Models that are not score-level ensembles (no ``+`` in the ID)."""
    return [m for m in model_ids if "+" not in m]


def pair_models(model_ids: list[str]) -> list[str]:
    """Ensemble models (IDs containing ``+``)."""
    return [m for m in model_ids if "+" in m]


def pair_name(a: str, b: str) -> str:
    return f"{a}+{b}"


def split_pair_name(model_id: str) -> tuple[str, str] | None:
    """Parse ``a+b`` ensemble IDs; returns ``None`` for single models."""
    if "+" not in model_id:
        return None
    parts = model_id.split("+")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    return parts[0], parts[1]


def resolve_evaluation_models(
    db_model_ids: list[str],
    *,
    models: list[str] | None = None,
    seeds: list[str] | None = None,
    seed_prefix: str | None = None,
    with_ensembles: bool = False,
) -> list[str]:
    """
    Model IDs to evaluate.

    Singles come from the DB. Pair ensembles ``a+b`` are included when
    *with_ensembles* is set (composed on-the-fly) or when listed explicitly in
    *models* and both constituents exist in the DB.
    """
    db_set = set(db_model_ids)
    if models:
        out: list[str] = []
        for m in models:
            if m in db_set:
                out.append(m)
                continue
            pair = split_pair_name(m)
            if pair and pair[0] in db_set and pair[1] in db_set:
                out.append(m)
        return out

    out = list(db_model_ids)
    if with_ensembles:
        seed_ids = resolve_seeds(db_model_ids, seeds=seeds, seed_prefix=seed_prefix)
        for pair in pairs_among_singles(seed_ids):
            if pair not in out:
                out.append(pair)
    return out


def pairs_among_singles(
    singles: list[str],
    available: list[str] | set[str] | None = None,
) -> list[str]:
    """Pairwise ensemble names ``a+b`` present in *available* (or all combinations)."""
    avail = set(available) if available is not None else None
    out: list[str] = []
    for a, b in itertools.combinations(singles, 2):
        name = pair_name(a, b)
        if avail is None or name in avail:
            out.append(name)
    return out


def seeds_by_prefix(model_ids: list[str], prefix: str) -> list[str]:
    """Single models whose ID starts with *prefix* (e.g. ``RN50-S-`` → seeds 1…5)."""
    return [m for m in single_models(model_ids) if m.startswith(prefix)]


def resolve_seeds(
    model_ids: list[str],
    *,
    seeds: list[str] | None = None,
    seed_prefix: str | None = None,
    reference_id: str | None = None,
) -> list[str]:
    """
    Select single-model runs for seed mean±SD aggregation.

    Priority: explicit *seeds* list, else *seed_prefix*, else all singles in *model_ids*.
    *reference_id* is excluded when it appears in the seed group.
    """
    if seeds:
        out = [m for m in seeds if m in model_ids]
    elif seed_prefix:
        out = seeds_by_prefix(model_ids, seed_prefix)
    else:
        out = single_models(model_ids)
    if reference_id:
        out = [m for m in out if m != reference_id]
    return out


def seed_group_label(
    seed_ids: list[str],
    *,
    seed_prefix: str | None = None,
) -> str:
    """Human-readable label for an aggregate seed series."""
    n = len(seed_ids)
    if seed_prefix:
        return f"{seed_prefix}* seeds mean (n={n})"
    if n == 1:
        return f"{seed_ids[0]} (n=1)"
    return f"seeds mean (n={n})"


def add_seed_group_args(
    parser: argparse.ArgumentParser,
    *,
    include_aggregate: bool = False,
) -> None:
    """Register CLI flags for multi-seed mean±SD aggregation."""
    if include_aggregate:
        parser.add_argument(
            "--aggregate",
            action="store_true",
            help=(
                "Aggregate curves: optional reference model + seed mean±SD "
                "(requires ≥2 seeds for SD bands) + optional pairs mean±SD."
            ),
        )
        parser.add_argument(
            "--reference-model",
            default=None,
            help="Baseline model ID for --aggregate (e.g. a classical detector).",
        )
    parser.add_argument(
        "--seeds",
        nargs="*",
        default=None,
        metavar="ID",
        help=(
            "Seed runs for mean±SD (single models only, no '+' in ID). "
            "Example: --seeds RN50-S-1 RN50-S-2. Default with --aggregate: all singles."
        ),
    )
    parser.add_argument(
        "--seed-prefix",
        default=None,
        metavar="PREFIX",
        help=(
            "Auto-select seeds whose ID starts with PREFIX "
            "(e.g. --seed-prefix RN50-S- picks RN50-S-1, RN50-S-2, …)."
        ),
    )
    parser.add_argument(
        "--with-ensembles",
        action="store_true",
        help=(
            "Also evaluate score-level pairs (a+b) composed on-the-fly from the "
            "seed group (--seeds / --seed-prefix)."
        ),
    )
    parser.add_argument(
        "--single-models",
        nargs="*",
        default=None,
        help=argparse.SUPPRESS,
    )


def seeds_from_args(
    args: argparse.Namespace,
    model_ids: list[str],
) -> list[str]:
    """Resolve seed group from parsed CLI arguments."""
    explicit = args.seeds if args.seeds else args.single_models
    reference = getattr(args, "reference_model", None)
    return resolve_seeds(
        model_ids,
        seeds=explicit,
        seed_prefix=args.seed_prefix,
        reference_id=reference,
    )
