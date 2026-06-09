"""On-the-fly score-level ensemble composition."""

from __future__ import annotations

import pandas as pd
import pytest

from narw_benchmark.data.models import resolve_evaluation_models, split_pair_name
from narw_benchmark.pipeline import compose_ensemble_df, get_model_df


def test_split_pair_name():
    assert split_pair_name("RN50-S-1+RN50-S-2") == ("RN50-S-1", "RN50-S-2")
    assert split_pair_name("RN50-S-1") is None


def test_compose_ensemble_mean():
    df = pd.DataFrame({
        "date": ["2009-04-01 00:00:00", "2009-04-01 00:00:00"],
        "date_dt": pd.to_datetime(["2009-04-01 00:00:00", "2009-04-01 00:00:00"]),
        "call": [0.2, 0.8],
        "models": ["a", "b"],
    })
    composed = compose_ensemble_df(df, "a", "b", "a+b")
    assert len(composed) == 1
    assert composed["call"].iloc[0] == pytest.approx(0.5)


def test_get_model_df_composes_pairs_even_if_stored_name_collides():
    """Pair IDs are always composed on-the-fly, never read from the DB."""
    df = pd.DataFrame({
        "date": ["2009-04-01 00:00:00", "2009-04-01 00:00:00", "2009-04-01 00:00:00"],
        "date_dt": pd.to_datetime(["2009-04-01 00:00:00"] * 3),
        "call": [0.2, 0.8, 0.9],
        "models": ["a", "b", "a+b"],
    })
    got = get_model_df(df, "a+b")
    assert len(got) == 1
    assert got["call"].iloc[0] == pytest.approx(0.5)


def test_resolve_evaluation_models_with_ensembles():
    db = ["PAMGuard", "RN50-S-1", "RN50-S-2"]
    out = resolve_evaluation_models(
        db, with_ensembles=True, seed_prefix="RN50-S-",
    )
    assert "RN50-S-1+RN50-S-2" in out
    assert "PAMGuard+RN50-S-1" not in out
    assert len([m for m in out if "+" not in m]) == 3
