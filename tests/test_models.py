"""Tests for model ID helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from narw_benchmark.data.models import (
    list_models,
    pair_models,
    pair_name,
    pairs_among_singles,
    resolve_seeds,
    seed_group_label,
    seeds_by_prefix,
    single_models,
)


def test_list_models_sorted_unique():
    df = pd.DataFrame({
        "models": ["b", "a", "b", "c"],
        "call": [0.1, 0.2, 0.3, 0.4],
    })
    assert list_models(df) == ["a", "b", "c"]


def test_list_models_empty():
    assert list_models(pd.DataFrame()) == []
    assert list_models(pd.DataFrame({"x": [1]})) == []


def test_single_and_pair_models():
    ids = ["m1", "m2", "m1+m2", "m3"]
    assert single_models(ids) == ["m1", "m2", "m3"]
    assert pair_models(ids) == ["m1+m2"]


def test_pairs_among_singles_filters_available():
    singles = ["a", "b", "c"]
    available = ["a+b", "b+c"]
    assert pairs_among_singles(singles, available=available) == ["a+b", "b+c"]


def test_pair_name():
    assert pair_name("x", "y") == "x+y"


def test_seeds_by_prefix():
    ids = ["PAMGuard", "RN50-S-1", "RN50-S-2", "RN50-S-1+RN50-S-2"]
    assert seeds_by_prefix(ids, "RN50-S-") == ["RN50-S-1", "RN50-S-2"]


def test_resolve_seeds_explicit():
    ids = ["PAMGuard", "RN50-S-1", "RN50-S-2", "RN50-S-3"]
    assert resolve_seeds(ids, seeds=["RN50-S-1", "RN50-S-2"]) == ["RN50-S-1", "RN50-S-2"]
    assert resolve_seeds(
        ids, seeds=["RN50-S-1", "RN50-S-2"], reference_id="RN50-S-1",
    ) == ["RN50-S-2"]


def test_resolve_seeds_prefix():
    ids = ["PAMGuard", "RN50-S-1", "RN50-S-2"]
    assert resolve_seeds(ids, seed_prefix="RN50-S-") == ["RN50-S-1", "RN50-S-2"]


def test_seed_group_label():
    assert "n=2" in seed_group_label(["a", "b"])
    assert seed_group_label(["RN50-S-1"], seed_prefix="RN50-S-") == "RN50-S-* seeds mean (n=1)"
