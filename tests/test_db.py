"""Tests for SQLite inference DB helpers."""

import gzip
from pathlib import Path

import pandas as pd
import pytest

from narw_benchmark.data.db import (
    create_inference_db,
    ensure_db_file,
    insert_inference_rows,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "date": ["2009-04-01 00:00:00", "2009-04-01 00:00:02"],
        "noise": [0.9, 0.8],
        "call": [0.1, 0.2],
        "models": ["model_a", "model_a"],
    })


def test_create_and_insert(tmp_path: Path, sample_df: pd.DataFrame):
    db_path = tmp_path / "test.db"
    conn = create_inference_db(db_path)
    n = insert_inference_rows(conn, sample_df)
    assert n == 2
    conn.commit()
    total = conn.execute("SELECT COUNT(*) FROM inference_results").fetchone()[0]
    assert total == 2
    conn.close()


def test_insert_missing_columns_raises(tmp_path: Path):
    conn = create_inference_db(tmp_path / "test.db")
    df = pd.DataFrame({"date": ["2009-04-01"], "call": [0.5]})
    with pytest.raises(ValueError, match="Missing columns"):
        insert_inference_rows(conn, df)
    conn.close()


def test_ensure_db_file_decompresses_gzip(tmp_path: Path, sample_df: pd.DataFrame):
    db_path = tmp_path / "demo.db"
    conn = create_inference_db(db_path)
    insert_inference_rows(conn, sample_df)
    conn.commit()
    conn.close()

    raw = db_path.read_bytes()
    gz_path = Path(f"{db_path}.gz")
    with gzip.open(gz_path, "wb") as f:
        f.write(raw)
    db_path.unlink()

    out = ensure_db_file(db_path)
    assert out == db_path
    assert db_path.is_file()
    assert db_path.read_bytes() == raw
