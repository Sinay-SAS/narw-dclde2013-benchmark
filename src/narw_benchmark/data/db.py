"""
SQLite inference-results database helpers.

Provides a generic schema and insertion utilities for storing model inference
outputs (timestamp, noise score, call score, model name) in a lightweight
SQLite database.  Experiment-specific CSV parsing (Pamguard column names,
ResNet filename conventions, …) should live in the calling script — this
module only handles the DB side.

Schema
------
Table **inference_results**:

====== ==== =========================================
Column Type Description
====== ==== =========================================
date   TEXT Timestamp (ISO-8601 recommended)
noise  REAL Probability of background / noise class
call   REAL Probability of call / target class
models TEXT Model identifier string
====== ==== =========================================

An index on ``date`` is created automatically.
"""

from __future__ import annotations

import gzip
import shutil
import sqlite3
from pathlib import Path

import pandas as pd


def ensure_db_file(db_path: Path) -> Path:
    """Decompress ``*.db.gz`` beside *db_path* when the SQLite file is missing."""
    db_path = Path(db_path)
    if db_path.is_file():
        return db_path
    gz_path = Path(f"{db_path}.gz")
    if not gz_path.is_file():
        return db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(gz_path, "rb") as src, open(db_path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return db_path


def create_inference_db(db_path: str | Path) -> sqlite3.Connection:
    """Create (or recreate) the ``inference_results`` table.

    If the table already exists it is **dropped** and recreated from scratch.

    Parameters
    ----------
    db_path : str or Path
        Path to the SQLite file (created if it does not exist).

    Returns
    -------
    sqlite3.Connection
        Open connection to the database — caller is responsible for closing it.
    """
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        DROP TABLE IF EXISTS inference_results;
        CREATE TABLE inference_results (
            date   TEXT NOT NULL,
            noise  REAL NOT NULL,
            call   REAL NOT NULL,
            models TEXT NOT NULL
        );
        CREATE INDEX idx_inference_date ON inference_results(date);
    """)
    return conn


def insert_inference_rows(
    conn: sqlite3.Connection,
    df: pd.DataFrame,
) -> int:
    """Insert rows into ``inference_results``.

    Parameters
    ----------
    conn : sqlite3.Connection
        Connection returned by :func:`create_inference_db` (or any connection
        whose database contains the expected table).
    df : DataFrame
        Must contain columns ``date``, ``noise``, ``call``, ``models``.

    Returns
    -------
    int
        Number of rows inserted.
    """
    required = {"date", "noise", "call", "models"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in DataFrame: {missing}")
    n = len(df)
    if n == 0:
        return 0
    df[list(required)].to_sql(
        "inference_results", conn, if_exists="append", index=False,
    )
    return n
