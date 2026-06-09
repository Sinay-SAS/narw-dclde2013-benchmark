#!/usr/bin/env python3
"""
Rebuild ``data/results_demo.db`` from Pamguard / ResNet inference CSVs.

Stores **single models only** (PAMGuard + RN50-S seeds). Pair ensembles are
composed on-the-fly at evaluation time (``--with-ensembles``).

Default input root (gitignored sibling project):

    ../code_for_experimentation/soundbay/soundbay/evaluation/input

Usage::

    python scripts/build_demo_db.py
    python scripts/build_demo_db.py --input-root /path/to/evaluation/input
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from narw_benchmark.data.db import (  # noqa: E402
    create_inference_db,
    insert_inference_rows,
)

_DEFAULT_INPUT = (
    _REPO_ROOT.parent
    / "code_for_experimentation"
    / "soundbay"
    / "soundbay"
    / "evaluation"
    / "input"
)
_DEFAULT_DB = _REPO_ROOT / "data" / "results_demo.db"

DEMO_SEEDS = (
    ("RN50-S-1", "ResNet50_CE_1"),
    ("RN50-S-2", "ResNet50_CE_2"),
)


def _detect_sep(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline()
    return ";" if ";" in first and first.count(";") >= 2 else ","


def load_pamguard_threedays(csv_dir: Path, *, model_name: str = "PAMGuard") -> pd.DataFrame:
    csv_files = sorted(csv_dir.glob("batch_*_from_db_unique.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No Pamguard CSVs in {csv_dir}")

    frames: list[pd.DataFrame] = []
    for f in csv_files:
        df = pd.read_csv(f, sep=_detect_sep(f))
        df["UTC"] = pd.to_datetime(df["UTC"])
        frames.append(pd.DataFrame({
            "date": df["UTC"].dt.strftime("%Y-%m-%d %H:%M:%S.%f")
                    .str.rstrip("0").str.rstrip("."),
            "noise": df["probability_class_0"].astype(float),
            "call": df["probability_class_1"].astype(float),
            "models": model_name,
        }))
    return pd.concat(frames, ignore_index=True)


def _resnet_filename_to_date(filename: str) -> str | None:
    name = Path(filename).name
    m_base = re.search(r"EST_(\d{8})_(\d{6})", name)
    if not m_base:
        return None
    ymd, hms = m_base.group(1), m_base.group(2)
    try:
        base = datetime(
            int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8]),
            int(hms[:2]), int(hms[2:4]), int(hms[4:6]),
        )
    except ValueError:
        return None
    m_off = re.search(r"__(\d+)_(\d+)s__", name)
    if not m_off:
        return None
    offset_sec = int(m_off.group(1)) + int(m_off.group(2)) / 10.0
    dt = base + timedelta(seconds=offset_sec)
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f").rstrip("0").rstrip(".")


def load_resnet_threedays(resnet_dir: Path, *, model_name: str) -> pd.DataFrame:
    def _batch_num(p: Path) -> int:
        m = re.search(r"inference_batch_(\d+)", p.name)
        return int(m.group(1)) if m else 0

    csv_files = sorted(resnet_dir.glob("inference_batch_*.csv"), key=_batch_num)
    if not csv_files:
        raise FileNotFoundError(f"No inference_batch_*.csv in {resnet_dir}")

    frames: list[pd.DataFrame] = []
    for f in csv_files:
        df = pd.read_csv(f)
        if not {"filename", "Noise", "Call"}.issubset(df.columns):
            continue
        dates = df["filename"].apply(_resnet_filename_to_date)
        valid = dates.notna()
        frames.append(pd.DataFrame({
            "date": dates[valid].values,
            "noise": df.loc[valid, "Noise"].astype(float).values,
            "call": df.loc[valid, "Call"].astype(float).values,
            "models": model_name,
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description="Rebuild the bundled demo inference DB.")
    ap.add_argument("--input-root", type=Path, default=_DEFAULT_INPUT)
    ap.add_argument("--db", type=Path, default=_DEFAULT_DB)
    ap.add_argument(
        "--pamguard-dir", type=Path, default=None,
        help="Pamguard CSV dir (default: <input-root>/pamguard/threedays).",
    )
    args = ap.parse_args()

    pam_dir = args.pamguard_dir or (args.input_root / "pamguard" / "threedays")
    args.db.parent.mkdir(parents=True, exist_ok=True)

    conn = create_inference_db(args.db)

    print(f"PAMGuard ({pam_dir}):")
    df_pam = load_pamguard_threedays(pam_dir)
    n_pam = insert_inference_rows(conn, df_pam)
    print(f"  -> {n_pam} rows")

    for model_id, folder in DEMO_SEEDS:
        resnet_dir = args.input_root / folder / "three_days"
        print(f"\n{model_id} ({resnet_dir}):")
        df = load_resnet_threedays(resnet_dir, model_name=model_id)
        n = insert_inference_rows(conn, df)
        print(f"  -> {n} rows")

    conn.commit()
    rows = conn.execute(
        "SELECT models, COUNT(*) FROM inference_results GROUP BY models ORDER BY models"
    ).fetchall()
    conn.close()

    print(f"\nDB written: {args.db}")
    for model, count in rows:
        print(f"  {model}: {count}")


if __name__ == "__main__":
    main()
