"""Paths, benchmark constants, and plotting defaults."""

from __future__ import annotations

from pathlib import Path

# Repository root (narw-dclde2013-benchmark/)
REPO_ROOT = Path(__file__).resolve().parents[2]

# Packaged demo data
DEFAULT_DEMO_DB = REPO_ROOT / "data" / "results_demo.db"
DEFAULT_GT_CSV = REPO_ROOT / "data" / "annotations" / (
    "dclde_2013_nefsc_sbnms_200903_nopp6_ch10_detections_NEFSC_SBNMS_200903_NOPP6_CH10"
    "_allbaleen_detection_log_updated-2025-07-02.csv"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "output"

# Okabe–Ito color cycle for multi-model plots
PLOT_COLOR_CYCLE = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#D55E00",
    "#000000",
)

# DCLDE 2013 test days (scoring verification)
TEST_DAYS = ("2009-04-01", "2009-04-02", "2009-04-03")
APPENDIX_DETECTED = {"2009-04-01": 711, "2009-04-02": 353, "2009-04-03": 349}

# Standard FP/h operating points
FP_TARGETS = (5.0, 20.0, 80.0)
