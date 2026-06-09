# Demo data bundle

This directory ships a git-friendly data bundle so you can run the evaluation
pipeline out of the box.

## Contents

| Path | Description |
|------|-------------|
| `results_demo.db.gz` | SQLite inference DB (gzip ~54 MB → PAMGuard + RN50-S-1 + RN50-S-2) |
| `annotations/dclde_2013_…_allbaleen_detection_log_updated-2025-07-02.csv` | NEFSC/DCLDE annotation release (~10 MB); filter to `Species == "RIWH"` at load time |

Model identifiers live in the `models` column of `inference_results`. The demo DB
contains whatever IDs were inserted at build time (see `narw_benchmark.data.db`).

## Provenance

### Annotations

Public DCLDE 2013 NEFSC release:

```
dclde_2013_nefsc_sbnms_200903_nopp6_ch10_detections_NEFSC_SBNMS_200903_NOPP6_CH10_allbaleen_detection_log_updated-2025-07-02.csv
```

The evaluation pipeline filters to `Species == "RIWH"` via
`load_ground_truth_from_csv`.

### Inference results (`results_demo.db.gz`)

The first CLI run decompresses `results_demo.db.gz` → `data/results_demo.db`
(ignored by git). Rebuild from CSVs with `python scripts/build_demo_db.py`.

Bundled models:

| ID | Source folder (under evaluation `input/`) |
|----|------------------------------------------|
| `PAMGuard` | `pamguard/threedays/` |
| `RN50-S-1` | `ResNet50_CE_1/three_days/` |
| `RN50-S-2` | `ResNet50_CE_2/three_days/` |

Pair ensembles (`RN50-S-1+RN50-S-2`) are **not** stored; use `--with-ensembles`
at evaluation time. Rebuild singles from local CSVs:

```bash
python scripts/build_demo_db.py
python scripts/build_demo_db.py --input-root /path/to/evaluation/input
```

Populate other DBs via the Python API:

```python
from pathlib import Path
import pandas as pd
from narw_benchmark.data.db import create_inference_db, insert_inference_rows

conn = create_inference_db("output/my_benchmark.db")
insert_inference_rows(conn, pd.DataFrame({
    "date": ["2009-04-01 00:00:00"],
    "noise": [0.2],
    "call": [0.8],
    "models": ["my_detector"],
}))
conn.commit()
conn.close()
```

## Running evaluation

```bash
# Per-model curves (3 models in DB)
narw-eval --with-nms --mask-possibly

# + on-the-fly ensemble RN50-S-1+RN50-S-2 (still no mean±SD bands)
narw-eval --with-nms --mask-possibly --with-ensembles --seed-prefix RN50-S-

# + mean±SD over seeds + PAMGuard baseline (paper-style figures)
narw-eval --with-nms --mask-possibly \
  --with-ensembles --seed-prefix RN50-S- \
  --aggregate --reference-model PAMGuard
```

See [Seeds, ensembles, and mean ± SD](../README.md#seeds-ensembles-and-mean--sd)
in the main README for flag details and outputs.
