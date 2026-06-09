# NARW DCLDE 2013 Benchmark Evaluation Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reproducible evaluation toolkit for **North Atlantic right whale (NARW) upcall
detection** on the shared [DCLDE 2013](https://www.cetus.ucsd.edu/dclde/) 72-hour
benchmark. Implements overlap-based scoring (DCLDE 2015), fixed-window and
variable-length precision–recall curves, recall@FP/h, segment-level ROC,
temporal NMS, and uncertain-label policies.

Companion code for:

> *North Atlantic Right Whale upcall detection in passive acoustic monitoring:
> reproducible benchmark scoring and evaluation-protocol effects*

Repository: <https://github.com/Sinay-SAS/narw-dclde2013-benchmark>

---

## Features

| Capability | Module / CLI |
|------------|--------------|
| DCLDE 2015 overlap scoring (Python port of official Matlab tools) | `narw_benchmark.scoring.dclde2015` |
| Fixed-window curves (2 s windows + optional NMS) | `narw_benchmark.scoring.curves` |
| Variable-length curves (moving average + grouped detections) | `narw_benchmark.scoring.curves` |
| Model evaluation (curves, figures, tables) | `narw-eval` |
| Figures from DB or saved curve bundles | `narw-plot` |
| Statistical tests (Wilcoxon signed-rank) | `narw-wilcoxon` |
| Scoring-unit verification | `narw-verify-units` |

---

## Installation

```bash
git clone https://github.com/Sinay-SAS/narw-dclde2013-benchmark.git
cd narw-dclde2013-benchmark
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

**Requirements:** Python ≥ 3.10, numpy, pandas, matplotlib, scipy.

---

## Quickstart (demo data included)

The repository ships a demo bundle (`data/results_demo.db.gz`, ~54 MB compressed,
plus the NEFSC annotation CSV). On first use, CLIs decompress to
`data/results_demo.db` automatically. Model IDs are read from the `models`
column in the DB — no hardcoded model lists in the code.

### 1. Evaluate models

```bash
narw-eval --with-nms --mask-possibly
```

Produces in `output/<timestamp>/`:

- `dclde_precision_recall_riwh.png`
- `dclde_fp_vs_recall_riwh.png`
- `dclde_roc_riwh.png`
- `results_eval.txt` and `results_eval.tex`

### 2. Verify scoring units

```bash
narw-verify-units --with-nms --mask-possibly
```

Checks that N_gt = 1413 Detected intervals on the three test days and that
recall@FP/h interpolation is consistent.

### 3. Python API

```python
from pathlib import Path
import numpy as np
from narw_benchmark import dclde2015_score, compute_fixed_window_curves
from narw_benchmark.data.annotations import load_ground_truth_from_csv
from narw_benchmark.data.models import list_models
from narw_benchmark.pipeline import load_inference_df, compute_curves_for_model

gt_s, gt_e = load_ground_truth_from_csv(
    Path("data/annotations/dclde_2013_nefsc_sbnms_200903_nopp6_ch10_detections_"
         "NEFSC_SBNMS_200903_NOPP6_CH10_allbaleen_detection_log_updated-2025-07-02.csv"),
    species="RIWH", confidences=("Detected",),
)
df = load_inference_df(Path("data/results_demo.db"))
model_id = list_models(df)[0]
total_hours = (df["date_dt"].max() - df["date_dt"].min()).total_seconds() / 3600

curves = compute_curves_for_model(
    model_id, df, gt_s, gt_e, total_hours, with_nms=True,
)
print(f"{model_id}: AP = {curves['ap']:.4f}  AUC = {curves['auc']:.4f}")
```

---

## Evaluation protocols

The paper quantifies how **protocol choices** affect headline metrics more than
narrow CNN comparisons. Three layers matter:

### Ground-truth policy (`Possibly_Detected`)

Three policies from the paper (mutually exclusive flags):

| Policy | Flag | Effect |
|--------|------|--------|
| **Default** | *(none)* | GT = `Detected` only; ambiguous regions scored normally |
| **Mask** (headline) | `--mask-possibly` | GT = `Detected`; inference windows overlapping `Possibly_Detected` are excluded (neither TP nor FP) |
| **Include** | `--include-possibly` | GT = `Detected` + `Possibly_Detected` (higher \(N_\mathrm{gt}\)) |
| **Strict** | `--strict-possibly` | GT = `Detected`; detections overlapping `Possibly_Detected` are forced false positives |

```bash
narw-eval --with-nms --mask-possibly      # headline tables
narw-eval --with-nms --include-possibly # possibly_ablation
narw-eval --with-nms --strict-possibly  # strict negative zones
```

### Post-processing

| Mode | Flags | Description |
|------|-------|-------------|
| **Fixed-window (default)** | `--with-nms` | Fixed 2 s windows; optional 1-D temporal NMS |
| **Variable-length** | `--variable-length` | Moving average + grouped detections |

The fixed-window and variable-length protocols follow prior NARW benchmark work
(see References).

```bash
# Fixed-window + NMS + mask (recommended for paper tables)
narw-eval --with-nms --mask-possibly

# Variable-length (defaults: moving_avg=2, min_frames=2, max_frames=50)
narw-eval --variable-length --mask-possibly

# Evaluate a subset of models
narw-eval --with-nms --mask-possibly --models model_a model_b
```

### Metrics

- **Precision / Recall / AP** — DCLDE 2015 overlap: a detection window is a TP
  if it overlaps any GT interval (inclusive boundaries).
- **Recall @ FP/h** — linear interpolation on the (FP/h, recall) curve at
  operating points 5, 20, 80 FP/h.
- **Segment-level ROC AUC** — balanced positive/negative 2 s segments.

### Seeds, ensembles, and mean ± SD

The demo DB holds **three singles**: `PAMGuard`, `RN50-S-1`, `RN50-S-2`.
Two optional flags extend evaluation — they are **independent**:

| Flag | What it does | Output |
|------|----------------|--------|
| *(none)* | One curve per model in the DB | Per-model PNGs + `results_eval.txt` |
| `--with-ensembles` | Also evaluate `a+b` pairs composed **on-the-fly** (mean of `call` scores at each timestamp) | Extra row/curve for `RN50-S-1+RN50-S-2` |
| `--aggregate` | **Mean ± SD** curves over the seed group (+ optional reference baseline) | Aggregate PNGs + `results_aggregate.txt` |

Use **`--seed-prefix RN50-S-`** so pairs and aggregates are built from the
ResNet seeds only (not `PAMGuard+RN50-S-1`, etc.). SD bands need **≥2 seeds**.

**Recommended commands (demo DB):**

```bash
# 1) Per-model table + figures (3 curves)
narw-eval --with-nms --mask-possibly

# 2) Per-model + on-the-fly ensemble curve (4 curves, no mean±SD)
narw-eval --with-nms --mask-possibly --with-ensembles --seed-prefix RN50-S-

# 3) Full paper-style: per-model + ensemble + mean±SD bands (+ PAMGuard baseline)
narw-eval --with-nms --mask-possibly \
  --with-ensembles --seed-prefix RN50-S- \
  --aggregate --reference-model PAMGuard
```

With `--aggregate`, `narw-eval` writes `results_aggregate.txt` (AP/AUC mean±SD)
and aggregate figures (reference + `RN50-S-* seeds mean (n=2)` with SD bands).
Per-model `results_eval.txt` / `.tex` are always written.

Other flags:

| Flag | Role |
|------|------|
| `--seeds ID …` | Explicit seed list (overrides `--seed-prefix`) |
| `--seed-prefix PREFIX` | Auto-select singles whose ID starts with `PREFIX` |
| `--reference-model ID` | Baseline curve in `--aggregate` plots (e.g. `PAMGuard`) |
| `--show-individual` | Overlay each seed on aggregate figures (`narw-plot` only) |

```bash
# Replot aggregate figures only
narw-plot --with-nms --mask-possibly --aggregate \
  --with-ensembles --seed-prefix RN50-S- \
  --reference-model PAMGuard --show-individual

# Wilcoxon: on-the-fly pairs among the seed group
narw-wilcoxon --with-nms --mask-possibly --seed-prefix RN50-S- \
  --reference-model PAMGuard
```

**Ensembles are always on-the-fly:** `pipeline.compose_ensemble_df` / `get_model_df`
average constituent `call` scores at matching timestamps. The DB holds **single
models only**; pair IDs like `RN50-S-1+RN50-S-2` are virtual and evaluated via
`--with-ensembles`.

Curves are aligned on a shared threshold grid for aggregation; AP/AUC in legends
are mean ± SD of per-seed scalars (`viz/aggregate.py`).

Python API:

```python
from narw_benchmark.data.models import resolve_seeds, seed_group_label
from narw_benchmark.viz.aggregate import aggregate_curves_threshold_aligned
from narw_benchmark.viz.plots import build_aggregate_series

available = list(curves_by_model.keys())
seed_ids = resolve_seeds(available, seed_prefix="RN50-S-")
agg, meta = build_aggregate_series(
    curves_by_model,
    reference_id="PAMGuard",
    single_ids=seed_ids,
    seeds_label=seed_group_label(seed_ids, seed_prefix="RN50-S-"),
)
```

---

## Inference database

### Schema

All evaluation CLIs read model scores from a single SQLite file. The only
required table is `inference_results`:

| Column | Type | Description |
|--------|------|-------------|
| `date` | TEXT | Segment start time, ISO-8601 (e.g. `2009-04-01 00:00:00`) |
| `noise` | REAL | Background / noise class probability |
| `call` | REAL | Target (upcall) class probability — used for thresholding |
| `models` | TEXT | Single-model identifier (pair IDs `a+b` are composed at eval time, not stored) |

An index on `date` is created automatically. Rows from different models may
share the same timestamps; the `models` column distinguishes them.

**Bundled demo DB** — ready to use, no build step.

**Insert your own scores** via the Python API:

```python
from narw_benchmark.data.db import create_inference_db, insert_inference_rows
import pandas as pd

conn = create_inference_db("output/my_model.db")
insert_inference_rows(conn, pd.DataFrame({
    "date": ["2009-04-01 00:00:00", "2009-04-01 00:00:02"],
    "noise": [0.9, 0.8],
    "call": [0.1, 0.7],
    "models": ["my_detector", "my_detector"],
}))
conn.commit()
conn.close()
```

Pairwise score-level ensembles are **not** stored in the DB. Use
`--with-ensembles` (or `--models model_a+model_b`) at evaluation time; see
[Seeds, ensembles, and mean ± SD](#seeds-ensembles-and-mean--sd).

### Evaluate and plot

```bash
narw-eval --with-nms --mask-possibly
narw-plot --with-nms --mask-possibly --db path/to/my_benchmark.db
narw-plot --aggregate --reference-model baseline --with-nms --mask-possibly
narw-plot --from-bundle output/figs/curve_data/curves --style paper --dpi 300
narw-wilcoxon --reference-model baseline --with-nms --mask-possibly
```

---

## CLI reference

| Command | Description |
|---------|-------------|
| `narw-eval` | Evaluate models: curves, figures, per-model and aggregated tables |
| `narw-plot` | Figures from DB (per-model or `--aggregate`), or replot from bundle |
| `narw-wilcoxon` | One-sided Wilcoxon signed-rank tests |
| `narw-verify-units` | Verify N_gt counts and recall@FP/h units |

`narw-eval` options worth noting:

| Option | Description |
|--------|-------------|
| `--no-figures` | Text output only (faster) |
| `--models ID …` | Evaluate a subset of model IDs (default: all in the DB) |

Seed / ensemble flags (`--with-ensembles`, `--aggregate`, `--seeds`,
`--seed-prefix`, `--reference-model`) are shared by `narw-eval`, `narw-plot`, and
`narw-wilcoxon` — see [Seeds, ensembles, and mean ± SD](#seeds-ensembles-and-mean--sd).

Common options (most commands):

| Option | Default | Description |
|--------|---------|-------------|
| `--db` | `data/results_demo.db` | SQLite inference DB |
| `--gt-csv` | `data/annotations/dclde_2013_…_allbaleen_detection_log_updated-2025-07-02.csv` | NEFSC/DCLDE annotation CSV |
| `--with-nms` | off | Apply temporal 1-D NMS |
| `--mask-possibly` | off | Mask policy (exclude ambiguous windows from scoring) |
| `--include-possibly` | off | Include policy (`Possibly_Detected` in GT) |
| `--strict-possibly` | off | Strict policy (ambiguous zones penalize overlapping detections) |
| `--out-dir` | `output/` | Output directory |

---

## Package structure

```
src/narw_benchmark/
├── scoring/
│   ├── dclde2015.py      # Overlap-based scoring (DCLDE 2015)
│   └── curves.py         # Fixed-window / variable-length curves, NMS, segment ROC
├── data/
│   ├── db.py             # SQLite helpers
│   ├── models.py         # list_models, singles/pairs from DB IDs
│   └── annotations.py    # GT loading from NEFSC CSV
├── viz/
│   ├── aggregate.py      # Curve averaging (mean ± SD)
│   ├── io.py             # .npz + _meta.json bundle I/O
│   └── plots.py          # Figure generation and replot
├── pipeline.py           # Shared orchestration
├── config.py             # Paths, test-day constants, plot colors
└── cli/                  # eval, plot, wilcoxon, verify_units
```

---

## Extending the pipeline

### Add a new model

Insert rows into the inference DB with your chosen `models` ID via
`insert_inference_rows`. The evaluation CLIs discover models automatically.

### Add a new metric

1. Add a pure function in `scoring/` or `viz/aggregate.py`.
2. Call it from `pipeline.compute_curves_for_model` or a new CLI.
3. Export via `viz/io.save_curve_bundle` if you want replot support.

### Custom curve bundle for replotting

```python
from pathlib import Path
from narw_benchmark.viz.io import save_curve_bundle

save_curve_bundle(
    Path("output/figs/curve_data/my_run"),
    meta={"plot_order": ["model_a"], "series": {"model_a": {"display": "My Model"}}},
    series={"model_a": {"prec": prec, "rec": rec, "fp_h": fp_h, "fpr": fpr, "tpr": tpr}},
)
```

Then: `narw-plot --from-bundle output/figs/curve_data/my_run`

---

## Data

| Path | Description |
|------|-------------|
| `data/results_demo.db.gz` | Demo inference DB, gzip (~54 MB; decompresses to ~177 MB) |
| `data/annotations/dclde_2013_…_allbaleen_detection_log_updated-2025-07-02.csv` | NEFSC/DCLDE annotation release (~10 MB) |
| `input/` | *(gitignored)* Optional local files when building your own DB |
| `output/` | *(gitignored)* Generated figures, logs, curve bundles |

See [data/README.md](data/README.md) for provenance details.

For the inference DB schema and how to populate it, see
[Inference database](#inference-database).

---

## Testing

```bash
pip install -e ".[dev]"
pytest
```

---

## Citation

If you use this software, please cite the accompanying paper and this repository:

```bibtex
@software{narw_dclde2013_benchmark,
  title  = {NARW DCLDE 2013 benchmark evaluation pipeline},
  author = {Anonymous},
  year   = {2026},
  url    = {https://github.com/Sinay-SAS/narw-dclde2013-benchmark}
}
```

---

## References

- DCLDE 2015 Scoring Tools — <https://www.cetus.ucsd.edu/dclde/>
- Shiu et al. (2020) — dense-window evaluation protocol
- Hyer et al. (2022) — moving-average post-processing
- DCLDE 2013 dataset — <https://www.cetus.ucsd.edu/dclde/>

---

## License

MIT — see [LICENSE](LICENSE).
