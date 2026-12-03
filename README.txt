# Team 13 — Lightweight SAM Quantization Study

**BITS F459 Computer Vision, Term II (2026–27)**

Research question: *How Does Post-Training INT8 Quantization Change Mask Quality of Lightweight SAMs, and Does the Loss Depend on Prompt Type and Object Size?*

This repository contains the canonical per-instance evaluation outputs, the scripts/notebooks supplied for analysis, data provenance notes, and a reproducible aggregation command for the paper's main results table.

## Repository contents

- `reproducibility/raw_results/` — eight canonical per-instance CSV files used for the paper's primary comparisons, plus model-size CSVs.
- `reproducibility/aggregate_results.py` — recomputes grouped mIoU, sample count, and standard deviation from those CSVs.
- `reproducibility/eval_subset_50_image_ids.json` — the common 50-image evaluation ID list recovered from the canonical runs.
- `reproducibility/*Evaluation*.ipynb` — model evaluation notebooks supplied with the project.
- `reproducibility/harness.py` — evaluation helper code.
- `reproducibility/DATA_PROVENANCE.md` — run-selection and data limitations.
- `results/` — destination for regenerated summary tables.

## Requirements

- Python 3.10 or newer
- pip
- pandas (installed from `requirements.txt`)
- For rerunning model inference rather than aggregating saved outputs: the relevant model implementations, ONNX Runtime/PyTorch dependencies, and COCO 2017 validation data as described below. Exact environment versions may differ across the original notebook runtime; the saved CSV aggregation does not require model weights or GPU access.

## Installation

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
python -m venv .venv
```

Activate the environment:

**Linux/macOS**
```bash
source .venv/bin/activate
```

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Data source and preparation

The experiments use the COCO 2017 validation split. Obtain the images and annotations from the official COCO dataset website:

- https://cocodataset.org/#download

The saved per-instance CSVs in `reproducibility/raw_results/` are the canonical inputs for reproducing the paper's reported aggregate table. The 50 evaluated image IDs are listed in `reproducibility/eval_subset_50_image_ids.json`.

**Data provenance limitation:** the supplied experiment archive did not include the original planned 1,000-image sampling manifest. The paper reports a 50-image pilot. The exact common 50-image ID set is preserved, but the original selection procedure cannot be independently reconstructed from the files provided. See `reproducibility/DATA_PROVENANCE.md`.

## Exact command to reproduce the main results table

From the repository root, run:

```bash
python reproducibility/aggregate_results.py
```

The command reads the eight canonical CSVs and writes:

```text
results/main_results_recomputed.csv
```

To choose explicit paths:

```bash
python reproducibility/aggregate_results.py --results-dir reproducibility/raw_results --output results/main_results_recomputed.csv
```

The output reports model, precision, prompt type, object-size bin, mean IoU in percent, number of prompt-level records, and standard deviation in percentage points.

## What was evaluated

- Models: MobileSAM, EfficientSAM-Ti, EdgeSAM
- Precision configurations: FP32, FP16, and dynamic INT8 where successfully evaluated
- Prompts: ground-truth bounding box and centre point
- Object-size bins: COCO small, medium, and large
- Metric: mean intersection over union (mIoU)
- Evaluation subset: 50 COCO validation images

The corrected EdgeSAM outputs are used. Earlier EdgeSAM CSVs that predate corrected mask post-processing are excluded.

## Important limitations — do not overclaim

- This is a **50-image pilot**, not the 1,000-image evaluation planned in the initial proposal.
- Static INT8 quantization was not completed.
- CPU latency was not measured; model file size must not be interpreted as a speedup.
- EdgeSAM FP16 conversion did not pass ONNX Runtime validation and is not reported as a completed evaluation.
- No training or fine-tuning was performed.
- The aggregation command reproduces the main summary table from the preserved canonical CSVs. It does **not** rerun the full model inference pipeline from raw COCO images.
- The original sampling manifest and complete pinned environment for all original inference runs were not present in the supplied archive.

## Citation and academic use

This repository accompanies the Team 13 BITS F459 Computer Vision Term II mini-project report. Please cite the report if reusing the results. Do not treat the pilot results as a full-scale benchmark.
