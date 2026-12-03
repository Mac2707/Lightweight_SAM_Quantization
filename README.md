# Reproducibility package

## Canonical experiment outputs
`raw_results/` contains the eight primary per-instance CSVs used in the paper and the three model-size component files. Every primary CSV has 758 prompt-level rows, 50 common image IDs, and 379 non-crowd annotation IDs. Each annotation contributes one box and one point prompt. Group counts are 89 large, 128 medium, and 162 small instances for each prompt type.

Use `eval_subset_50_image_ids.json` for the exact common image-ID set recovered from the CSVs. The original 1,000-image list / sampling manifest was not included in the supplied archive, so the selection process cannot be fully reconstructed. See `DATA_PROVENANCE.md`.

## Canonical files
- MobileSAM: `test_mobilesam_fp32.csv`, `test_mobilesam_fp16.csv`, `test_mobilesam_dynamic_int8.csv`
- EfficientSAM-Ti: `test_efficientsam_ti_fp32.csv`, `test_efficientsam_ti_fp16.csv`, `test_efficientsam_ti_dynamic_int8.csv`
- EdgeSAM corrected: `test_edgesam_fp32_corrected.csv`, `test_edgesam_dynamic_int8_corrected.csv`

Older uncorrected EdgeSAM files and the incomplete mixed-precision EfficientSAM-Ti run are excluded from the main analysis. The original results ZIP is also retained in the outer package for audit trail.

## Recompute aggregates
Run `python aggregate_results.py raw_results` from this directory if using the included script; output columns are grouped by model, prompt, and size. The CSVs retain per-instance IoU values.

## Important limits
The study is a 50-image pilot, not the proposed 1,000-image evaluation. Static INT8 and CPU latency were not completed. EdgeSAM FP16 did not pass ONNX Runtime validation. Do not infer speedups from file size. No confidence intervals or significance tests are reported.
