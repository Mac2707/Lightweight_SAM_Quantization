# Data provenance and run selection

The supplied archive contains the per-instance CSVs used for the primary reported results. The canonical files are listed in `raw_results/`. The older EdgeSAM files (`test_edgesam_fp32.csv` and `test_edgesam_dynamic_int8.csv`) are intentionally excluded because they predate the corrected mask postprocessing. The mixed EfficientSAM-Ti FP16 run is also excluded because it contains only 46 images / 640 prompt records and is not the complete FP16 configuration.

All eight canonical primary runs contain 758 rows, 50 unique image IDs, and 379 unique annotation IDs. Each run has 89 large, 128 medium, and 162 small annotations, with one box and one point record per annotation. All eight runs contain the same image-ID set. The exact evaluated IDs are recorded in `eval_subset_50_image_ids.json`. The archive does not contain the full planned 1,000-image list or a preserved sampling manifest; therefore the original selection mechanism cannot be independently reconstructed from the supplied files.

The primary EdgeSAM files are `test_edgesam_fp32_corrected.csv` and `test_edgesam_dynamic_int8_corrected.csv`.
