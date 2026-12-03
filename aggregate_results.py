#!/usr/bin/env python3
"""Aggregate per-instance IoU CSVs for the Team 13 lightweight-SAM pilot."""
import argparse
from pathlib import Path
import pandas as pd

FILES = {
    ("MobileSAM", "FP32"): "test_mobilesam_fp32.csv",
    ("MobileSAM", "FP16"): "test_mobilesam_fp16.csv",
    ("MobileSAM", "Dynamic INT8"): "test_mobilesam_dynamic_int8.csv",
    ("EfficientSAM-Ti", "FP32"): "test_efficientsam_ti_fp32.csv",
    ("EfficientSAM-Ti", "FP16"): "test_efficientsam_ti_fp16.csv",
    ("EfficientSAM-Ti", "Dynamic INT8"): "test_efficientsam_ti_dynamic_int8.csv",
    ("EdgeSAM", "FP32 corrected"): "test_edgesam_fp32_corrected.csv",
    ("EdgeSAM", "Dynamic INT8 corrected"): "test_edgesam_dynamic_int8_corrected.csv",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="reproducibility/raw_results")
    ap.add_argument("--output", default="results/main_results_recomputed.csv")
    args = ap.parse_args()
    root = Path(args.results_dir)
    rows = []
    for (model, precision), filename in FILES.items():
        path = root / filename
        if not path.exists():
            print(f"SKIP missing: {path}")
            continue
        df = pd.read_csv(path)
        required = {"prompt", "size_bin", "iou_gt"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        if df.empty:
            raise ValueError(f"{path} is empty")
        if not df["iou_gt"].between(0, 1).all():
            raise ValueError(f"{path}: iou_gt must be in [0,1]")
        grouped = df.groupby(["prompt", "size_bin"])["iou_gt"].agg(["mean", "count", "std"]).reset_index()
        for _, r in grouped.iterrows():
            rows.append({
                "model": model,
                "precision": precision,
                "prompt": r["prompt"],
                "size_bin": r["size_bin"],
                "mIoU_percent": 100 * r["mean"],
                "n_instances": int(r["count"]),
                "std_percent_points": None if pd.isna(r["std"]) else 100 * r["std"],
            })
        print(f"{model} / {precision}: {len(df)} prompt records")
    if not rows:
        raise SystemExit("No result CSVs found.")
    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(f"Wrote {args.output}")

if __name__ == "__main__":
    main()
