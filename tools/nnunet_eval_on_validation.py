import sys
import os
# Get the path to the parent directory of 'test', which is 'project'
project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_dir)

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    import nibabel as nib
except Exception:
    nib = None

from lib.core.metric import (
    compute_per_class_metrics,
    merge_metric_lists,
    summarize_seg_metrics,
)


def require_nibabel():
    if nib is None:
        raise RuntimeError(
            "nibabel is required. Install with: pip install nibabel"
        )


def load_label(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".tif", ".tiff"}:
        from tifffile import imread

        arr = imread(str(path))
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D label, got {arr.shape} for {path}")
        return arr.astype(np.int64, copy=False)
    else:
        require_nibabel()
        img = nib.load(str(path))
        data = np.asanyarray(img.dataobj)
        if data.ndim == 3:
            if data.shape[0] == 1:
                data = data[0]
        if data.ndim != 2:
            raise ValueError(f"Expected 2D label (or 1xHxW), got {data.shape} for {path}")
        return data.astype(np.int64, copy=False)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate nnUNet predictions on validation labels with custom metrics"
    )
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory of predicted NIfTI masks (.nii.gz)")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory of ground-truth masks (.nii.gz preferred; TIFF supported)")
    parser.add_argument("--num_classes", type=int, default=9, help="Number of classes including background (0..C-1). Use 9 for 8 classes + background. Note: Class 0 (background) is excluded from metrics.")
    parser.add_argument("--per_image_out", type=str, default="", help="Optional CSV to dump per-image metrics (class-wise)")
    parser.add_argument("--summary_out", type=str, default="", help="Optional CSV to dump summary mean/std metrics")
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)
    pred_paths = sorted([p for p in pred_dir.iterdir() if p.suffixes[-2:] == [".nii", ".gz"]])
    if len(pred_paths) == 0:
        raise FileNotFoundError(f"No predictions found in {pred_dir}")

    all_metrics = {
        "precision": [[] for _ in range(args.num_classes)],
        "recall": [[] for _ in range(args.num_classes)],
        "f1": [[] for _ in range(args.num_classes)],
        "iou": [[] for _ in range(args.num_classes)],
        "dsc": [[] for _ in range(args.num_classes)],
        "hd95": [[] for _ in range(args.num_classes)],
        "avg_hd": [[] for _ in range(args.num_classes)],
        "assd": [[] for _ in range(args.num_classes)],
    }

    per_image_rows: List[Dict[str, object]] = []

    for pred_p in pred_paths:
        case_stem = pred_p.name.replace(".nii.gz", "")
        gt_p = gt_dir / f"{case_stem}.nii.gz"
        if not gt_p.exists():
            # fallback: tiff by matching stem
            tif = gt_dir / f"{case_stem}.tif"
            tiff = gt_dir / f"{case_stem}.tiff"
            if tif.exists():
                gt_p = tif
            elif tiff.exists():
                gt_p = tiff
            else:
                raise FileNotFoundError(f"GT not found for {pred_p.name} in {gt_dir}")

        pred = load_label(pred_p)
        gt = load_label(gt_p)
        if pred.shape != gt.shape:
            raise ValueError(f"Shape mismatch for {case_stem}: pred {pred.shape} vs gt {gt.shape}")

        # Exclude unlabeled regions (gt==0) from metric computations
        valid_mask = gt >= 0

        metrics = compute_per_class_metrics(pred, gt, args.num_classes, valid_mask)
        merge_metric_lists(all_metrics, metrics)

        # Per-image summary: compute simple means (ignoring NaNs) per class
        # Exclude class 0 (background) from evaluation
        for c in range(1, args.num_classes):  # Start from class 1, skip background
            for k in metrics.keys():
                vals = np.asarray(metrics[k][c], dtype=float)
                vals = vals[~np.isnan(vals)]
                if vals.size == 0:
                    val = float("nan")
                else:
                    val = float(np.mean(vals))
                per_image_rows.append({
                    "case": case_stem,
                    "class": c,
                    "metric": k,
                    "value": val,
                })

    # Write per-image CSV
    if args.per_image_out:
        out_p = Path(args.per_image_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["case", "class", "metric", "value"])
            writer.writeheader()
            writer.writerows(per_image_rows)

    # Summary across all images
    # Exclude class 0 (background) from summary statistics
    per_class_stats, _ = summarize_seg_metrics(all_metrics, args.num_classes)
    
    # Compute overall stats excluding class 0
    overall_stats = {}
    metric_names = list(all_metrics.keys())
    for m in metric_names:
        all_vals = []
        for c in range(1, args.num_classes):  # Skip class 0
            all_vals.extend(all_metrics[m][c])
        arr = np.asarray(all_vals, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            mean_v, std_v = 0.0, 0.0
        else:
            mean_v = float(np.mean(arr))
            std_v = float(np.std(arr))
        overall_stats[m] = {
            'mean': mean_v,
            'std': std_v,
            'text': f"{mean_v:.3f} ± {std_v:.3f}"
        }

    # Write summary CSV excluding class 0
    if args.summary_out:
        out_s = Path(args.summary_out)
        out_s.parent.mkdir(parents=True, exist_ok=True)
        with open(out_s, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "class", "mean", "std", "text"]) 
            for m in metric_names:
                # Only write classes 1 to num_classes-1 (exclude background)
                for c in range(1, args.num_classes):
                    s = per_class_stats[c][m]
                    writer.writerow([m, c, s["mean"], s["std"], s["text"]])
                o = overall_stats[m]
                writer.writerow([m, "overall", o["mean"], o["std"], o["text"]])

    # Console printout
    print("\n" + "="*60)
    print("EVALUATION RESULTS (Classes 1-8, excluding background)")
    print("="*60)
    
    # Print per-class and overall metrics
    from lib.core.metric import format_metric_stats
    metric_names = list(overall_stats.keys())
    
    # Print summary table
    print(f"\n{'Metric':<12} {'Overall':<20}", end="")
    for c in range(1, args.num_classes):
        print(f" {'Class '+str(c):<20}", end="")
    print()
    print("-" * (12 + 20 * (args.num_classes)))
    
    for m in metric_names:
        print(f"{m.upper():<12} {overall_stats[m]['text']:<20}", end="")
        for c in range(1, args.num_classes):
            print(f" {per_class_stats[c][m]['text']:<20}", end="")
        print()
    
    print("\n" + "="*60)
    print("Evaluation complete.")
    if args.summary_out:
        print(f"Summary saved to: {args.summary_out}")
    if args.per_image_out:
        print(f"Per-image metrics saved to: {args.per_image_out}")


if __name__ == "__main__":
    main()



