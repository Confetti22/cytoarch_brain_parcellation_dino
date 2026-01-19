"""
Create a custom train/validation split file for nnUNet (no cross-validation).

This script creates a splits_final.json file that defines a single fold with your
custom train/validation split, bypassing nnUNet's default 5-fold cross-validation.

Usage:
    # Option 1: From directories (automatically detects case names)
    python tools/nnunet_create_custom_split.py \
        --dataset_id 501 \
        --train_dir $nnUNet_raw/Dataset501_MyDataset/imagesTr \
        --val_dir $nnUNet_raw/Dataset501_MyDataset/imagesTs

    # Option 2: From explicit case name lists
    python tools/nnunet_create_custom_split.py \
        --dataset_id 501 \
        --train_cases case_0000 case_0001 case_0002 \
        --val_cases case_0003 case_0004 case_0005

    # Option 3: From file lists
    python tools/nnunet_create_custom_split.py \
        --dataset_id 501 \
        --train_list train_cases.txt \
        --val_list val_cases.txt

The splits_final.json file will be created in:
    $nnUNet_raw/DatasetXXX_MyDataset/splits_final.json
    (and copied to preprocessed folder during preprocessing)
"""
import argparse
import json
import os
from pathlib import Path
from typing import List


def extract_case_name_from_path(path: Path) -> str:
    """
    Extract case name from nnUNet file path.
    
    Examples:
        case_0000_0000.nii.gz -> case_0000
        case_0001.nii.gz -> case_0001
        val_0000_0000.nii.gz -> val_0000
    """
    name = path.stem
    # Remove channel suffix (_0000) if present
    if name.endswith("_0000"):
        name = name[:-5]
    return name


def get_cases_from_directory(directory: Path) -> List[str]:
    """Extract case names from a directory of nnUNet files."""
    cases = set()
    for file_path in directory.iterdir():
        if file_path.suffix == ".gz" and file_path.name.endswith(".nii.gz"):
            case_name = extract_case_name_from_path(file_path)
            cases.add(case_name)
    return sorted(list(cases))


def read_case_list(file_path: Path) -> List[str]:
    """Read case names from a text file (one per line)."""
    cases = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                cases.append(line)
    return cases


def main():
    parser = argparse.ArgumentParser(
        description="Create custom train/validation split file for nnUNet (no cross-validation)"
    )
    parser.add_argument(
        "--dataset_id",
        type=int,
        required=True,
        help="Dataset ID (e.g., 501)",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="Dataset name (optional, will auto-detect from raw folder if not provided)",
    )

    # Option 1: Specify directories
    parser.add_argument(
        "--train_dir",
        type=str,
        default=None,
        help="Directory containing training images (e.g., imagesTr). Case names will be auto-detected.",
    )
    parser.add_argument(
        "--val_dir",
        type=str,
        default=None,
        help="Directory containing validation images (e.g., imagesTs or imagesVal). Case names will be auto-detected.",
    )

    # Option 2: Specify case names explicitly
    parser.add_argument(
        "--train_cases",
        type=str,
        nargs="+",
        default=None,
        help="List of training case names (e.g., case_0000 case_0001)",
    )
    parser.add_argument(
        "--val_cases",
        type=str,
        nargs="+",
        default=None,
        help="List of validation case names (e.g., case_0002 case_0003)",
    )

    # Option 3: Read from files
    parser.add_argument(
        "--train_list",
        type=str,
        default=None,
        help="Text file with training case names (one per line)",
    )
    parser.add_argument(
        "--val_list",
        type=str,
        default=None,
        help="Text file with validation case names (one per line)",
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory (default: $nnUNet_raw/DatasetXXX_MyDataset/)",
    )

    args = parser.parse_args()

    # Determine output directory
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        raw_root = Path(os.environ.get("nnUNet_raw", "/home/confetti/e5_workspace/nnUNet/nnUNet_raw"))
        
        # Try to find dataset directory
        if args.dataset_name:
            ds_dir = raw_root / f"Dataset{args.dataset_id:03d}_{args.dataset_name}"
        else:
            # Auto-detect from existing directories
            pattern = f"Dataset{args.dataset_id:03d}_*"
            matches = list(raw_root.glob(pattern))
            if len(matches) == 0:
                raise FileNotFoundError(
                    f"Could not find dataset directory. "
                    f"Please specify --dataset_name or ensure Dataset{args.dataset_id:03d}_* exists in {raw_root}"
                )
            elif len(matches) > 1:
                raise ValueError(
                    f"Multiple dataset directories found: {matches}. Please specify --dataset_name"
                )
            ds_dir = matches[0]
        
        out_dir = ds_dir

    # Get train cases
    if args.train_cases:
        train_cases = sorted(args.train_cases)
    elif args.train_list:
        train_cases = read_case_list(Path(args.train_list))
    elif args.train_dir:
        train_cases = get_cases_from_directory(Path(args.train_dir))
    else:
        raise ValueError("Must specify --train_dir, --train_cases, or --train_list")

    # Get val cases
    if args.val_cases:
        val_cases = sorted(args.val_cases)
    elif args.val_list:
        val_cases = read_case_list(Path(args.val_list))
    elif args.val_dir:
        val_cases = get_cases_from_directory(Path(args.val_dir))
    else:
        raise ValueError("Must specify --val_dir, --val_cases, or --val_list")

    # Check for overlap
    train_set = set(train_cases)
    val_set = set(val_cases)
    overlap = train_set & val_set
    if overlap:
        raise ValueError(f"Found overlapping cases between train and val: {overlap}")

    # Create splits_final.json
    split = {
        "train": train_cases,
        "val": val_cases,
    }

    splits_file = out_dir / "splits_final.json"
    with open(splits_file, "w") as f:
        json.dump([split], f, indent=2)

    print(f"✓ Created splits file: {splits_file}")
    print(f"  Training cases: {len(train_cases)}")
    print(f"  Validation cases: {len(val_cases)}")
    print(f"\n  First 5 train cases: {train_cases[:5]}")
    print(f"  First 5 val cases: {val_cases[:5]}")
    print(f"\n  To use this split, train with:")
    print(f"    nnUNetv2_train {args.dataset_id} <config> 0")
    print(f"  (fold 0 will use your custom train/val split)")


if __name__ == "__main__":
    main()

