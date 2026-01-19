"""
python /home/confetti/e5_workspace/hive1/tools/nnunet_convert_tiff2nnunetv2.py \
  --train_images /home/confetti/data/rm009/boundary_seg/new_boundary_seg_data/1zmlp_rois \
  --train_labels  /home/confetti/data/rm009/boundary_seg/new_boundary_seg_data/masks \
  --val_images /home/confetti/data/rm009/boundary_seg/new_boundary_seg_data/1zmlp_rois_valid \
  --val_labels /home/confetti/data/rm009/boundary_seg/new_boundary_seg_data/masks_valid \
  --dataset_id 501 \
  --dataset_name rm009_v1_slices\
  --out_root ${nnUNet_raw:-/home/confetti/e5_workspace/nnUNet/nnUNet_raw} \
  --spacing_um 4 4 \
  --z_spacing_um 1000 \
  --label_classes 8


export nnUNet_raw="/home/confetti/data/nnunet_raw"
export nnUNet_preprocessed="/home/confetti/data/nnunet_preprocessed"
export nnUNet_results="/home/confetti/data/nnunet_results"


"""
import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from tifffile import imread
from tqdm import tqdm

try:
    import nibabel as nib
except Exception as e:
    nib = None


def require_nibabel():
    if nib is None:
        raise RuntimeError(
            "nibabel is required. Install with: pip install nibabel"
        )


def find_pairs(images_dir: Path, labels_dir: Path | None) -> List[Tuple[Path, Path | None]]:
    exts = {".tif", ".tiff", ".TIF", ".TIFF"}
    image_files = sorted([p for p in images_dir.iterdir() if p.suffix in exts])
    pairs: List[Tuple[Path, Path | None]] = []
    for img in image_files:
        lbl = None
        if labels_dir is not None:
            cand = labels_dir / img.name
            if not cand.exists():
                # try stem match with any supported extension
                matches = list(labels_dir.glob(img.stem + ".tif")) + list(labels_dir.glob(img.stem + ".tiff"))
                lbl = matches[0] if len(matches) > 0 else None
            else:
                lbl = cand
            if lbl is None:
                raise FileNotFoundError(f"Label not found for image: {img}")
        pairs.append((img, lbl))
    return pairs


def make_affine(spacing_mm: Tuple[float, float, float]) -> np.ndarray:
    sx, sy, sz = spacing_mm[1], spacing_mm[0], spacing_mm[2]
    # Note: we place spacing on the diagonal; orientation left as identity
    aff = np.eye(4, dtype=float)
    aff[0, 0] = sx
    aff[1, 1] = sy
    aff[2, 2] = sz
    return aff


def save_nii_from_2d(array2d: np.ndarray, out_path: Path, spacing_mm: Tuple[float, float, float], dtype: np.dtype):
    require_nibabel()
    # Expand to (Z, Y, X) with Z=1 for 2D
    vol = np.expand_dims(array2d.astype(dtype, copy=False), axis=0)
    affine = make_affine(spacing_mm)
    img = nib.Nifti1Image(vol, affine)
    hdr = img.header
    # Set pixdim consistently (1-based: pixdim[1:4] -> x,y,z)
    hdr["pixdim"][1:4] = [spacing_mm[1], spacing_mm[0], spacing_mm[2]]
    nib.save(img, str(out_path))


def build_dataset_json(
    out_dir: Path,
    dataset_id: int,
    dataset_name: str,
    num_training: int,
    num_test: int,
    num_label_classes: int,
    file_ending: str = ".nii.gz",
):
    # nnUNet v2 expects a mapping of class names -> label integers, with a 'background': 0 entry
    labels = {"background": 0}
    for c in range(1, num_label_classes + 1):
        labels[f"class{c}"] = c

    ds = {
        "name": dataset_name,
        "description": f"Auto-generated from TIFF; {num_label_classes} classes (1..{num_label_classes}), 0=unlabeled treated as background",
        "reference": "",
        "licence": "",
        "release": "1.0",
        "tensorImageSize": "2D",
        # Required by nnUNet v2
        "channel_names": {"0": "Grayscale"},
        # modality is not used by nnUNet v2 but kept for completeness
        "modality": {"0": "Grayscale"},
        "labels": labels,
        "numTraining": num_training,
        "numTest": num_test,
        "file_ending": file_ending,
    }
    with open(out_dir / "dataset.json", "w") as f:
        json.dump(ds, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Convert 2D single-channel uint16 TIFF dataset to nnUNet v2 format (NIfTI + dataset.json)"
    )
    parser.add_argument("--train_images", type=str, required=True, help="Directory with training TIFF images")
    parser.add_argument("--train_labels", type=str, required=True, help="Directory with training label TIFFs (same names)")
    parser.add_argument("--val_images", type=str, required=False, default=None, help="Directory with validation TIFF images")
    parser.add_argument("--val_labels", type=str, required=False, default=None, help="Directory with validation label TIFFs (same names)")
    parser.add_argument("--dataset_id", type=int, required=True, help="Numeric dataset id for nnUNet (e.g., 501)")
    parser.add_argument("--dataset_name", type=str, required=True, help="Dataset name suffix (e.g., BrainSlices)")
    parser.add_argument("--out_root", type=str, default="", help="Root for nnUNet_raw (defaults to $nnUNet_raw or /home/confetti/e5_workspace/nnUNet/nnUNet_raw)")
    parser.add_argument("--spacing_um", type=float, nargs=2, default=[4.0, 4.0], help="Pixel spacing in micrometers (y x), default 4 4")
    parser.add_argument("--z_spacing_um", type=float, default=1000.0, help="Virtual z spacing (um) for 2D slices; default 1000")
    parser.add_argument("--label_classes", type=int, default=8, help="Number of labeled classes (1..N). 0 is unlabeled")

    args = parser.parse_args()

    raw_root = (
        Path(args.out_root)
        if args.out_root
        else Path(os.environ.get("nnUNet_raw", "/home/confetti/e5_workspace/nnUNet/nnUNet_raw"))
    )
    raw_root.mkdir(parents=True, exist_ok=True)

    ds_dir = raw_root / f"Dataset{args.dataset_id:03d}_{args.dataset_name}"
    imagesTr = ds_dir / "imagesTr"
    labelsTr = ds_dir / "labelsTr"
    imagesTs = ds_dir / "imagesTs"
    labelsTs = ds_dir / "labelsTs"
    for d in [imagesTr, labelsTr, imagesTs, labelsTs]:
        d.mkdir(parents=True, exist_ok=True)

    spacing_mm = (args.spacing_um[0] / 1000.0, args.spacing_um[1] / 1000.0, args.z_spacing_um / 1000.0)

    train_pairs = find_pairs(Path(args.train_images), Path(args.train_labels))
    val_pairs: List[Tuple[Path, Path | None]] = []
    if args.val_images is not None and args.val_labels is not None:
        val_pairs = find_pairs(Path(args.val_images), Path(args.val_labels))

    # Write training set
    for idx, (img_p, lbl_p) in enumerate(tqdm(train_pairs, desc="Converting train", unit="img")):
        case_id = f"case_{idx:04d}"
        img_out = imagesTr / f"{case_id}_0000.nii.gz"
        lbl_out = labelsTr / f"{case_id}.nii.gz"

        img = imread(str(img_p))
        if img.ndim != 2:
            raise ValueError(f"Expected 2D image, got shape {img.shape} for {img_p}")
        save_nii_from_2d(img, img_out, spacing_mm, np.uint16)

        lbl = imread(str(lbl_p))
        lbl = np.squeeze(lbl)
        if lbl.ndim != 2:
            raise ValueError(f"Expected 2D label, got shape {lbl.shape} for {lbl_p}")
        # Ensure integer label map (0=unlabeled, 1..N classes)
        save_nii_from_2d(lbl, lbl_out, spacing_mm, np.uint16)

    # Write validation set as test split for evaluation convenience
    for idx, (img_p, lbl_p) in enumerate(tqdm(val_pairs, desc="Converting val", unit="img")):
        case_id = f"val_{idx:04d}"
        img_out = imagesTs / f"{case_id}_0000.nii.gz"
        lbl_out = labelsTs / f"{case_id}.nii.gz"

        img = imread(str(img_p))
        if img.ndim != 2:
            raise ValueError(f"Expected 2D image, got shape {img.shape} for {img_p}")
        save_nii_from_2d(img, img_out, spacing_mm, np.uint16)

        if lbl_p is not None:
            lbl = imread(str(lbl_p))
            lbl = np.squeeze(lbl)
            if lbl.ndim != 2:
                raise ValueError(f"Expected 2D label, got shape {lbl.shape} for {lbl_p}")
            save_nii_from_2d(lbl, lbl_out, spacing_mm, np.uint16)

    build_dataset_json(
        ds_dir,
        args.dataset_id,
        args.dataset_name,
        num_training=len(train_pairs),
        num_test=len(val_pairs),
        num_label_classes=args.label_classes,
        file_ending=".nii.gz",
    )

    print(f"Done. Wrote dataset to: {ds_dir}")


if __name__ == "__main__":
    main()



