#!/bin/bash
# Script to generate predictions using trained nnUNet model

# Set your environment variables
export nnUNet_raw="/path/to/nnUNet_raw"
export nnUNet_preprocessed="/path/to/nnUNet_preprocessed"
export nnUNet_results="/path/to/nnUNet_results"

# Configuration
DATASET_ID=501
CONFIG="2d"
FOLD=0
PLANS="nnUNetPlans.fixed2d"  # Optional: if not specified, nnUNet will auto-detect

# Input: validation/test images directory
INPUT_IMAGES="$nnUNet_raw/Dataset${DATASET_ID}_*/imagesTs"

# Output: where to save predictions
OUTPUT_DIR="./predictions/dataset${DATASET_ID}_fold${FOLD}"

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "Generating predictions..."
echo "  Dataset ID: $DATASET_ID"
echo "  Config: $CONFIG"
echo "  Fold: $FOLD"
echo "  Input: $INPUT_IMAGES"
echo "  Output: $OUTPUT_DIR"
echo ""

# Run prediction
nnUNetv2_predict \
    -d $DATASET_ID \
    -c $CONFIG \
    -f $FOLD \
    -i "$INPUT_IMAGES" \
    -o "$OUTPUT_DIR"

# Check if successful
if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Predictions generated successfully!"
    echo "  Output directory: $OUTPUT_DIR"
    echo ""
    echo "To evaluate these predictions, run:"
    echo "  python tools/nnunet_eval_on_validation.py \\"
    echo "      --pred_dir $OUTPUT_DIR \\"
    echo "      --gt_dir <path/to/validation/labels> \\"
    echo "      --num_classes 9 \\"
    echo "      --summary_out results.csv"
else
    echo ""
    echo "✗ Prediction failed!"
    exit 1
fi

