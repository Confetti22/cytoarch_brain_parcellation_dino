# 1. Set environment variables
export nnUNet_raw="/home/confetti/data/nnunet_raw"
export nnUNet_preprocessed="/home/confetti/data/nnunet_preprocessed"
export nnUNet_results="/home/confetti/data/nnunet_results"

# 2. Convert your data  #done!
python tools/nnunet_convert_tiff2nnunetv2.py \
    --train_images  /home/confetti/data/nnunet_raw/Dataset501_rm009_v1_slices/imagesTr \
    --train_labels /home/confetti/data/nnunet_raw/Dataset501_rm009_v1_slices/labelsTr \
    --val_images /home/confetti/data/nnunet_raw/Dataset501_rm009_v1_slices/imagesTs \
    --val_labels /home/confetti/data/nnunet_raw/Dataset501_rm009_v1_slices/labelsTs \
    --dataset_id 501 \
    --dataset_name MyDataset \
    --label_classes 8

# 3. Create custom split file #done!
python tools/nnunet_create_custom_split.py \
    --dataset_id 501 \
    --train_dir $nnUNet_raw/Dataset501_rm009_v1_slices/imagesTr \
    --val_dir $nnUNet_raw/Dataset501_rm009_v1_slices/imagesTs

# 4. Preprocess  #done!
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity

# 5. Train (uses your custom split, no cross-validation)  #done! 
export nnUNet_max_num_epochs=100    
nnUNetv2_train 501 2d 0 -p nnUNetPlans_fixed   

# 6. Generate predictions on validation set
# This creates predictions in the output directory

#predict command using trained model with 4 stages
PRED_DIR="/home/confetti/data/nnunet_results/Dataset501_rm009_v1_slices/nnUNetTrainer__nnUNetPlans__2d_4stages/predicts_on_val"  # Choose where to save predictions
 nnUNetv2_predict \
  -d 501 \
  -tr nnUNetTrainer \
  -p nnUNetPlans \
  -c 2d_4stages \
  -f 0 \
  -i $nnUNet_raw/Dataset501_rm009_v1_slices/imagesTs \
  -o "$PRED_DIR" 


#predict command using trained model with original 7 stages
PRED_DIR="/home/confetti/data/nnunet_results/Dataset501_rm009_v1_slices/nnUNetTrainer__nnUNetPlans__2d/predicts_on_val"  # Choose where to save predictions
 nnUNetv2_predict \
  -d 501 \
  -tr nnUNetTrainer \
  -p nnUNetPlans \
  -c 2d \
  -f 0 \
  -i $nnUNet_raw/Dataset501_rm009_v1_slices/imagesTs \
  -o "$PRED_DIR" 


# Alternative: If you want to specify a checkpoint explicitly
# nnUNetv2_predict \
#     -d 501 \
#     -c 2d \
#     -f 0 \
#     -p nnUNetPlans.fixed2d \
#     -i $nnUNet_raw/Dataset501_MyDataset/imagesTs \
#     -o $PRED_DIR \
#     -chk checkpoint_best.pth

# 7. Evaluate on validation set
PRED_DIR="/home/confetti/data/nnunet_results/Dataset501_rm009_v1_slices/nnUNetTrainer__nnUNetPlans__2d/predicts_on_val"  # Choose where to save predictions
python tools/nnunet_eval_on_validation.py \
  --pred_dir "$PRED_DIR" \
  --gt_dir "$nnUNet_raw/Dataset501_rm009_v1_slices/labelsTr" \
  --num_classes 9 \
  --summary_out package_nnunet_results.csv