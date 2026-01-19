import tifffile as tif
from scipy.ndimage import zoom
import numpy as np




def load_sample_data(region_key: str = "2_3", DOWNSAMPLE = True ):

    #parent_dir for 'roi' 'mask' and 'gt' is parent1
    parent='./data/dataset1'

    roi_path = f"{parent}/{region_key}_roi.tif"
    label_path = f"{parent}/{region_key}_label.tif" 
    mask_path = f"{parent}/{region_key}_mask.tif" 
    gt_path = f"{parent}/{region_key}_gt.tif" 

    roi = tif.imread(roi_path)
    label = tif.imread(label_path) if label_path is not None else  None
    mask = tif.imread(mask_path) if mask_path is not None else None
    gt = tif.imread(gt_path) if gt_path is not None else None


    if DOWNSAMPLE is True:
        if len(roi.shape) ==3:
            roi = zoom(roi, zoom=(0.25,0.25,1), order=1)  # downsample to 0.5x for faster testing
        else:
            roi = zoom(roi, zoom=0.25, order=1)  # downsample to 0.5x for faster testing
        label = zoom(label, zoom=0.25, order=0)  if label is not None else None
        mask = zoom(mask, zoom=0.25, order=0)  if mask is not None else None
        gt = zoom(gt, zoom=0.25, order=0)  if gt is not None else None

    return roi , label,mask,gt