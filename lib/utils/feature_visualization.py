from sklearn.decomposition import PCA
import torch
############### PCA to RGB visualization #########################

def pca_fvol_to_rgb_gpu(feats_list, final_image_shape, device="cuda"):
    """
    GPU-accelerated PCA on fvol flattened features.
    
    Input:
        feats_list: (N, C) np.ndarray
        final_image_shape: tuple -> reshaped into (*shape, 3)

    Output:
        rgb_vis: (*final_image_shape, 3) normalized to [0,1]
    """

    N, C = feats_list.shape

    # If channels <= 3: reshape directly
    if C <= 3:
        rgb = torch.from_numpy(feats_list).to(device=device, dtype=torch.float32)
        rgb = rgb.reshape(*final_image_shape, C)
        rgb = rgb - rgb.min()
        if rgb.max() > 0:
            rgb = rgb / rgb.max()
        return rgb.cpu().numpy()

    # ---------------------------------------------------------
    # 1. Move to GPU
    # ---------------------------------------------------------
    X = torch.from_numpy(feats_list).to(device=device, dtype=torch.float32)  # [N, C]

    # ---------------------------------------------------------
    # 2. Center the data
    # ---------------------------------------------------------
    mean = X.mean(dim=0, keepdim=True)
    Xc = X - mean  # [N, C]

    # ---------------------------------------------------------
    # 3. SVD decomposition (Xc = U S Vh)
    #     Vh.shape = (C, C), top 3 PCs = Vh[:3]
    # ---------------------------------------------------------
    # Unlike CPU PCA, torch.linalg.svd is already optimized & GPU-friendly.
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)

    # PCs = Xc @ Vh[:3].T → yields (N, 3)
    PCs = Xc @ Vh[:3].T   # [N, 3]

    # ---------------------------------------------------------
    # 4. Normalize result to 0–1
    # ---------------------------------------------------------
    pcs_min = PCs.min(dim=0).values
    pcs_max = PCs.max(dim=0).values
    denom = (pcs_max - pcs_min).clamp(min=1e-8)
    PCs_norm = (PCs - pcs_min) / denom  # [N, 3]

    # ---------------------------------------------------------
    # 5. Reshape to final image shape
    # ---------------------------------------------------------
    rgb_vis = PCs_norm.reshape(*final_image_shape, 3)

    # Bring back to CPU as numpy
    return rgb_vis.cpu().numpy()



def three_pca_as_rgb_image(feats_list,final_image_shape,gpu=False):
    # PCA to 3 components
    """
    Applies Principal Component Analysis (PCA) to reduce a feature array to 3 components 
    and map the result into an RGB image for visualization.
    gpu accelearted version is more faster when N > 100 K 

    Parameters:
    ----------
    feats_list : np.ndarray
        A 2D array of shape (N, C), where N is the number of pixels (or spatial locations) 
        and C is the number of feature channels at each location. C must be >= 1.
    
    final_image_shape : tuple
        A tuple of two or three integers representing the shape (Z, Y, X) or (H, W, D) of the output 
        image volume. The product of these dimensions must match N.

    Returns:
    -------
    rgb_vis : np.ndarray
        A 4D array of shape (*final_image_shape, 3), where the last dimension represents
        the three principal components mapped to RGB channels. The values are normalized 
        to the range [0, 1] for display.
    """
    C = feats_list.shape[-1]

    if C <=3:
        return feats_list.reshape(*final_image_shape,C)
    if gpu:
        return pca_fvol_to_rgb_gpu(feats_list,final_image_shape,device="cuda")
    
    else:
        # Use sklearn PCA for CPU
        
        pca = PCA(n_components=3)
        rgb_vis = pca.fit_transform(feats_list).reshape(*final_image_shape, 3)
        # Normalize for display
        rgb_vis = (rgb_vis - rgb_vis.min()) / (rgb_vis.max() - rgb_vis.min())
        return rgb_vis


