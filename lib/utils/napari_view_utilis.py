from typing import Optional, Tuple, Dict, Any

import numpy as np



def _filter_layer_name_with_pattern(layers,name_patterns:list):
    layer_names=set()
    for pattern in name_patterns:
        lst=[layer.name for layer  in layers if pattern in layer.name]
        layer_names.update(lst)
    return layer_names

def _round_and_clip_bbox(y0: float, x0: float, y1: float, x1: float, H: int, W: int) -> Optional[Tuple[int, int, int, int]]:
    """
    Convert float bbox coords to int pixel indices, clipped to [0,H/W], and ensure non-empty.
    Returns (y0, y1, x0, x1) in inclusive-exclusive indexing, or None if invalid.
    """
    y_min = max(0, int(np.floor(min(y0, y1))))
    y_max = min(H, int(np.ceil(max(y0, y1))))
    x_min = max(0, int(np.floor(min(x0, x1))))
    x_max = min(W, int(np.ceil(max(x0, x1))))

    if y_max <= y_min or x_max <= x_min:
        return None
    return (y_min, y_max, x_min, x_max)


def find_valid_rectangle_bbox_from_shapes(state: Dict[str, Any]) -> Optional[Tuple[int, int, int, int]]:
    
    """
    Inspect state['layers']['shapes'] (a napari Shapes layer) and extract a valid rectangle bbox
    in pixel coords relative to the current ROI.
    
    Rules:
      - Uses the last rectangle in the layer that is visible.
      - Accepts napari rectangle data given as 4 corner vertices [[y,x], ...].
      - Validates bbox lies within the current ROI spatial size.

    Returns:
      (y0, y1, x0, x1) in int, inclusive-exclusive indexing; or None if no valid rectangle.

    Assumes:
      - state['roi'] is an array whose first two dims are (H, W) (RGB or grayscale both fine).
      - state['layers']['shapes'] is a napari shapes layer or None.
    """
    
    layers = state.get("layers", {})

    shape_layer_name_set = _filter_layer_name_with_pattern(layers,name_patterns=['Shapes'])
    if len(shape_layer_name_set) == 0:
        return None

    shape_layer_name = next(iter(shape_layer_name_set))
    verts = layers[shape_layer_name].data

    roi = state['roi']

    if roi is None:
        return None

    dims = state['dims']

    if dims ==2:
        H,W = roi.shape[:dims]
    else:
        D,H,W = roi.shape[:dims]
    
    verts = np.asarray(verts)  # expected shape (4, 2): [[y,x], ...]
    verts = np.squeeze(verts)
    ys = verts[:, -2]
    xs = verts[:, -1]

    bbox = _round_and_clip_bbox(ys.min(), xs.min(), ys.max(), xs.max(), H, W)
    if bbox is not None:
        return bbox

    return None




def safe_remove_layer_given_full_name(layers,name):
    for layer in layers:
        if layer.name == name:
            layers.remove(name)
    
def toggle_layer_visibility(layers,name_patterns):
    layer_names=_filter_layer_name_with_pattern(layers,name_patterns)

    # if not all the layer have the same visible status, set all the layer.visibity to False;
    # else set all the layer.visibity the negation

    # Check if all layers have the same visibility status
    all_visible_status = [layers[layer_name].visible for layer_name in layer_names]

    if all(all_visible_status) or not any(all_visible_status):
        # If all layers have the same visibility status, set all to the negation of their current state
        new_visibility = not all_visible_status[0]
        for layer_name in layer_names:
            layers[layer_name].visible = new_visibility
            print(f"visibility of layer '{layer_name}' is {new_visibility} now")
    else:
        # If not all layers have the same visibility, set all layers to False
        for layer_name in layer_names:
            layers[layer_name].visible = False
            print(f"visibility of layer '{layer_name}' is False now")


def get_dims_displayed(layer):
    # layer._dims_displayed was removed in
    # https://github.com/napari/napari/pull/5003
    if hasattr(layer, "_slice_input"):
        return layer._slice_input.displayed
    return layer._dims_displayed


def point_in_layer_bounding_box(point, layer):
    """Determine whether an nD point is inside a layers nD bounding box.

    Parameters
    ----------
    point : np.ndarray
        (n,) array containing nD point coordinates to check.
    layer : napari.layers.Layer
        napari layer to get the bounding box from
    
    Returns
    -------
    bool
        True if the point is in the bounding box of the layer,
        otherwise False
    
    Notes
    -----
    For a more general point-in-bbox function, see:
        `napari_threedee.utils.geometry.point_in_bounding_box`
    """
    dims_displayed = get_dims_displayed(layer)
    bbox = layer._display_bounding_box(dims_displayed).T
    if np.any(point < bbox[0]) or np.any(point > bbox[1]):
        return False
    else:
        return True


