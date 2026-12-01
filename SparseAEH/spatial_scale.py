"""Explicit exploratory RBF range specification and Visium pixel calibration."""
import math
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def rbf_length_scale(range_um=200., correlation=.05):
    if not math.isfinite(range_um) or range_um <= 0:
        raise ValueError('range_um must be positive and finite')
    if not math.isfinite(correlation) or not 0 < correlation < 1:
        raise ValueError('correlation must be between zero and one')
    return range_um / math.sqrt(2 * math.log(1 / correlation))


def visium_um_per_coordinate(spatial, positions_file, spacing_um=100.):
    """Calibrate full-resolution image coordinates, not interpolated-spot spacing.

    Use original Visium v1/v2 capture centers (100 um pitch). Require the tissue
    centers to match the input image frame, allowing only an axis permutation.
    Never infer physical resolution from FineST interpolated positions.
    """
    if not math.isfinite(spacing_um) or spacing_um <= 0:
        raise ValueError('spacing_um must be positive and finite')
    names=['barcode','in_tissue','array_row','array_col','pxl_row','pxl_col']
    table=pd.read_csv(positions_file, header=None, names=names)
    # Both Space Ranger headerless and headered position files are supported.
    if str(table.iloc[0, 0]) == 'barcode': table=table.iloc[1:]
    xy=table[['pxl_row','pxl_col']].astype(float).to_numpy()
    spatial=np.asarray(spatial, dtype=float)
    if len(xy)<3 or spatial.ndim!=2 or spatial.shape[1]!=2 or not np.isfinite(spatial).all() or not np.isfinite(xy).all():
        raise ValueError('Need finite two-dimensional coordinates and at least three original spots')
    distance=cKDTree(xy).query(xy,k=2)[0][:,1]
    pitch=float(np.median(distance))
    if pitch<=0 or np.quantile(np.abs(distance/pitch-1), .95) > .05:
        raise ValueError('Original spot spacing is duplicated or irregular; supply a verified coordinate calibration')
    tissue=xy[table.in_tissue.astype(int).to_numpy()==1]
    if len(tissue)<3: raise ValueError('At least three original in-tissue spots are required')
    tree=cKDTree(spatial)
    fractions=[float(np.mean(tree.query(candidate)[0] <= max(1., .01*pitch)))
               for candidate in (tissue,tissue[:,::-1])]
    if max(fractions)<.95:
        raise ValueError('NPC coordinates do not match full-resolution tissue positions; verify units/frame before fitting')
    return spacing_um/pitch, {'calibration':'original Visium capture-center pitch',
        'positions_file':str(positions_file), 'spot_spacing_um':spacing_um,
        'median_spot_spacing_input_units':pitch, 'matched_tissue_fraction':max(fractions)}
