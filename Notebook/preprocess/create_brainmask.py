import os
from tqdm import tqdm
from glob import glob
import numpy as np
import nibabel as nib
import cc3d
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

def create_brain_mask(vol_id):
    
    case_id, sub_id, ses_id, _, bname = vol_id.split('/')[-5:]

    save_path = f"{os.path.dirname(vol_id)}/brain_mask.nii.gz"
    if os.path.exists(save_path): return
    orig = nib.load(vol_id)
    ras = nib.as_closest_canonical(orig)
    data = ras.get_fdata()
    
    intensity = data.flatten()
    intensity_median = np.median(intensity)
    
    brain_mask = (data != intensity_median)

    labels = cc3d.connected_components(brain_mask)
    counts = np.bincount(labels.ravel())

    nib.save(nib.Nifti1Image(
        brain_mask.astype(np.uint8), affine=ras.affine
    ), save_path)

root = '../../DATA/Training_raw/ATLAS3_Training_Raw'
vol_ids = glob(f"{root}/*/*/*/*/*_T1w.nii.gz")

with ProcessPoolExecutor(max_workers=4) as executor:
    list(tqdm(executor.map(create_brain_mask, vol_ids), total=len(vol_ids)))