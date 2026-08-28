import os
import glob
import nibabel as nib
from tqdm import tqdm
import uuid
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
import ants
import os.path as osp
import pandas as pd
# Keep ANTs/ITK from oversubscribing threads inside multiprocessing workers.
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"


def convert_to_ras_nib(file_path):
    """Load a NIfTI image in canonical RAS orientation."""
    img = nib.load(file_path)
    return nib.as_closest_canonical(img)


def preprocess_pipeline(img_path, brain_mask_path, gt_mask_path, out_img_path, out_gt_path):
    
    ras_img = convert_to_ras_nib(img_path)
    ras_bmask = convert_to_ras_nib(brain_mask_path)
    ras_gt = convert_to_ras_nib(gt_mask_path)
    ras_gt_data = ras_gt.get_fdata()
    ras_gt_data = (ras_gt_data != 0).astype(np.int8)
    ras_gt = nib.Nifti1Image(ras_gt_data, ras_gt.affine, ras_gt.header)
    nib.save(ras_gt, out_gt_path)
    
    ants_img = ants.utils.from_nibabel_nifti(ras_img)
    ants_bmask = ants.utils.from_nibabel_nifti(ras_bmask)
    ants_bmask = ants.copy_image_info(ants_img, ants_bmask)

    img_n4 = ants.n4_bias_field_correction(ants_img, mask=ants_bmask)
    
    # Preserve the RAS image metadata after the ANTs round trip.
    n4_nib = ants.utils.to_nibabel_nifti(img_n4)
    n4_nib_synced = nib.Nifti1Image(n4_nib.get_fdata(), ras_img.affine, ras_img.header)

    nib.save(n4_nib_synced, out_img_path)
   

def process_single_case(img_id):
    gt_id = img_id.replace('_desc-brain_T1w.nii.gz', '_label-lesion_desc-T1lesion_mask.nii.gz')
    brain_mask_id = f"{osp.dirname(img_id)}/brain_mask.nii.gz"
    
    if not osp.exists(img_id):
        print(f"Missing image: {img_id}")
        return
    if not osp.exists(gt_id):
        print(f"Missing GT: {gt_id}")
        return
    if not osp.exists(brain_mask_id):
        print(f"Missing Brain Mask: {brain_mask_id}")
        return

    case_id = osp.basename(img_id).split('_')[0]
    
    if osp.exists(f"{nnunet_raw_img_root}/{case_id}_0000.nii.gz") and osp.exists(f"{nnunet_raw_label_root}/{case_id}.nii.gz"):
        return
        
    try:
        preprocess_pipeline(
            img_path            = img_id,
            brain_mask_path     = brain_mask_id,
            gt_mask_path        = gt_id,
            out_img_path        = f"{nnunet_raw_img_root}/{case_id}_0000.nii.gz",
            out_gt_path         = f"{nnunet_raw_label_root}/{case_id}.nii.gz",
        )
    except Exception as e:
        print(f"Error processing case {case_id} (File: {img_id}) - Error: {e}")


if __name__ == '__main__':

    num_workers = 8
    root = "../../DATA"

    nnunet_raw_root = f'{root}/nnUNet_raw/Dataset400_ISLES26Final'
    nnunet_raw_img_root = f'{nnunet_raw_root}/imagesTr'
    nnunet_raw_label_root = f'{nnunet_raw_root}/labelsTr'
    os.makedirs(nnunet_raw_img_root, exist_ok = True)
    os.makedirs(nnunet_raw_label_root, exist_ok = True)

    img_list = sorted(glob.glob(f"{root}/Training_raw/ATLAS3_Training_Raw/*/*/*/*/*_T1w.nii.gz"))
    df_header_mismatch = pd.read_csv(f'{root}/Training_raw/ATLAS3_Training_Raw/batch#3_header_mismatch_0618.csv')
    header_mismatch_list = df_header_mismatch['Case ID'].to_list()
    img_list = [vid for vid in img_list if os.path.basename(vid).split('_desc-brain')[0] not in header_mismatch_list]

    print(f"Total files to process: {len(img_list)}")
    
    if len(img_list) > 0:
        
        print(f"Using {num_workers} workers for multiprocessing...")
        
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            list(tqdm(executor.map(process_single_case, img_list), total=len(img_list)))