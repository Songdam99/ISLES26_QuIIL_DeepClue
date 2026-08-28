import os
import glob
import argparse
import warnings
from multiprocessing import Pool

import numpy as np
import nibabel as nib
import pandas as pd
from tqdm import tqdm
import gc
import nnUNet.nnunetv2.utilities.isles_eval_utils as eval_utils

def load_mask(nifti_path):
    img = nib.load(nifti_path)
    data = np.asanyarray(img.dataobj)
    return img, data


def load_lesion_probability_from_nnunet_npz(npz_path, target_shape):
    data = np.load(npz_path)
    prob = data["probabilities"]

    lesion_prob = prob[1].astype(np.float32)
    lesion_prob = np.transpose(lesion_prob, (2, 1, 0))

    if lesion_prob.shape != target_shape:
        raise ValueError(
            f"Probability shape mismatch after transpose: "
            f"prob {lesion_prob.shape}, target {target_shape}"
        )

    return lesion_prob

def evaluate_one_case(args):
    pred_path, gt_dir, compute_ap = args

    filename = os.path.basename(pred_path)
    gt_path = os.path.join(gt_dir, filename)
    
    if not os.path.exists(gt_path):
        return {
            "Subject_ID": filename.replace(".nii.gz", ""),
            "Error": f"GT not found: {gt_path}",
        }

    try:
        gt_img, gt_data = load_mask(gt_path)
        _, pred_data = load_mask(pred_path)
        

        if gt_data.shape != pred_data.shape:
            return {
                "Subject_ID": filename.replace(".nii.gz", ""),
                "Error": f"Shape mismatch: GT {gt_data.shape}, Pred {pred_data.shape}",
            }

        f1, lcd, dice, num_instance_pred, num_instance_gt = eval_utils.compute_dice_f1_instance_difference(
            gt_data,
            pred_data,
            return_counts=True,
        )

        voxel_volume = np.prod(gt_img.header.get_zooms()[:3]) / 1000.0
        absolute_volume_diff = eval_utils.compute_absolute_volume_difference(
            gt_data,
            pred_data,
            voxel_volume,
        )

        if compute_ap:
            npz_path = pred_path.replace(".nii.gz", ".npz")
            if os.path.exists(npz_path):
                lesion_prob = load_lesion_probability_from_nnunet_npz(
                    npz_path,
                    gt_data.shape,
                )
                pr_auc = eval_utils.compute_pr_auc_average_precision(
                    gt_data,
                    lesion_prob,
                )
            else:
                pr_auc = np.nan
        else:
            pr_auc = np.nan

        results = {
            "Subject_ID": filename.replace(".nii.gz", ""),
            "Dice_Score": dice,
            "Instance_wise_F1": f1,
            "Absolute_Instance_Count_Difference": lcd,
            "Absolute_Volume_Difference": absolute_volume_diff,
            "PR_AUC_Average_Precision": pr_auc,
            "num_instance_pred": num_instance_pred,
            "num_instance_gt": num_instance_gt,
            "Error": "",
        }
        # Release cached NIfTI arrays before returning.
        if gt_img.in_memory:
            gt_img.uncache()
        
        del gt_data, pred_data, gt_img
        if 'lesion_prob' in locals():
            del lesion_prob
        
        gc.collect()
        return results

    except Exception as e:
        del gt_data, pred_data, gt_img
        return {
            "Subject_ID": filename.replace(".nii.gz", ""),
            "Error": repr(e),
        }

def evaluate_folder(gt_dir, pred_dir, num_workers=8, compute_ap=False):
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.nii.gz")))

    if len(pred_files) == 0:
        return pd.DataFrame([])

    jobs = [(pred_path, gt_dir, compute_ap) for pred_path in pred_files]

    if num_workers <= 1:
        results = [evaluate_one_case(job) for job in tqdm(jobs)]
    else:
        with Pool(processes=num_workers) as pool:
            results = list(
                tqdm(
                    pool.imap_unordered(evaluate_one_case, jobs),
                    total=len(jobs),
                )
            )

    df = pd.DataFrame(results)

    if "Error" in df.columns:
        error_df = df[df["Error"].fillna("") != ""]
        if len(error_df) > 0:
            print("\nEvaluation errors:")
            print(error_df[["Subject_ID", "Error"]].to_string(index=False))

        df = df[df["Error"].fillna("") == ""].drop(columns=["Error"])

    return df


def print_summary(df_scores):
    print("\nPer-case evaluation scores:")
    print(df_scores.to_string(index=False))

    mean_dice = df_scores["Dice_Score"].mean()
    std_dice = df_scores["Dice_Score"].std()

    mean_f1 = df_scores["Instance_wise_F1"].mean()
    std_f1 = df_scores["Instance_wise_F1"].std()

    mean_lcd = df_scores["Absolute_Instance_Count_Difference"].mean()
    std_lcd = df_scores["Absolute_Instance_Count_Difference"].std()

    mean_avd = df_scores["Absolute_Volume_Difference"].mean()
    std_avd = df_scores["Absolute_Volume_Difference"].std()

    mean_pr_auc = df_scores["PR_AUC_Average_Precision"].mean(skipna=True)
    std_pr_auc = df_scores["PR_AUC_Average_Precision"].std(skipna=True)
    valid_pr_auc_n = df_scores["PR_AUC_Average_Precision"].notna().sum()

    print("\nOverall summary:")
    print(f"Evaluated cases: {len(df_scores)}")
    print(f"Mean Dice Score: {mean_dice:.4f} (± {std_dice:.4f})")
    print(f"Mean Instance-wise F1 Score: {mean_f1:.4f} (± {std_f1:.4f})")
    print(f"Mean Absolute Instance Count Difference: {mean_lcd:.4f} (± {std_lcd:.4f})")
    print(f"Mean Absolute Volume Difference: {mean_avd:.4f} (± {std_avd:.4f})")

    if valid_pr_auc_n > 0:
        print(
            f"Mean PR-AUC / Average Precision: {mean_pr_auc:.4f} "
            f"(± {std_pr_auc:.4f}, valid n={valid_pr_auc_n})"
        )
    else:
        print("Mean PR-AUC / Average Precision: not available")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_id",         type=int, default=1)
    parser.add_argument("--ground_truth_dir",   type=str, default="DATA/nnUNet_raw/Dataset400_ISLES26Final/labelsTr")
    parser.add_argument("--model_name",         type=str, default="nnUNet")
    parser.add_argument("--configuration",      type=str, default="3d_fullres")
    parser.add_argument("--num_workers",        type=int, default=4)
    parser.add_argument("--compute_ap",         action="store_true")
    parser.add_argument("--loss_name",          type=str, default="")
    parser.add_argument("--prediction_dir",     type=str, default="")
    parser.add_argument("--output_csv",         type=str, default="isles_evaluation_results_BEST.csv")
    args = parser.parse_args()

    args.output_csv = f"{os.path.dirname(args.prediction_dir)}/{args.output_csv}"

    print("Starting ISLES evaluation...")
    print(f"GT dir:   {args.ground_truth_dir}")
    print(f"Pred dir: {args.prediction_dir}")
    print(f"Workers:  {args.num_workers}")
    print(f"Compute AP: {args.compute_ap}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df_scores = evaluate_folder(
            args.ground_truth_dir,
            args.prediction_dir,
            num_workers=args.num_workers,
            compute_ap=args.compute_ap,
        )

    if not df_scores.empty:
        df_scores = df_scores.sort_values("Subject_ID").reset_index(drop=True)
        print_summary(df_scores)

        df_scores.to_csv(args.output_csv, index=False)
        print(f"\nSaved results to '{args.output_csv}'.")
    else:
        print("No evaluation data found. Please check the folder paths.")