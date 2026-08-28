import argparse

import nibabel as nib
import numpy as np
from scipy import ndimage
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import os
from collections import defaultdict
from multiprocessing import Pool, cpu_count

IOU_THR = 0.2

def get_size_bin(vol_mm3):
    if vol_mm3 < 100:     return "<0.1mL"
    elif vol_mm3 < 1000:  return "0.1~1mL"
    elif vol_mm3 < 5000:  return "1~5mL"
    elif vol_mm3 < 20000: return "5~20mL"
    else:                 return ">=20mL"

SIZE_BINS = ["<0.1mL", "0.1~1mL", "1~5mL", "5~20mL", ">=20mL"]

def process_case(args):
    pred_path, gt_dir = args
    case_id  = pred_path.stem.replace(".nii", "")
    gt_path  = gt_dir / f"{case_id}.nii.gz"

    if not gt_path.exists():
        return [], []

    gt_nib    = nib.load(gt_path)
    pred_nib  = nib.load(pred_path)
    voxel_vol = np.prod(gt_nib.header.get_zooms())

    gt_arr   = gt_nib.get_fdata().astype(bool)
    pred_arr = pred_nib.get_fdata().astype(bool)

    gt_labeled, n_gt = ndimage.label(gt_arr)
    pred_labeled, n_pred = ndimage.label(pred_arr)

    gt_voxel_counts = np.bincount(gt_labeled.ravel()) if n_gt > 0 else np.array([0])
    pred_voxel_counts = np.bincount(pred_labeled.ravel()) if n_pred > 0 else np.array([0])

    intersections = defaultdict(list)
    if n_gt > 0 and n_pred > 0:
        overlap = (gt_labeled > 0) & (pred_labeled > 0)
        if overlap.any():
            gt_ov = gt_labeled[overlap]
            pred_ov = pred_labeled[overlap]

            # Encode label pairs for fast overlap counting.

            encoded = gt_ov.astype(np.int64) * (n_pred + 1) + pred_ov
            unique_encoded, counts = np.unique(encoded, return_counts=True)

            gt_labels = unique_encoded // (n_pred + 1)
            pred_labels = unique_encoded % (n_pred + 1)

            for g, p, count in zip(gt_labels, pred_labels, counts):
                inter_vol = count * voxel_vol
                gt_vol = gt_voxel_counts[g] * voxel_vol
                pred_vol = pred_voxel_counts[p] * voxel_vol
                union_vol = gt_vol + pred_vol - inter_vol
                iou = inter_vol / union_vol
                dice = 2 * inter_vol / (gt_vol + pred_vol)
                intersections[g].append((p, iou, dice))

    matched_pred = set()
    case_gt_records = []
    case_pred_records = []

    for g in range(1, n_gt + 1):
        gt_vol   = gt_voxel_counts[g] * voxel_vol
        size_bin = get_size_bin(gt_vol)

        best_iou  = 0.0
        best_p    = -1
        best_dice = None
        for p, iou, dice in intersections.get(g, []):
            if p in matched_pred:
                continue
            if iou > best_iou:
                best_iou  = iou
                best_p    = p
                best_dice = dice

        if best_iou >= IOU_THR:
            matched_pred.add(best_p)
            pred_vol = pred_voxel_counts[best_p] * voxel_vol
            vol_ratio = pred_vol / gt_vol
            case_gt_records.append({
                "case_id":  case_id,
                "gt_vol":   gt_vol,
                "size_bin": size_bin,
                "detected": True,
                "iou":      best_iou,
                "dice":     best_dice,
                "vol_ratio": vol_ratio,
            })
        else:
            case_gt_records.append({
                "case_id":  case_id,
                "gt_vol":   gt_vol,
                "size_bin": size_bin,
                "detected": False,
                "iou":      best_iou,
                "dice":     None,
                "vol_ratio": None,
            })

    for p in range(1, n_pred + 1):
        pred_vol = pred_voxel_counts[p] * voxel_vol
        case_pred_records.append({
            "case_id":  case_id,
            "pred_vol": pred_vol,
            "size_bin": get_size_bin(pred_vol),
            "matched":  p in matched_pred,
        })

    return case_gt_records, case_pred_records

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred_dir',       type=str, default="")
    parser.add_argument("--gt_dir",         type=str, default="DATA/nnUNet_raw/Dataset400_ISLES26Final/labelsTr")
    parser.add_argument('--num_workers',    type=int, default=min(cpu_count(), 8))
    parser.add_argument('--output_csv',     type=str, default="")
    args = parser.parse_args()
    
    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)

    pred_paths = sorted(pred_dir.glob("*.nii.gz"))
    tasks = [(p, gt_dir) for p in pred_paths]

    gt_records = []
    pred_records = []

    num_workers = max(1, args.num_workers)
    print(f"Using {num_workers} processes for evaluation...")

    if num_workers == 1:
        results = [process_case(task) for task in tqdm(tasks)]
    else:
        with Pool(num_workers) as pool:
            results = list(tqdm(pool.imap(process_case, tasks), total=len(tasks)))

    for case_gt, case_pred in results:
        gt_records.extend(case_gt)
        pred_records.extend(case_pred)

    gt_df = pd.DataFrame(
        gt_records,
        columns=["case_id", "gt_vol", "size_bin", "detected", "iou", "dice", "vol_ratio"],
    )
    pred_df = pd.DataFrame(
        pred_records,
        columns=["case_id", "pred_vol", "size_bin", "matched"],
    )

    summary_records = []

    print(f"{'Size Bin':<12} "
          f"{'Recall':>8} "
          f"{'Precision':>10} "
          f"{'Lesion F1':>10} "
          f"{'Dice (det.)':>12} "
          f"{'Ratio (det.)':>12} "
          f"{'TP':>7} "
          f"{'FP':>7} "
          f"{'FN':>7} "
          f"{'GT N':>7} "
          f"{'Pred N':>7}")
    print("=" * 104)

    
    for size in SIZE_BINS:
        gt_grp  = gt_df[gt_df["size_bin"] == size]
        n_gt    = len(gt_grp)
        n_tp_gt = gt_grp["detected"].sum()
        recall  = n_tp_gt / n_gt if n_gt > 0 else 0

        pred_grp  = pred_df[pred_df["size_bin"] == size]
        n_pred    = len(pred_grp)
        n_tp_pred = pred_grp["matched"].sum()
        precision = n_tp_pred / n_pred if n_pred > 0 else 0
        lesion_f1 = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0
        fp = n_pred - n_tp_pred
        fn = n_gt - n_tp_gt

        det_grp = gt_grp[gt_grp["detected"] == True]
        dice    = det_grp["dice"].mean() if len(det_grp) > 0 else 0
        ratio   = det_grp["vol_ratio"].mean() if len(det_grp) > 0 else 0

        summary_records.append({
            "size_bin": size,
            "recall": recall,
            "precision": precision,
            "lesion_f1": lesion_f1,
            "matched_dice": dice,
            "matched_volume_ratio": ratio,
            "tp": int(n_tp_gt),
            "fp": int(fp),
            "fn": int(fn),
            "gt_n": int(n_gt),
            "pred_n": int(n_pred),
        })

        print(f"{size:<12} "
              f"{recall:>8.3f} "
              f"{precision:>10.3f} "
              f"{lesion_f1:>10.3f} "
              f"{dice:>12.3f} "
              f"{ratio:>12.3f} "
              f"{n_tp_gt:>7} "
              f"{fp:>7} "
              f"{fn:>7} "
              f"{n_gt:>7} "
              f"{n_pred:>7}")

    save_root = Path(os.path.dirname(pred_dir))
    output_csv = Path(args.output_csv) if args.output_csv else save_root / "lesion_wise_size_summary.csv"
    save_root.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summary_records)
    gt_df.to_csv(save_root / "lesion_wise_gt.csv", index=False)
    pred_df.to_csv(save_root / "lesion_wise_pred.csv", index=False)
    summary_df.to_csv(output_csv, index=False)
    print(f"Saved size-bin summary to {output_csv}")

if __name__ == "__main__":
    main()