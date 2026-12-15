# ISLES26 QuIIL-DeepClue

This project is based on [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) and was developed for the [ISLES26 challenge](https://isles-26.grand-challenge.org/).

## Ischemic Stroke Lesion Segmentation Challenge (ISLES'26)

The challenge focuses on automated segmentation of ischemic stroke lesions in T1-weighted MRI, covering acute, sub-acute, and chronic lesions.

Inputs:

- Native-space T1w MRI
- Metadata (`.json`) with covariates such as `DAYS_POST_STROKE`, `CHRONICITY`, and `CENTER`

Output:

- Binary infarct segmentation mask


## Project Structure

```text
.
├── Data/                     # nnU-Net raw and preprocessed datasets
├── Notebook/
│   └── preprocess/           # Data preparation and preprocessing scripts
├── Script/                   # Environment setup and training scripts
├── nnUNet/                   # Modified nnU-Net v2 source code
├── isles26-docker-template/  # Docker inference template for submission
├── test.py                   # Overall evaluation script
└── test_size_aware.py        # Lesion size-aware evaluation script
```


## Installation

Set up the Python environment with the required nnU-Net dependencies, then install the modified nnU-Net source from this repository.

```bash
pip install -e nnUNet
```

## Usage

### 0. Set Environment Variables

```bash
source Script/nnunet_environ.sh
```

This sets `nnUNet_raw`, `nnUNet_preprocessed`, and `nnUNet_results`.

### 1. Train 5 Folds

```bash
bash Script/training.sh
```

The script trains folds `0` to `4` using the configured trainer and plans.

<details>
<summary>Modified plans file</summary>

We copied the default nnU-Net plans file as `nnUNetPatchSize160Spacing075_Shallow=CE+0.5FT(alpha=0.3)_CenterHeatmapShallow_AdaptiveSigma_lam01_con26Plans` and modified the fields below.
```json
{
  "plans_name": "nnUNetPatchSize160Spacing075_Shallow=CE+0.5FT(alpha=0.3)_CenterHeatmapShallow_AdaptiveSigma_lam01_con26Plans",
  
    ...
  
  "configurations": {
    "3d_fullres": {
      "data_identifier": "nnUNetPatch160Spacing075Plans_3d_fullres",
      "patch_size": [160, 160, 160],
      "spacing": [0.75, 0.75, 0.75],
      "loss_shallow": {
        "weight_ce": 1.0,
        "weight_ft": 0.5,
        "alpha": 0.3
      }
    }
  }
}
```

</details>

### 2. Test Each Fold

Run prediction for each fold.

```bash
nnUNetv2_predict \
  -d 400 \
  -i <input_images_dir> \
  -o <fold_pred_dir> \
  -f <fold> \
  -c 3d_fullres \
  -p "nnUNetPatchSize160Spacing075_Shallow=CE+0.5FT(alpha=0.3)_CenterHeatmapShallow_AdaptiveSigma_lam01_con26Plans" \
  -tr "nnUNetTrainerwShallowCEnFTCenterHeatmapShallow_1500EP" \
  --save_probabilities
```

Evaluate the fold predictions.

```bash
python test.py --prediction_dir <fold_pred_dir> --compute_ap
python test_size_aware.py --pred_dir <fold_pred_dir>
```

### 3. Predict with 5-Fold Ensemble

```bash
nnUNetv2_predict \
  -d 400 \
  -i <input_images_dir> \
  -o <ensemble_pred_dir> \
  -f 0 1 2 3 4 \
  -c 3d_fullres \
  -p "nnUNetPatchSize160Spacing075_Shallow=CE+0.5FT(alpha=0.3)_CenterHeatmapShallow_AdaptiveSigma_lam01_con26Plans" \
  -tr "nnUNetTrainerwShallowCEnFTCenterHeatmapShallow_1500EP"
```
