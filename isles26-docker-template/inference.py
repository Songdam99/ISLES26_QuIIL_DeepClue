"""ISLES26 Grand Challenge inference using a native nnUNetv2 5-fold ensemble."""
from __future__ import annotations

import glob
import json
import os
import tempfile
from pathlib import Path

# os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(
    min(4, os.cpu_count() or 1)
)
import ants
import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

INPUT_PATH = Path("/input")
OUTPUT_PATH = Path("/output")
MODEL_PATH = Path("/opt/ml/model")
RESOURCE_PATH = Path("/opt/app/resources")
DATASET_NAME = "Dataset400_ISLES26Final"
MODEL_FOLDER_NAME = (
    "nnUNetTrainerwShallowCEnFTCenterHeatmapShallow_1500EP__"
    "nnUNetPatchSize160Spacing075_Shallow=CE+0.5FT(alpha=0.3)_"
    "CenterHeatmapShallow_AdaptiveSigma_lam01_con26Plans__3d_fullres"
)
FOLDS = (0,1,2,3,4)
CHECKPOINT_NAME = "checkpoint_final.pth"


def _show_torch_cuda_info() -> None:
    print("=+=" * 10)
    print(f"Torch CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        print(f"CUDA devices: {torch.cuda.device_count()}")
        print(f"Current device: {device}")
        print(f"Device properties: {torch.cuda.get_device_properties(device)}")
    print("=+=" * 10)


def _resolve_model_folder() -> Path:
    """Accept the recommended model layout and a flattened model tarball."""
    candidates = (
        MODEL_PATH / DATASET_NAME / MODEL_FOLDER_NAME,
        MODEL_PATH / MODEL_FOLDER_NAME,
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find the nnUNet model folder at "
        + " or ".join(str(path) for path in candidates)
    )


def _validate_model_folder(model_folder: Path) -> None:
    required = [model_folder / "dataset.json", model_folder / "plans.json"]
    required.extend(model_folder / f"fold_{fold}" / CHECKPOINT_NAME for fold in FOLDS)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing model files:\n" + "\n".join(missing))


def init_model() -> nnUNetPredictor:
    """Load all five folds once, before the health endpoint becomes ready."""
    _show_torch_cuda_info()
    if not torch.cuda.is_available():
        raise RuntimeError("ISLES26 inference requires a CUDA-capable GPU")

    model_folder = _resolve_model_folder()
    _validate_model_folder(model_folder)
    print(f"Loading native nnUNetv2 ensemble from: {model_folder}")
    print(f"Resources loaded from: {RESOURCE_PATH}")

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=False,
        device=torch.device("cuda", 0),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(model_folder), use_folds=FOLDS, checkpoint_name=CHECKPOINT_NAME
    )
    return predictor


def run(model: nnUNetPredictor) -> int:
    handler = {("stroke-metadata", "t1-brain-mri"): interf0_handler}[get_interface_key()]
    return handler(model)


def interf0_handler(predictor: nnUNetPredictor) -> int:
    t1_image_path = find_single_image(INPUT_PATH / "images/t1-brain-mri")
    metadata = load_json_file(INPUT_PATH / "stroke-metadata.json")
    print("Loaded stroke metadata:")
    print(json.dumps(metadata, indent=2))

    # Keep every intermediate in writable /tmp. The original image geometry is
    # retained so both challenge outputs can be returned in the input space.
    with tempfile.TemporaryDirectory(prefix="isles26_", dir="/tmp") as temp_dir:
        temp_path = Path(temp_dir)
        input_dir = temp_path / "input"
        prediction_dir = temp_path / "prediction"
        input_dir.mkdir()
        prediction_dir.mkdir()

        file_ending = predictor.dataset_json["file_ending"]
        staged_input = input_dir / f"isles26_case_0000{file_ending}"
        original_image = preprocess_like_training(
            input_path=t1_image_path,
            output_path=staged_input,
            work_dir=temp_path,
        )

        # The training-time predictor selects final_output from the custom dict
        # output. Its native multi-fold path averages fold logits per tile.
        predictor.predict_from_files_sequential(
            str(input_dir),
            str(prediction_dir),
            save_probabilities=True,
            overwrite=True,
        )

        segmentation_path = prediction_dir / f"isles26_case{file_ending}"
        probability_path = prediction_dir / "isles26_case.npz"
        if not segmentation_path.is_file() or not probability_path.is_file():
            raise RuntimeError("nnUNetv2 did not produce the expected outputs")

        # nnUNet exports into the staged RAS image space. Restore the original
        # challenge grid: nearest-neighbor for labels and linear for probability.
        segmentation_ras = sitk.ReadImage(str(segmentation_path))
        with np.load(probability_path) as archive:
            probabilities = archive["probabilities"]
        if probabilities.ndim != 4 or probabilities.shape[0] < 2:
            raise RuntimeError(
                f"Expected [class, z, y, x] softmax probabilities, got {probabilities.shape}"
            )
        probability_ras = sitk.GetImageFromArray(
            probabilities[1].astype(np.float32, copy=False)
        )
        probability_ras.CopyInformation(segmentation_ras)

        segmentation_original = resample_to_reference(
            segmentation_ras,
            original_image,
            interpolator=sitk.sitkNearestNeighbor,
            output_pixel_type=sitk.sitkUInt8,
        )
        probability_original = resample_to_reference(
            probability_ras,
            original_image,
            interpolator=sitk.sitkLinear,
            output_pixel_type=sitk.sitkFloat32,
        )
        probability_original = sitk.Clamp(
            probability_original, lowerBound=0.0, upperBound=1.0
        )

        write_image(
            OUTPUT_PATH / "images/stroke-lesion-segmentation",
            segmentation_original,
        )
        write_image(
            OUTPUT_PATH / "images/lesion-probability-map",
            probability_original,
        )
    return 0


def preprocess_like_training(
    *, input_path: Path, output_path: Path, work_dir: Path
) -> sitk.Image:
    """Reproduce the external RAS + masked ANTs N4 training preprocessing."""
    original_image = sitk.ReadImage(str(input_path))
    if original_image.GetDimension() != 3:
        raise ValueError(
            f"Expected a 3D T1 image, got dimension {original_image.GetDimension()}"
        )

    # Convert every supported challenge input format to NIfTI first. Reading it
    # with nibabel then reproduces the training script's canonicalization path.
    source_nifti = work_dir / "original_input.nii.gz"
    sitk.WriteImage(original_image, str(source_nifti), useCompression=True)
    ras_image = nib.as_closest_canonical(nib.load(str(source_nifti)))
    ras_data = ras_image.get_fdata()
    if not np.isfinite(ras_data).all():
        raise ValueError("Input T1 contains NaN or infinite values")

    # Reproduce the mask-generation rule used before training. The background
    # may be a constant value other than zero, so exclude the whole-volume
    # median rather than assuming that background is always exactly zero.
    background_intensity = float(np.median(ras_data))
    brain_mask_data = (ras_data != background_intensity).astype(np.uint8)
    if not brain_mask_data.any():
        raise ValueError(
            "Cannot run N4: median-based brain mask is empty "
            f"(median={background_intensity})"
        )
    print(
        "Median-based N4 mask: "
        f"background_intensity={background_intensity}, "
        f"foreground_voxels={int(brain_mask_data.sum())}/"
        f"{brain_mask_data.size}"
    )
    brain_mask = nib.Nifti1Image(
        brain_mask_data,
        ras_image.affine,
        ras_image.header.copy(),
    )

    ants_image = ants.utils.from_nibabel_nifti(ras_image)
    ants_mask = ants.utils.from_nibabel_nifti(brain_mask)
    ants_mask = ants.copy_image_info(ants_image, ants_mask)
    corrected = ants.n4_bias_field_correction(ants_image, mask=ants_mask)

    # Match the training script: use N4 voxel values but force the canonical
    # input affine/header back onto the saved image before nnUNet sees it.
    corrected_nib = ants.utils.to_nibabel_nifti(corrected)
    corrected_synced = nib.Nifti1Image(
        corrected_nib.get_fdata(),
        ras_image.affine,
        ras_image.header,
    )
    nib.save(corrected_synced, str(output_path))
    print(
        "External preprocessing complete: "
        f"orientation={nib.aff2axcodes(corrected_synced.affine)}, "
        f"shape={corrected_synced.shape}, masked N4=True"
    )
    return original_image


def resample_to_reference(
    image: sitk.Image,
    reference: sitk.Image,
    *,
    interpolator: int,
    output_pixel_type: int,
) -> sitk.Image:
    """Map a RAS-space output back to the exact original challenge grid."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetTransform(sitk.Transform(3, sitk.sitkIdentity))
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(0)
    resampler.SetOutputPixelType(output_pixel_type)
    return resampler.Execute(image)


def get_interface_key() -> tuple[str, ...]:
    inputs = load_json_file(INPUT_PATH / "inputs.json")
    return tuple(sorted(item["socket"]["slug"] for item in inputs))


def load_json_file(location: Path) -> dict:
    with location.open() as file:
        return json.load(file)


def find_single_image(location: Path) -> Path:
    files = sorted(
        glob.glob(str(location / "*.mha"))
        + glob.glob(str(location / "*.nii.gz"))
        + glob.glob(str(location / "*.nii"))
    )
    if len(files) != 1:
        raise RuntimeError(f"Expected exactly one image in {location}, found {len(files)}")
    return Path(files[0])


def write_image(location: Path, image: sitk.Image) -> None:
    location.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(location / "output.mha"), useCompression=True)


if __name__ == "__main__":
    raise SystemExit(run(init_model()))
