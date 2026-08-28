from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from scipy.ndimage import (
    center_of_mass,
    distance_transform_edt,
    find_objects,
    generate_binary_structure,
    label as ndi_label,
)

from nnunetv2.training.loss.center_heatmap import CenterNetFocalLoss


@dataclass(frozen=True)
class InternalMapHeatmapTarget:
    """On-the-fly internal distance-map supervision for a 3D batch."""

    heatmap: torch.Tensor
    num_centers: torch.Tensor
    valid_mask: torch.Tensor


def _validate_spacing(spacing: Sequence[float], ndim: int) -> np.ndarray:
    spacing_array = np.asarray(spacing, dtype=np.float64)
    if spacing_array.shape != (ndim,):
        raise ValueError(
            f"spacing must have {ndim} values matching the spatial axes, got {spacing}"
        )
    if np.any(spacing_array <= 0):
        raise ValueError(f"spacing values must be positive, got {spacing}")
    return spacing_array


def _make_one_internal_map(
    gt: np.ndarray,
    spacing: Sequence[float],
    *,
    gamma: float,
    connectivity: int,
    single_peak: bool,
    plateau_value: float,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """
    Generate an internal distance map for one binary image.

    EDT is evaluated only in the local bounding box of each connected
    component. Values below one are not soft positives for CenterNet-style
    focal loss; they reduce the negative penalty near an instance center.
    """
    if gt.ndim != 3:
        raise ValueError(f"gt must be a 3D array, got shape {gt.shape}")

    spacing_array = _validate_spacing(spacing, gt.ndim)
    structure = generate_binary_structure(rank=gt.ndim, connectivity=connectivity)
    instance_map, number_of_instances = ndi_label(gt, structure=structure)
    instance_map = instance_map.astype(np.int64, copy=False)

    distance_map = np.zeros_like(gt, dtype=np.float32)
    spatial_shape = gt.shape

    # find_objects returns one bounding box per connected component.
    instance_bounding_boxes = find_objects(instance_map)

    for instance_id, bounding_box in enumerate(instance_bounding_boxes, start=1):
        if bounding_box is None:
            continue

        # Add a one-voxel background margin when possible. This preserves the
        # EDT result near the instance boundary without transforming the full
        # image volume.
        expanded_box = tuple(
            slice(
                max(0, axis_slice.start - 1),
                min(spatial_shape[axis], axis_slice.stop + 1),
            )
            for axis, axis_slice in enumerate(bounding_box)
        )

        local_instance_map = instance_map[expanded_box]
        local_instance_mask = local_instance_map == instance_id
        local_distance = distance_transform_edt(
            local_instance_mask,
            sampling=spacing_array,
        ).astype(np.float32)

        instance_distances = local_distance[local_instance_mask]
        if instance_distances.size == 0:
            continue

        maximum_distance = float(instance_distances.max())
        if maximum_distance <= 0:
            continue

        normalized_distance = (local_distance / maximum_distance) ** gamma

        if single_peak:
            maximum_mask = local_instance_mask & np.isclose(
                local_distance,
                maximum_distance,
            )
            maximum_coordinates = np.argwhere(maximum_mask)
            if maximum_coordinates.size == 0:
                continue

            centroid = np.asarray(center_of_mass(local_instance_mask), dtype=np.float64)
            squared_distances = np.sum(
                ((maximum_coordinates - centroid[None]) * spacing_array) ** 2,
                axis=1,
            )
            selected_center = maximum_coordinates[np.argmin(squared_distances)]

            normalized_distance[maximum_mask] = plateau_value
            normalized_distance[tuple(selected_center)] = 1.0

        local_output = distance_map[expanded_box]
        local_output[local_instance_mask] = normalized_distance[local_instance_mask]

    has_background = not bool(gt.all())

    return (
        distance_map,
        instance_map,
        int(number_of_instances),
        has_background,
    )


@torch.no_grad()
def build_internalmap_heatmap_3d(
    target: torch.Tensor,
    spacing: Sequence[float],
    *,
    gamma: float = 1.0,
    connectivity: int = 1,
    single_peak: bool = True,
    plateau_value: float = 0.9,
    ignore_label: int | None = None,
) -> InternalMapHeatmapTarget:
    """
    Create one internal EDT heatmap target per connected GT lesion.

    The returned ``heatmap`` can be passed directly to
    :class:`CenterNetFocalLoss`. With ``single_peak=True`` each connected
    component has exactly one voxel with value ``1.0``; the remaining internal
    EDT values only reduce the negative focal term inside the lesion.
    """
    if target.ndim != 5 or target.shape[1] != 1:
        raise ValueError(f"target must have shape [B, 1, D, H, W], got {target.shape}")
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if connectivity not in (1, 2, 3):
        raise ValueError("3D connectivity must be one of 1, 2, or 3")
    if not 0 <= plateau_value < 1:
        raise ValueError("plateau_value must satisfy 0 <= plateau_value < 1")

    spacing_array = _validate_spacing(spacing, ndim=3)
    target_numpy = target.detach().cpu().numpy()
    heatmaps = np.zeros(target_numpy.shape, dtype=np.float32)
    valid_masks = np.ones(target_numpy.shape, dtype=np.bool_)
    num_centers = np.zeros(target_numpy.shape[0], dtype=np.int64)

    for batch_index in range(target_numpy.shape[0]):
        sample = target_numpy[batch_index, 0]
        valid = np.ones(sample.shape, dtype=np.bool_)
        if ignore_label is not None:
            valid = sample != ignore_label
            valid_masks[batch_index, 0] = valid

        foreground = (sample > 0) & valid
        distance_map, _, number_of_instances, _ = _make_one_internal_map(
            foreground,
            spacing=spacing_array,
            gamma=gamma,
            connectivity=connectivity,
            single_peak=single_peak,
            plateau_value=plateau_value,
        )
        heatmaps[batch_index, 0] = distance_map
        num_centers[batch_index] = number_of_instances

    return InternalMapHeatmapTarget(
        heatmap=torch.from_numpy(heatmaps),
        num_centers=torch.from_numpy(num_centers),
        valid_mask=torch.from_numpy(valid_masks),
    )


__all__ = [
    "CenterNetFocalLoss",
    "InternalMapHeatmapTarget",
    "build_internalmap_heatmap_3d",
]
