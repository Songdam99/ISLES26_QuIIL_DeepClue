from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import Sequence

import numpy as np
import torch
from scipy import ndimage
from torch import nn


@dataclass(frozen=True)
class CenterHeatmapTarget:
    """On-the-fly center supervision for an augmented 3D segmentation batch."""

    heatmap: torch.Tensor
    num_centers: torch.Tensor
    valid_mask: torch.Tensor


def _validate_spacing(spacing: Sequence[float]) -> np.ndarray:
    spacing_array = np.asarray(spacing, dtype=np.float64)
    if spacing_array.shape != (3,):
        raise ValueError(f"spacing must have three values (z, y, x), got {spacing}")
    if np.any(spacing_array <= 0):
        raise ValueError(f"spacing values must be positive, got {spacing}")
    return spacing_array


def _draw_gaussian_3d(
    heatmap: np.ndarray,
    center: np.ndarray,
    sigma_vox: np.ndarray,
    truncate: float,
) -> None:
    radius = np.ceil(truncate * sigma_vox).astype(np.int64)
    starts = np.maximum(center - radius, 0)
    ends = np.minimum(center + radius + 1, np.asarray(heatmap.shape))

    if np.any(starts >= ends):
        return

    axes = [
        np.arange(start, end, dtype=np.float32) - float(center[axis])
        for axis, (start, end) in enumerate(zip(starts, ends))
    ]
    zz, yy, xx = np.meshgrid(*axes, indexing="ij")
    gaussian = np.exp(
        -0.5
        * (
            (zz / sigma_vox[0]) ** 2
            + (yy / sigma_vox[1]) ** 2
            + (xx / sigma_vox[2]) ** 2
        )
    ).astype(np.float32, copy=False)

    slices = tuple(slice(int(start), int(end)) for start, end in zip(starts, ends))
    np.maximum(heatmap[slices], gaussian, out=heatmap[slices])
    heatmap[tuple(center)] = 1.0


@torch.no_grad()
def build_center_heatmap_3d(
    target: torch.Tensor,
    spacing: Sequence[float],
    *,
    sigma_mode: str = "equivalent_sphere",
    sigma_min_vox: float = 1.0,
    sigma_max_vox: float = 8.0,
    sigma_divisor: float = 3.0,
    truncate: float = 3.0,
    connectivity: int = 1,
    ignore_label: int | None = None,
) -> CenterHeatmapTarget:
    """
    Create one Gaussian center target per connected GT lesion.

    This must be called on the full-resolution target *after* spatial data
    augmentation. Gaussian values below one are not soft positives; they only
    reduce the negative term in :class:`CenterNetFocalLoss`.
    """
    if target.ndim != 5 or target.shape[1] != 1:
        raise ValueError(f"target must have shape [B, 1, D, H, W], got {target.shape}")
    if sigma_mode != "equivalent_sphere":
        raise ValueError(f"unsupported sigma_mode={sigma_mode!r}")
    if sigma_min_vox <= 0 or sigma_max_vox < sigma_min_vox:
        raise ValueError(
            "sigma bounds must satisfy 0 < sigma_min_vox <= sigma_max_vox"
        )
    if sigma_divisor <= 0 or truncate <= 0:
        raise ValueError("sigma_divisor and truncate must be positive")
    if connectivity not in (1, 2, 3):
        raise ValueError("3D connectivity must be one of 1, 2, or 3")

    spacing_array = _validate_spacing(spacing)
    target_numpy = target.detach().cpu().numpy()
    heatmaps = np.zeros(target_numpy.shape, dtype=np.float32)
    valid_masks = np.ones(target_numpy.shape, dtype=np.bool_)
    num_centers = np.zeros(target_numpy.shape[0], dtype=np.int64)
    structure = ndimage.generate_binary_structure(rank=3, connectivity=connectivity)
    voxel_volume_mm3 = float(np.prod(spacing_array))

    for batch_index in range(target_numpy.shape[0]):
        sample = target_numpy[batch_index, 0]
        valid = np.ones(sample.shape, dtype=np.bool_)
        if ignore_label is not None:
            valid = sample != ignore_label
            valid_masks[batch_index, 0] = valid

        foreground = (sample > 0) & valid
        instance_map, number_of_instances = ndimage.label(
            foreground,
            structure=structure,
        )
        num_centers[batch_index] = number_of_instances

        for instance_id in range(1, number_of_instances + 1):
            coordinates = np.argwhere(instance_map == instance_id)
            if coordinates.size == 0:
                continue

            center = np.rint(coordinates.mean(axis=0)).astype(np.int64)
            center = np.clip(center, 0, np.asarray(sample.shape) - 1)

            volume_mm3 = float(len(coordinates)) * voxel_volume_mm3
            equivalent_radius_mm = (3.0 * volume_mm3 / (4.0 * pi)) ** (1.0 / 3.0)
            sigma_mm = equivalent_radius_mm / sigma_divisor
            sigma_vox = sigma_mm / spacing_array
            sigma_vox = np.clip(sigma_vox, sigma_min_vox, sigma_max_vox)

            _draw_gaussian_3d(
                heatmaps[batch_index, 0],
                center=center,
                sigma_vox=sigma_vox,
                truncate=truncate,
            )

    return CenterHeatmapTarget(
        heatmap=torch.from_numpy(heatmaps),
        num_centers=torch.from_numpy(num_centers),
        valid_mask=torch.from_numpy(valid_masks),
    )


class CenterNetFocalLoss(nn.Module):
    """Penalty-reduced focal loss from CenterNet, normalized per patient."""

    def __init__(self, alpha: float = 2.0, beta: float = 4.0, eps: float = 1e-4):
        super().__init__()
        if alpha < 0 or beta < 0:
            raise ValueError("alpha and beta must be non-negative")
        if not 0 < eps < 0.5:
            raise ValueError("eps must be between zero and 0.5")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)

        self.last_positive_loss = None
        self.last_negative_loss = None
        # print(f'>>>>>>>> [CenterNetFocal loss] alpha: {self.alpha}, beta: {self.beta}')

    
    def forward(
        self,
        logits: torch.Tensor,
        target_heatmap: torch.Tensor,
        num_centers: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if logits.ndim != 5 or logits.shape[1] != 1:
            raise ValueError(f"logits must have shape [B, 1, D, H, W], got {logits.shape}")
        if target_heatmap.shape != logits.shape:
            raise ValueError(
                f"target_heatmap must match logits, got {target_heatmap.shape} and {logits.shape}"
            )
        if num_centers.numel() != logits.shape[0]:
            raise ValueError("num_centers must contain one value per batch sample")

        # Always evaluate the focal terms in FP32 for AMP stability.
        prediction = torch.sigmoid(logits.float()).clamp(self.eps, 1.0 - self.eps)
        target_heatmap = target_heatmap.to(device=logits.device, dtype=torch.float32)
        num_centers = num_centers.to(device=logits.device)

        if valid_mask is None:
            valid_mask = torch.ones_like(target_heatmap, dtype=torch.bool)
        else:
            if valid_mask.shape != logits.shape:
                raise ValueError("valid_mask must match logits")
            valid_mask = valid_mask.to(device=logits.device, dtype=torch.bool)

        positive_mask = target_heatmap.eq(1.0) & valid_mask
        negative_mask = target_heatmap.lt(1.0) & valid_mask

        positive_cost = -torch.log(prediction) * (1.0 - prediction).pow(self.alpha)
        negative_cost = (
            -torch.log(1.0 - prediction)
            * prediction.pow(self.alpha)
            * (1.0 - target_heatmap).pow(self.beta)
        )

        batch_losses = []
        batch_positive_losses, batch_negative_losses = [], []
        for batch_index in range(logits.shape[0]):
            positive_sum = positive_cost[batch_index][positive_mask[batch_index]].sum()
            negative_sum = negative_cost[batch_index][negative_mask[batch_index]].sum()
            count = int(num_centers[batch_index].item())
            if count > 0:
                sample_loss = (positive_sum + negative_sum) / float(count)
                pos_sample_loss = positive_sum / float(count)
                neg_sample_loss = negative_sum / float(count)
            else:
                # A no-lesion sample must still suppress false positive peaks.
                sample_loss = negative_sum
                pos_sample_loss = positive_sum
                neg_sample_loss = negative_sum

            batch_losses.append(sample_loss)
            batch_positive_losses.append(pos_sample_loss)
            batch_negative_losses.append(neg_sample_loss)
        
        self.last_positive_loss = torch.stack(batch_positive_losses).mean()
        self.last_negative_loss = torch.stack(batch_negative_losses).mean()

        return torch.stack(batch_losses).mean()


class CenterNetSplitAlphaFocalLoss(CenterNetFocalLoss):
    """CenterNet focal loss with separate positive and negative alpha values."""

    def __init__(
        self,
        positive_alpha: float = 2.0,
        negative_alpha: float = 2.0,
        beta: float = 4.0,
        eps: float = 1e-4,
    ):
        super().__init__(alpha=positive_alpha, beta=beta, eps=eps)
        if negative_alpha < 0:
            raise ValueError("negative_alpha must be non-negative")
        self.positive_alpha = float(positive_alpha)
        self.negative_alpha = float(negative_alpha)
        print(f'>>>>>>>> [CenterNetSplitAlphaFocalLoss loss] alpha[pos/neg]: {positive_alpha}/{negative_alpha}, beta: {self.beta}')
        # exit()
        

    def forward(
        self,
        logits: torch.Tensor,
        target_heatmap: torch.Tensor,
        num_centers: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if logits.ndim != 5 or logits.shape[1] != 1:
            raise ValueError(f"logits must have shape [B, 1, D, H, W], got {logits.shape}")
        if target_heatmap.shape != logits.shape:
            raise ValueError(
                f"target_heatmap must match logits, got {target_heatmap.shape} and {logits.shape}"
            )
        if num_centers.numel() != logits.shape[0]:
            raise ValueError("num_centers must contain one value per batch sample")

        # Always evaluate the focal terms in FP32 for AMP stability.
        prediction = torch.sigmoid(logits.float()).clamp(self.eps, 1.0 - self.eps)
        target_heatmap = target_heatmap.to(device=logits.device, dtype=torch.float32)
        num_centers = num_centers.to(device=logits.device)

        if valid_mask is None:
            valid_mask = torch.ones_like(target_heatmap, dtype=torch.bool)
        else:
            if valid_mask.shape != logits.shape:
                raise ValueError("valid_mask must match logits")
            valid_mask = valid_mask.to(device=logits.device, dtype=torch.bool)

        positive_mask = target_heatmap.eq(1.0) & valid_mask
        negative_mask = target_heatmap.lt(1.0) & valid_mask

        positive_cost = (
            -torch.log(prediction)
            * (1.0 - prediction).pow(self.positive_alpha)
        )
        negative_cost = (
            -torch.log(1.0 - prediction)
            * prediction.pow(self.negative_alpha)
            * (1.0 - target_heatmap).pow(self.beta)
        )

        batch_losses = []
        batch_positive_losses, batch_negative_losses = [], []
        for batch_index in range(logits.shape[0]):
            positive_sum = positive_cost[batch_index][positive_mask[batch_index]].sum()
            negative_sum = negative_cost[batch_index][negative_mask[batch_index]].sum()
            count = int(num_centers[batch_index].item())
            if count > 0:
                sample_loss = (positive_sum + negative_sum) / float(count)
                pos_sample_loss = positive_sum / float(count)
                neg_sample_loss = negative_sum / float(count)
            else:
                # A no-lesion sample must still suppress false positive peaks.
                sample_loss = negative_sum
                pos_sample_loss = positive_sum
                neg_sample_loss = negative_sum

            batch_losses.append(sample_loss)
            batch_positive_losses.append(pos_sample_loss)
            batch_negative_losses.append(neg_sample_loss)

        self.last_positive_loss = torch.stack(batch_positive_losses).mean()
        self.last_negative_loss = torch.stack(batch_negative_losses).mean()

        return torch.stack(batch_losses).mean()
