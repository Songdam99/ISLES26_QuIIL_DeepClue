import numpy as np
import torch
import torch.nn as nn

from scipy.ndimage import (
    center_of_mass,
    distance_transform_edt,
    find_objects,
    generate_binary_structure,
    label as ndi_label,
)


class InstanceBalancedInternalMapLoss(nn.Module):
    """
    Instance-balanced modified focal loss using internal distance maps.

    Optimization:
        - EDT is computed only inside each instance bounding box.
        - Voxel-wise focal loss is computed once over the entire tensor.
        - Instance-wise aggregation uses scatter_add instead of Python loops.
    """

    def __init__(
        self,
        alpha: float = 2.0,
        beta: float = 4.0,
        gamma: float = 1.0,
        background_weight: float = 1.0,
        connectivity: int = 1,
        eps: float = 1e-6,
        single_peak: bool = True,
        plateau_value: float = 0.999,
    ):
        super().__init__()

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.background_weight = background_weight
        self.connectivity = connectivity
        self.eps = eps
        self.single_peak = single_peak
        self.plateau_value = plateau_value

    def _make_one_internal_map(
        self,
        gt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int, bool]:
        """
        Generate an internal distance map for one image.

        EDT is evaluated only in the local bounding box of each instance.
        """
        structure = generate_binary_structure(
            rank=gt.ndim,
            connectivity=self.connectivity,
        )

        instance_map, number_of_instances = ndi_label(
            gt,
            structure=structure,
        )

        instance_map = instance_map.astype(
            np.int64,
            copy=False,
        )

        distance_map = np.zeros_like(
            gt,
            dtype=np.float32,
        )

        spatial_shape = gt.shape

        # find_objects returns one bounding box per connected component.
        instance_bounding_boxes = find_objects(instance_map)

        for instance_id, bounding_box in enumerate(
            instance_bounding_boxes,
            start=1,
        ):
            if bounding_box is None:
                continue

            # Add a one-voxel background margin when possible.
            # This preserves the EDT result near the instance boundary.
            expanded_box = tuple(
                slice(
                    max(0, axis_slice.start - 1),
                    min(
                        spatial_shape[axis],
                        axis_slice.stop + 1,
                    ),
                )
                for axis, axis_slice in enumerate(bounding_box)
            )

            local_instance_map = instance_map[expanded_box]
            local_instance_mask = (
                local_instance_map == instance_id
            )

            # EDT is calculated only inside this small local region.
            local_distance = distance_transform_edt(
                local_instance_mask
            ).astype(np.float32)

            instance_distances = local_distance[
                local_instance_mask
            ]

            if instance_distances.size == 0:
                continue

            maximum_distance = float(
                instance_distances.max()
            )

            if maximum_distance <= 0:
                continue

            normalized_distance = (
                local_distance / maximum_distance
            ) ** self.gamma

            if self.single_peak:
                maximum_mask = (
                    local_instance_mask
                    & np.isclose(
                        local_distance,
                        maximum_distance,
                    )
                )

                maximum_coordinates = np.argwhere(
                    maximum_mask
                )

                # Equivalent to:
                # np.argwhere(instance_mask).mean(axis=0)
                # but without allocating every instance coordinate.
                centroid = np.asarray(
                    center_of_mass(local_instance_mask),
                    dtype=np.float64,
                )

                squared_distances = np.sum(
                    (
                        maximum_coordinates
                        - centroid[None]
                    ) ** 2,
                    axis=1,
                )

                selected_center = maximum_coordinates[
                    np.argmin(squared_distances)
                ]

                normalized_distance[maximum_mask] = (
                    self.plateau_value
                )

                normalized_distance[
                    tuple(selected_center)
                ] = 1.0

            # distance_map[expanded_box] is a view.
            local_output = distance_map[expanded_box]
            local_output[local_instance_mask] = (
                normalized_distance[local_instance_mask]
            )

        has_background = not bool(gt.all())

        return (
            distance_map,
            instance_map,
            int(number_of_instances),
            has_background,
        )

    @torch.no_grad()
    def _make_internal_maps(
        self,
        target: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        list[int],
        list[bool],
    ]:
        device = target.device

        # One GPU-to-CPU transfer for the entire batch.
        target_numpy = (
            target[:, 0]
            .detach()
            .to(device="cpu", dtype=torch.bool)
            .numpy()
        )

        distance_maps = []
        instance_maps = []
        instance_counts = []
        background_flags = []

        for gt in target_numpy:
            (
                distance_map,
                instance_map,
                number_of_instances,
                has_background,
            ) = self._make_one_internal_map(gt)

            distance_maps.append(distance_map)
            instance_maps.append(instance_map)
            instance_counts.append(number_of_instances)
            background_flags.append(has_background)

        distance_maps = torch.from_numpy(
            np.stack(distance_maps, axis=0)
        ).unsqueeze(1)

        instance_maps = torch.from_numpy(
            np.stack(instance_maps, axis=0)
        ).unsqueeze(1)

        return (
            distance_maps.to(
                device=device,
                dtype=torch.float32,
            ),
            instance_maps.to(
                device=device,
                dtype=torch.long,
            ),
            instance_counts,
            background_flags,
        )

    def _modified_focal_voxel_loss(
        self,
        prediction: torch.Tensor,
        heatmap: torch.Tensor,
    ) -> torch.Tensor:
            """
            Vectorized modified focal loss.

            Positive, Y = 1:
                -(1-P)^alpha log(P)

            Negative, Y < 1:
                -(1-Y)^beta P^alpha log(1-P)
            """
        prediction = prediction.clamp(
            min=self.eps,
            max=1.0 - self.eps,
        )

        positive_loss = (
            -((1.0 - prediction) ** self.alpha)
            * torch.log(prediction)
        )

        negative_loss = (
            -((1.0 - heatmap) ** self.beta)
            * (prediction ** self.alpha)
            * torch.log1p(-prediction)
        )

        return torch.where(
            heatmap == 1.0,
            positive_loss,
            negative_loss,
        )

    def _instance_balanced_reduce(
        self,
        voxel_loss: torch.Tensor,
        instance_map: torch.Tensor,
        instance_counts: list[int],
        background_flags: list[bool],
    ) -> torch.Tensor:
        """
        Reduce voxel losses into:
            - one vote for each foreground instance
            - one vote for the complete background

        The loop is only over batch elements, not instances.
        """
        batch_losses = []

        for batch_index, number_of_instances in enumerate(
            instance_counts
        ):
            flat_loss = voxel_loss[
                batch_index, 0
            ].reshape(-1)

            flat_instance_map = instance_map[
                batch_index, 0
            ].reshape(-1)

            number_of_regions = number_of_instances + 1

            # Sum voxel losses for labels 0, 1, ..., K.
            region_loss_sums = torch.zeros(
                number_of_regions,
                device=flat_loss.device,
                dtype=flat_loss.dtype,
            )

            region_loss_sums.scatter_add_(
                dim=0,
                index=flat_instance_map,
                src=flat_loss,
            )

            # Number of voxels belonging to each region.
            region_voxel_counts = torch.bincount(
                flat_instance_map,
                minlength=number_of_regions,
            ).to(dtype=flat_loss.dtype)

            region_mean_losses = (
                region_loss_sums
                / region_voxel_counts.clamp_min(1.0)
            )

            # Labels 1...K are foreground instances.
            numerator = region_mean_losses[
                1:number_of_instances + 1
            ].sum()

            denominator = float(number_of_instances)

            # Label 0 is the complete background.
            if (
                background_flags[batch_index]
                and self.background_weight > 0
            ):
                numerator = (
                    numerator
                    + self.background_weight
                    * region_mean_losses[0]
                )

                denominator += self.background_weight

            if denominator > 0:
                image_loss = numerator / denominator
            else:
                image_loss = flat_loss.sum() * 0.0

            batch_losses.append(image_loss)

        return torch.stack(batch_losses).mean()

    def forward(
        self,
        net_output: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        if net_output.ndim < 4:
            raise ValueError(
                "net_output must be [B,1,H,W] or [B,1,D,H,W]."
            )

        if net_output.shape[1] != 1:
            raise ValueError(
                "The detection head must output one channel. "
                f"Received {net_output.shape[1]} channels."
            )

        if target.ndim == net_output.ndim - 1:
            target = target.unsqueeze(1)

        if target.shape != net_output.shape:
            raise ValueError(
                "net_output and target must have identical shapes. "
                f"Got {net_output.shape} and {target.shape}."
            )

        # FP32 calculation under AMP.
        prediction = torch.sigmoid(net_output.float())

        (
            internal_map,
            instance_map,
            instance_counts,
            background_flags,
        ) = self._make_internal_maps(target > 0)

        # Calculate the voxel loss once for the entire batch.
        voxel_loss = self._modified_focal_voxel_loss(
            prediction=prediction,
            heatmap=internal_map,
        )

        return self._instance_balanced_reduce(
            voxel_loss=voxel_loss,
            instance_map=instance_map,
            instance_counts=instance_counts,
            background_flags=background_flags,
        )