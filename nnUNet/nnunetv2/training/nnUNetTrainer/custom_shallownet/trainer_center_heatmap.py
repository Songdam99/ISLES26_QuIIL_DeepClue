from __future__ import annotations

import pydoc
from typing import List, Type

import numpy as np
import torch
import torch.nn.functional as F
from torch import autocast, distributed as dist, nn

from nnunetv2.model_architecture.custom_shallownet.center_heatmap_heads import (
    PlainConvUNetWithFinalCenterHeatmapHead,
    PlainConvUNetWithShallowCenterHeatmapHead,
)
from nnunetv2.training.loss.center_heatmap import (
    CenterNetFocalLoss,
    build_center_heatmap_3d,
)
from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
from nnunetv2.training.nnUNetTrainer.custom_shallownet.trainer import (
    nnUNetTrainerwShallowCEnFT,
)
from nnunetv2.utilities.collate_outputs import collate_outputs
from nnunetv2.utilities.helpers import dummy_context
from nnunetv2.utilities.isles_eval_utils import compute_dice_f1_instance_difference
from nnunetv2.utilities.plans_handling.plans_handler import (
    ConfigurationManager,
    PlansManager,
)


class _CenterHeatmapTrainerBase(nnUNetTrainerwShallowCEnFT):
    """Shared training logic; concrete classes differ only in head location."""

    network_class: Type[nn.Module]
    center_head_source: str
    shallow_branch_weight = 0.1
    deep_supervision_weight = 0.3

    def _get_center_heatmap_config(self) -> dict:
        config = self.configuration_manager.loss_shallow.get("center_heatmap")
        if config is None:
            raise KeyError(
                "3d_fullres.loss_shallow.center_heatmap is required in the plans file"
            )
        configured_source = config.get("apply_to")
        if configured_source != self.center_head_source:
            raise ValueError(
                f"trainer expects apply_to={self.center_head_source!r}, "
                f"but plans contain {configured_source!r}"
            )
        return config

    @classmethod
    def build_network_architecture(
        cls,
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        architecture_kwargs = dict(**configuration_manager.network_arch_init_kwargs)
        for key in configuration_manager.network_arch_init_kwargs_req_import:
            if architecture_kwargs[key] is not None:
                architecture_kwargs[key] = pydoc.locate(architecture_kwargs[key])

        architecture_kwargs["deep_supervision"] = enable_deep_supervision
        architecture_kwargs["n_shared_encoder"] = 3

        center_config = configuration_manager.loss_shallow.get("center_heatmap")
        if center_config is None:
            raise KeyError(
                "3d_fullres.loss_shallow.center_heatmap is required in the plans file"
            )
        if center_config.get("apply_to") != cls.center_head_source:
            raise ValueError(
                f"{cls.__name__} requires apply_to={cls.center_head_source!r}"
            )

        network = cls.network_class(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            center_head_hidden_channels=int(center_config.get("hidden_channels", 16)),
            center_head_bias_init=float(center_config.get("bias_init", -4.6)),
            **architecture_kwargs,
        )
        if hasattr(network, "initialize"):
            network.apply(network.initialize)
        network.reset_center_heatmap_bias()
        return network

    def _build_loss(self):
        segmentation_loss = super()._build_loss()
        self.center_heatmap_config = self._get_center_heatmap_config()
        self.center_heatmap_weight = float(
            self.center_heatmap_config.get("lambda", 0.1)
        )
        self.center_heatmap_loss = CenterNetFocalLoss(
            alpha=float(self.center_heatmap_config.get("focal_alpha", 2.0)),
            beta=float(self.center_heatmap_config.get("focal_beta", 4.0)),
            eps=float(self.center_heatmap_config.get("eps", 1e-4)),
        )
        return segmentation_loss

    def _make_center_target(self, full_resolution_target: torch.Tensor):
        if len(self.configuration_manager.spacing) != 3:
            raise RuntimeError("center heatmap training is implemented for 3D only")
        config = self.center_heatmap_config
        return build_center_heatmap_3d(
            full_resolution_target,
            spacing=self.configuration_manager.spacing,
            sigma_mode=config.get("sigma_mode", "equivalent_sphere"),
            sigma_min_vox=float(config.get("sigma_min_vox", 1.0)),
            sigma_max_vox=float(config.get("sigma_max_vox", 8.0)),
            sigma_divisor=float(config.get("sigma_divisor", 3.0)),
            truncate=float(config.get("truncate", 3.0)),
            connectivity=int(config.get("connectivity", 1)),
            ignore_label=self.label_manager.ignore_label,
        )

    def _move_target_to_device(self, target):
        if isinstance(target, list):
            return [item.to(self.device, non_blocking=True) for item in target]
        return target.to(self.device, non_blocking=True)

    def _compute_losses(self, output: dict, target, center_target):
        full_resolution_target = target[0] if isinstance(target, list) else target
        loss_final_seg = self.loss(output["final_output"], full_resolution_target)
        loss_deep = self.loss_deep(output["deep_decoder_outputs"], target)
        loss_shallow_seg = self.loss_shallow(
            output["shallow_decoder_outputs"][0],
            full_resolution_target,
        )
        loss_center = self.center_heatmap_loss(
            output["center_heatmap_logits"],
            center_target.heatmap,
            center_target.num_centers,
            center_target.valid_mask,
        )

        # Keep detection inside the branch it supervises. With lambda=0.1,
        # shallow detection has an effective total-loss weight of 0.01
        # (0.1 branch weight x 0.1 detection weight). Final remains 0.1.
        if self.center_head_source == "shallow":
            loss_shallow = (
                loss_shallow_seg + self.center_heatmap_weight * loss_center
            )
            loss_final = loss_final_seg
        elif self.center_head_source == "final":
            loss_final = loss_final_seg + self.center_heatmap_weight * loss_center
            loss_shallow = loss_shallow_seg
        else:
            raise RuntimeError(
                f"unsupported center_head_source={self.center_head_source!r}"
            )

        loss_total = (
            loss_final
            + self.deep_supervision_weight * loss_deep
            + self.shallow_branch_weight * loss_shallow
        )
        return loss_total, loss_final, loss_deep, loss_shallow, loss_center

    def _should_log_center_heatmap_gradients(self) -> bool:
        interval = int(self.center_heatmap_config.get("gradient_log_interval", 10))
        return interval > 0 and (self.current_epoch + 1) % interval == 0

    def _detection_diagnostics_enabled(self) -> bool:
        """Keep optional diagnostics off unless explicitly enabled in plans."""
        return bool(
            self.center_heatmap_config.get("detection_diagnostics_enabled", False)
        )

    def _should_log_detection_head_gradients(self) -> bool:
        return (
            self._detection_diagnostics_enabled()
            and self._should_log_center_heatmap_gradients()
        )

    def _detection_head_parameters(self) -> list[torch.Tensor]:
        network = self.network.module if hasattr(self.network, "module") else self.network
        return [
            parameter
            for parameter in network.center_heatmap_head.parameters()
            if parameter.requires_grad
        ]

    @staticmethod
    def _gradient_l2(
        loss_term: torch.Tensor,
        parameters: list[torch.Tensor],
    ) -> torch.Tensor:
        gradients = torch.autograd.grad(
            loss_term,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        squared_norm = loss_term.new_zeros((), dtype=torch.float32)
        for gradient in gradients:
            if gradient is not None:
                squared_norm = squared_norm + gradient.detach().float().square().sum()
        return squared_norm.sqrt()

    def _compute_detection_head_gradient_logs(self) -> dict[str, torch.Tensor]:
        parameters = self._detection_head_parameters()
        effective_weight = self.center_heatmap_weight
        if self.center_head_source == "shallow":
            effective_weight *= self.shallow_branch_weight
        return {
            "detection_head_pos_grad_l2": self._gradient_l2(
                effective_weight * self.center_heatmap_loss.last_positive_loss,
                parameters,
            ),
            "detection_head_neg_grad_l2": self._gradient_l2(
                effective_weight * self.center_heatmap_loss.last_negative_loss,
                parameters,
            ),
        }

    def _detection_counts(
        self,
        center_heatmap_logits: torch.Tensor,
        target_heatmap: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[int, int, int]:
        """Match predicted and target local maxima and return TP, FP and FN."""
        threshold = float(
            self.center_heatmap_config.get("detection_metric_threshold", 0.5)
        )
        kernel_size = int(
            self.center_heatmap_config.get("detection_peak_kernel_size", 3)
        )
        match_radius_mm = float(
            self.center_heatmap_config.get("detection_match_radius_mm", 5.0)
        )
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("detection_peak_kernel_size must be a positive odd integer")
        if match_radius_mm < 0:
            raise ValueError("detection_match_radius_mm must be non-negative")

        probability = torch.sigmoid(center_heatmap_logits.float())
        pooled = F.max_pool3d(
            probability,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
        )
        predicted_peaks = (
            (probability >= threshold)
            & probability.eq(pooled)
            & valid_mask.bool()
        )
        target_peaks = target_heatmap.eq(1.0) & valid_mask.bool()
        spacing = torch.as_tensor(
            self.configuration_manager.spacing,
            device=center_heatmap_logits.device,
            dtype=torch.float32,
        )

        true_positives = false_positives = false_negatives = 0
        for batch_index in range(center_heatmap_logits.shape[0]):
            predicted = predicted_peaks[batch_index, 0].nonzero().float()
            target = target_peaks[batch_index, 0].nonzero().float()
            if predicted.numel() == 0:
                false_negatives += int(target.shape[0])
                continue
            if target.numel() == 0:
                false_positives += int(predicted.shape[0])
                continue

            distances = torch.cdist(predicted * spacing, target * spacing)
            matched_predicted: set[int] = set()
            matched_target: set[int] = set()
            while torch.isfinite(distances).any():
                flat_index = int(distances.argmin().item())
                pred_index = flat_index // distances.shape[1]
                target_index = flat_index % distances.shape[1]
                if float(distances[pred_index, target_index]) > match_radius_mm:
                    break
                matched_predicted.add(pred_index)
                matched_target.add(target_index)
                distances[pred_index, :] = torch.inf
                distances[:, target_index] = torch.inf
            true_positives += len(matched_predicted)
            false_positives += int(predicted.shape[0]) - len(matched_predicted)
            false_negatives += int(target.shape[0]) - len(matched_target)
        return true_positives, false_positives, false_negatives

    def _compute_center_heatmap_gradient_logs(
        self,
        center_heatmap_logits: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        gradient_logs = {}
        loss_terms = (
            ("pos", self.center_heatmap_loss.last_positive_loss),
            ("neg", self.center_heatmap_loss.last_negative_loss),
        )
        for name, loss_term in loss_terms:
            if loss_term is None:
                continue
            gradient = torch.autograd.grad(
                loss_term,
                center_heatmap_logits,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if gradient is None:
                gradient = torch.zeros_like(center_heatmap_logits)
            gradient = gradient.detach().float()
            gradient_logs[f"loss_center_heatmap_{name}_grad_l2"] = (
                torch.linalg.vector_norm(gradient)
            )
            gradient_logs[f"loss_center_heatmap_{name}_grad_abs_mean"] = (
                gradient.abs().mean()
            )
        return gradient_logs

    def train_step(self, batch: dict) -> dict:
        data = batch["data"]
        target = batch["target"]
        full_resolution_target_cpu = target[0] if isinstance(target, list) else target
        center_target = self._make_center_target(full_resolution_target_cpu)

        data = data.to(self.device, non_blocking=True)
        target = self._move_target_to_device(target)
        center_target = type(center_target)(
            heatmap=center_target.heatmap.to(self.device, non_blocking=True),
            num_centers=center_target.num_centers.to(self.device, non_blocking=True),
            valid_mask=center_target.valid_mask.to(self.device, non_blocking=True),
        )

        self.optimizer.zero_grad(set_to_none=True)
        with (
            autocast(self.device.type, enabled=True)
            if self.device.type == "cuda"
            else dummy_context()
        ):
            output = self.network(data)
            losses = self._compute_losses(output, target, center_target)
            loss_total, loss_final, loss_deep, loss_shallow, loss_center = losses
            center_gradient_logs = {}
            if self._should_log_center_heatmap_gradients():
                center_gradient_logs = self._compute_center_heatmap_gradient_logs(
                    output["center_heatmap_logits"]
                )
            detection_head_gradient_logs = {}
            if self._should_log_detection_head_gradients():
                detection_head_gradient_logs = (
                    self._compute_detection_head_gradient_logs()
                )

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss_total).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        step_output = {
            "loss": loss_total.detach().cpu().numpy(),
            "loss_final": loss_final.detach().cpu().numpy(),
            "loss_deep": loss_deep.detach().cpu().numpy(),
            "loss_shallow": loss_shallow.detach().cpu().numpy(),
            "loss_center_heatmap": loss_center.detach().cpu().numpy(),
            "loss_center_heatmap_pos": self.center_heatmap_loss.last_positive_loss.detach().cpu().numpy(),
            "loss_center_heatmap_neg": self.center_heatmap_loss.last_negative_loss.detach().cpu().numpy(),
        }
        step_output.update(
            {
                key: value.detach().cpu().numpy()
                for key, value in center_gradient_logs.items()
            }
        )
        step_output.update(
            {
                key: value.detach().cpu().numpy()
                for key, value in detection_head_gradient_logs.items()
            }
        )
        if self._should_log_detection_head_gradients():
            step_output["detection_head_has_positive"] = bool(
                center_target.num_centers.sum().item() > 0
            )
        return step_output

    def validation_step(self, batch: dict) -> dict:
        data = batch["data"]
        target = batch["target"]
        full_resolution_target_cpu = target[0] if isinstance(target, list) else target
        center_target = self._make_center_target(full_resolution_target_cpu)

        data = data.to(self.device, non_blocking=True)
        target = self._move_target_to_device(target)
        center_target = type(center_target)(
            heatmap=center_target.heatmap.to(self.device, non_blocking=True),
            num_centers=center_target.num_centers.to(self.device, non_blocking=True),
            valid_mask=center_target.valid_mask.to(self.device, non_blocking=True),
        )

        with (
            autocast(self.device.type, enabled=True)
            if self.device.type == "cuda"
            else dummy_context()
        ):
            network_output = self.network(data)
            losses = self._compute_losses(network_output, target, center_target)
            loss_total, loss_final, loss_deep, loss_shallow, loss_center = losses

        segmentation_logits = network_output["final_output"]
        full_resolution_target = target[0] if isinstance(target, list) else target
        axes = [0] + list(range(2, segmentation_logits.ndim))

        if self.label_manager.has_regions:
            predicted_onehot = (torch.sigmoid(segmentation_logits) > 0.5).long()
        else:
            predicted_segmentation = segmentation_logits.argmax(1)[:, None]
            predicted_onehot = torch.zeros(
                segmentation_logits.shape,
                device=segmentation_logits.device,
                dtype=torch.float16,
            )
            predicted_onehot.scatter_(1, predicted_segmentation, 1)

        if self.label_manager.has_ignore_label:
            if not self.label_manager.has_regions:
                mask = (full_resolution_target != self.label_manager.ignore_label).float()
                full_resolution_target = full_resolution_target.clone()
                full_resolution_target[
                    full_resolution_target == self.label_manager.ignore_label
                ] = 0
            else:
                if full_resolution_target.dtype == torch.bool:
                    mask = ~full_resolution_target[:, -1:]
                else:
                    mask = 1 - full_resolution_target[:, -1:]
                full_resolution_target = full_resolution_target[:, :-1]
        else:
            mask = None

        tp, fp, fn, _ = get_tp_fp_fn_tn(
            predicted_onehot,
            full_resolution_target,
            axes=axes,
            mask=mask,
        )
        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()

        batch_f1, batch_lcd = [], []
        prediction_numpy = predicted_onehot.detach().cpu().numpy()
        target_numpy = full_resolution_target.detach().cpu().numpy()
        for batch_index in range(prediction_numpy.shape[0]):
            f1, lcd, _ = compute_dice_f1_instance_difference(
                target_numpy[batch_index, 0],
                prediction_numpy[batch_index, 1],
            )
            batch_f1.append(f1)
            batch_lcd.append(lcd)

        detection_counts = None
        if self._detection_diagnostics_enabled():
            detection_counts = self._detection_counts(
                network_output["center_heatmap_logits"],
                center_target.heatmap,
                center_target.valid_mask,
            )

        if not self.label_manager.has_regions:
            tp_hard = tp_hard[1:]
            fp_hard = fp_hard[1:]
            fn_hard = fn_hard[1:]

        step_output = {
            "loss": loss_total.detach().cpu().numpy(),
            "tp_hard": tp_hard,
            "fp_hard": fp_hard,
            "fn_hard": fn_hard,
            "loss_deep": loss_deep.detach().cpu().numpy(),
            "loss_shallow": loss_shallow.detach().cpu().numpy(),
            "loss_final": loss_final.detach().cpu().numpy(),
            "loss_center_heatmap": loss_center.detach().cpu().numpy(),
            "loss_center_heatmap_pos": self.center_heatmap_loss.last_positive_loss.detach().cpu().numpy(),
            "loss_center_heatmap_neg": self.center_heatmap_loss.last_negative_loss.detach().cpu().numpy(),
            "f1": batch_f1,
            "absolute_instance_count_difference": batch_lcd,
        }
        if detection_counts is not None:
            step_output.update(
                {
                    "detection_tp": detection_counts[0],
                    "detection_fp": detection_counts[1],
                    "detection_fn": detection_counts[2],
                }
            )
        return step_output

    def _mean_across_workers(self, values) -> float:
        values = np.asarray(values).reshape(-1)
        if not self.is_ddp:
            return float(values.mean())
        gathered = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, values)
        return float(
            np.concatenate([np.asarray(item).reshape(-1) for item in gathered]).mean()
        )

    def _mean_optional_across_workers(self, values) -> float:
        """Mean values that may be empty on some or all DDP workers."""
        values = np.asarray(values).reshape(-1)
        if self.is_ddp:
            gathered = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(gathered, values)
            values = np.concatenate(
                [np.asarray(item).reshape(-1) for item in gathered]
            )
        return float(values.mean()) if values.size else float("nan")

    def _log_detection_head_gradient_epoch(self, train_outputs: List[dict]) -> None:
        if not self._should_log_detection_head_gradients():
            return
        positive_outputs = [
            output
            for output in train_outputs
            if output["detection_head_has_positive"]
        ]
        pos_norm = self._mean_optional_across_workers(
            [output["detection_head_pos_grad_l2"] for output in positive_outputs]
        )
        neg_norm = self._mean_optional_across_workers(
            [output["detection_head_neg_grad_l2"] for output in positive_outputs]
        )
        ratio = (
            pos_norm / max(neg_norm, np.finfo(np.float32).eps)
            if np.isfinite(pos_norm) and np.isfinite(neg_norm)
            else float("nan")
        )
        self.logger.log(
            "train_detection_head_pos_grad_l2", pos_norm, self.current_epoch
        )
        self.logger.log(
            "train_detection_head_neg_grad_l2", neg_norm, self.current_epoch
        )
        self.logger.log(
            "train_detection_head_pos_neg_grad_ratio", ratio, self.current_epoch
        )

    def _log_detection_validation_epoch(self, outputs: dict) -> None:
        if not self._detection_diagnostics_enabled():
            return
        tp = int(np.asarray(outputs["detection_tp"]).sum())
        fp = int(np.asarray(outputs["detection_fp"]).sum())
        fn = int(np.asarray(outputs["detection_fn"]).sum())
        if self.is_ddp:
            counts = torch.tensor([tp, fp, fn], device=self.device)
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            tp, fp, fn = (int(value) for value in counts.tolist())
        precision = tp / (tp + fp) if tp + fp else float(tp + fn == 0)
        recall = tp / (tp + fn) if tp + fn else 1.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        self.logger.log("val_detection_precision", precision, self.current_epoch)
        self.logger.log("val_detection_recall", recall, self.current_epoch)
        self.logger.log("val_detection_f1", f1, self.current_epoch)

    def on_train_epoch_end(self, train_outputs: List[dict]):
        super().on_train_epoch_end(train_outputs)
        outputs = collate_outputs(train_outputs)
        loss_center = self._mean_across_workers(outputs["loss_center_heatmap"])
        loss_center_pos = self._mean_across_workers(outputs["loss_center_heatmap_pos"])
        loss_center_neg = self._mean_across_workers(outputs["loss_center_heatmap_neg"])
        self.logger.log("train_losses_center_heatmap", loss_center, self.current_epoch)
        self.logger.log(
            "train_losses_center_heatmap_pos", loss_center_pos, self.current_epoch
        )
        self.logger.log(
            "train_losses_center_heatmap_neg", loss_center_neg, self.current_epoch
        )
        if self._should_log_center_heatmap_gradients():
            gradient_keys = (
                "pos_grad_l2",
                "neg_grad_l2",
                "pos_grad_abs_mean",
                "neg_grad_abs_mean",
            )
            for suffix in gradient_keys:
                value = self._mean_across_workers(
                    outputs[f"loss_center_heatmap_{suffix}"]
                )
                self.logger.log(
                    f"train_loss_center_heatmap_{suffix}",
                    value,
                    self.current_epoch,
                )

        self._log_detection_head_gradient_epoch(train_outputs)

    def on_validation_epoch_end(self, val_outputs: List[dict]):
        super().on_validation_epoch_end(val_outputs)
        outputs = collate_outputs(val_outputs)
        loss_center = self._mean_across_workers(outputs["loss_center_heatmap"])
        loss_center_pos = self._mean_across_workers(
            outputs["loss_center_heatmap_pos"]
        )
        loss_center_neg = self._mean_across_workers(
            outputs["loss_center_heatmap_neg"]
        )
        self.logger.log("val_loss_center_heatmap", loss_center, self.current_epoch)
        self.logger.log(
            "val_loss_center_heatmap_pos", loss_center_pos, self.current_epoch
        )
        self.logger.log(
            "val_loss_center_heatmap_neg", loss_center_neg, self.current_epoch
        )

        self._log_detection_validation_epoch(outputs)

    def on_epoch_end(self):
        self.print_to_log_file(
            "	- train_loss (center heatmap)",
            np.round(
                self.logger.get_value(
                    "train_losses_center_heatmap",
                    step=-1,
                ),
                decimals=4,
            ),
        )
        self.print_to_log_file(
            "	- val_loss (center heatmap)",
            np.round(
                self.logger.get_value(
                    "val_loss_center_heatmap",
                    step=-1,
                ),
                decimals=4,
            ),
        )
        self.print_to_log_file(
            "	- train_loss (center heatmap pos/neg)",
            np.round(
                self.logger.get_value(
                    "train_losses_center_heatmap_pos",
                    step=-1,
                ),
                decimals=4,
            ),
            np.round(
                self.logger.get_value(
                    "train_losses_center_heatmap_neg",
                    step=-1,
                ),
                decimals=4,
            ),
        )
        self.print_to_log_file(
            "	- val_loss (center heatmap pos/neg)",
            np.round(
                self.logger.get_value(
                    "val_loss_center_heatmap_pos",
                    step=-1,
                ),
                decimals=4,
            ),
            np.round(
                self.logger.get_value(
                    "val_loss_center_heatmap_neg",
                    step=-1,
                ),
                decimals=4,
            ),
        )
        if self._should_log_center_heatmap_gradients():
            self.print_to_log_file(
                "	- train_grad_l2 (center heatmap pos/neg)",
                np.round(
                    self.logger.get_value(
                        "train_loss_center_heatmap_pos_grad_l2",
                        step=-1,
                    ),
                    decimals=6,
                ),
                np.round(
                    self.logger.get_value(
                        "train_loss_center_heatmap_neg_grad_l2",
                        step=-1,
                    ),
                    decimals=6,
                ),
            )
            self.print_to_log_file(
                "	- train_grad_abs_mean (center heatmap pos/neg)",
                np.round(
                    self.logger.get_value(
                        "train_loss_center_heatmap_pos_grad_abs_mean",
                        step=-1,
                    ),
                    decimals=8,
                ),
                np.round(
                    self.logger.get_value(
                        "train_loss_center_heatmap_neg_grad_abs_mean",
                        step=-1,
                    ),
                    decimals=8,
                ),
            )
        super().on_epoch_end()


class nnUNetTrainerwShallowCEnFTCenterHeatmapShallow(_CenterHeatmapTrainerBase):
    network_class = PlainConvUNetWithShallowCenterHeatmapHead
    center_head_source = "shallow"


class nnUNetTrainerwShallowCEnFTCenterHeatmapShallow_1500EP(
    nnUNetTrainerwShallowCEnFTCenterHeatmapShallow
):
    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1500


class nnUNetTrainerwShallowCEnFTCenterHeatmapFinal(_CenterHeatmapTrainerBase):
    network_class = PlainConvUNetWithFinalCenterHeatmapHead
    center_head_source = "final"
