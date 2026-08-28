from __future__ import annotations

from typing import List, Tuple, Type, Union

import torch
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd

from nnunetv2.model_architecture.PlainConvUNetwShallow.base import PlainConvUNetwShallow


class CenterHeatmapHead(nn.Module):
    """Small head kept independent from every segmentation projection."""

    def __init__(
        self,
        conv_op: Type[_ConvNd],
        in_channels: int,
        hidden_channels: int = 16,
        bias_init: float = -4.6,
    ):
        super().__init__()
        if hidden_channels < 1:
            raise ValueError("hidden_channels must be positive")
        self.layers = nn.Sequential(
            conv_op(in_channels, hidden_channels, 3, 1, 1, bias=True),
            nn.ReLU(inplace=True),
            conv_op(hidden_channels, 1, 1, 1, 0, bias=True),
        )
        self.bias_init = float(bias_init)
        self.reset_output_bias()

    def reset_output_bias(self) -> None:
        nn.init.constant_(self.layers[-1].bias, self.bias_init)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class _PlainConvUNetWithCenterHeatmapHead(PlainConvUNetwShallow):
    center_head_source: str

    def __init__(
        self,
        n_shared_encoder: int,
        input_channels: int,
        n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: Type[_ConvNd],
        kernel_sizes: Union[int, List[int], Tuple[int, ...]],
        strides: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
        num_classes: int,
        n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
        conv_bias: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict | None = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict | None = None,
        nonlin: Union[None, Type[nn.Module]] = None,
        nonlin_kwargs: dict | None = None,
        deep_supervision: bool = False,
        nonlin_first: bool = False,
        center_head_hidden_channels: int = 16,
        center_head_bias_init: float = -4.6,
    ):
        super().__init__(
            n_shared_encoder,
            input_channels,
            n_stages,
            features_per_stage,
            conv_op,
            kernel_sizes,
            strides,
            n_conv_per_stage,
            num_classes,
            n_conv_per_stage_decoder,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            nonlin_kwargs,
            deep_supervision,
            nonlin_first,
        )
        feature_channels = int(self.encoder.output_channels[0])
        self.center_heatmap_head = CenterHeatmapHead(
            conv_op=conv_op,
            in_channels=feature_channels,
            hidden_channels=center_head_hidden_channels,
            bias_init=center_head_bias_init,
        )

    def reset_center_heatmap_bias(self) -> None:
        # network.apply(network.initialize) also visits this head, so the
        # CenterNet prior must be restored after global initialization.
        self.center_heatmap_head.reset_output_bias()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        skips = self.encoder(x)

        deep_decoder_outputs, deep_before_seg = self.decoder(skips)

        shallow_skips = self.shallow_enhanced_module(
            skips[: self.n_shared_encoder],
            skips[-1],
        )
        shallow_decoder_outputs, shallow_before_seg = self.shallow_decoder(shallow_skips)

        final_feature = torch.cat([deep_before_seg, shallow_before_seg], dim=1)
        final_feature = self.final_blocks(final_feature)
        final_output = self.final_seg_layer(final_feature)

        if self.center_head_source == "shallow":
            center_feature = shallow_before_seg
        elif self.center_head_source == "final":
            center_feature = final_feature
        else:
            raise RuntimeError(f"unsupported center_head_source={self.center_head_source!r}")

        center_heatmap_logits = self.center_heatmap_head(center_feature)
        return {
            "final_output": final_output,
            "center_heatmap_logits": center_heatmap_logits,
            "shallow_decoder_outputs": shallow_decoder_outputs,
            "deep_decoder_outputs": deep_decoder_outputs,
        }


class PlainConvUNetWithShallowCenterHeatmapHead(_PlainConvUNetWithCenterHeatmapHead):
    """Predict centers from the full-resolution shallow decoder feature."""

    center_head_source = "shallow"


class PlainConvUNetWithFinalCenterHeatmapHead(_PlainConvUNetWithCenterHeatmapHead):
    """Predict centers from the fused feature immediately before final segmentation."""

    center_head_source = "final"
