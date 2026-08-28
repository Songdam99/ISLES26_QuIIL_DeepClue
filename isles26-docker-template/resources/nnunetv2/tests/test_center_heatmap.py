import numpy as np
import pytest
import torch
from torch import nn

from nnunetv2.model_architecture.PlainConvUNetwShallow.center_heatmap_heads import (
    PlainConvUNetWithFinalCenterHeatmapHead,
    PlainConvUNetWithShallowCenterHeatmapHead,
)
from nnunetv2.training.loss.center_heatmap import (
    CenterNetFocalLoss,
    build_center_heatmap_3d,
)


def test_adaptive_gaussian_has_one_positive_per_instance_and_scales_with_size():
    target = torch.zeros((2, 1, 32, 32, 32), dtype=torch.int16)
    target[0, 0, 4:6, 4:6, 4:6] = 1
    target[1, 0, 8:20, 8:20, 8:20] = 1

    result = build_center_heatmap_3d(
        target,
        spacing=(0.75, 0.75, 0.75),
        sigma_min_vox=1.0,
        sigma_max_vox=8.0,
    )

    assert result.num_centers.tolist() == [1, 1]
    assert torch.count_nonzero(result.heatmap[0] == 1).item() == 1
    assert torch.count_nonzero(result.heatmap[1] == 1).item() == 1
    assert torch.count_nonzero(result.heatmap[1] > 0.1) > torch.count_nonzero(
        result.heatmap[0] > 0.1
    )
    assert result.heatmap.min() >= 0
    assert result.heatmap.max() <= 1


def test_overlapping_gaussians_use_max_and_keep_two_centers():
    target = torch.zeros((1, 1, 24, 24, 24), dtype=torch.int16)
    target[0, 0, 8:10, 8:10, 8:10] = 1
    target[0, 0, 8:10, 8:10, 11:13] = 1

    result = build_center_heatmap_3d(
        target,
        spacing=(1.0, 1.0, 1.0),
        sigma_min_vox=2.0,
        sigma_max_vox=2.0,
    )

    assert result.num_centers.item() == 2
    assert torch.count_nonzero(result.heatmap == 1).item() == 2
    assert result.heatmap.max().item() == pytest.approx(1.0)


def test_no_lesion_target_and_loss_are_finite():
    target = torch.zeros((1, 1, 12, 12, 12), dtype=torch.int16)
    center_target = build_center_heatmap_3d(target, spacing=(1.0, 1.0, 1.0))
    logits = torch.full(center_target.heatmap.shape, -4.6, requires_grad=True)

    loss = CenterNetFocalLoss()(logits, center_target.heatmap, center_target.num_centers)
    loss.backward()

    assert center_target.num_centers.item() == 0
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


def test_near_center_false_peak_is_penalized_less_than_far_false_peak():
    target = torch.zeros((1, 1, 17, 17, 17), dtype=torch.int16)
    target[0, 0, 8, 8, 8] = 1
    center_target = build_center_heatmap_3d(
        target,
        spacing=(1.0, 1.0, 1.0),
        sigma_min_vox=2.0,
        sigma_max_vox=2.0,
    )
    loss_fn = CenterNetFocalLoss(alpha=2.0, beta=4.0)

    near_logits = torch.full(center_target.heatmap.shape, -4.6)
    far_logits = near_logits.clone()
    near_logits[0, 0, 8, 8, 8] = 4.6
    far_logits[0, 0, 8, 8, 8] = 4.6
    near_logits[0, 0, 8, 8, 9] = 4.6
    far_logits[0, 0, 1, 1, 1] = 4.6

    near_loss = loss_fn(near_logits, center_target.heatmap, center_target.num_centers)
    far_loss = loss_fn(far_logits, center_target.heatmap, center_target.num_centers)

    assert near_loss < far_loss


def _make_network(network_class):
    return network_class(
        n_shared_encoder=3,
        input_channels=1,
        n_stages=4,
        features_per_stage=(8, 16, 32, 64),
        conv_op=nn.Conv3d,
        kernel_sizes=((3, 3, 3),) * 4,
        strides=((1, 1, 1), (2, 2, 2), (2, 2, 2), (2, 2, 2)),
        n_conv_per_stage=(1, 1, 1, 1),
        num_classes=2,
        n_conv_per_stage_decoder=(1, 1, 1),
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=True,
        center_head_hidden_channels=4,
        center_head_bias_init=-4.6,
    )


@pytest.mark.parametrize(
    "network_class",
    [
        PlainConvUNetWithShallowCenterHeatmapHead,
        PlainConvUNetWithFinalCenterHeatmapHead,
    ],
)
def test_network_outputs_are_separate_and_full_resolution(network_class):
    model = _make_network(network_class)
    output = model(torch.randn((1, 1, 16, 16, 16)))

    assert output["final_output"].shape == (1, 2, 16, 16, 16)
    assert output["center_heatmap_logits"].shape == (1, 1, 16, 16, 16)
    assert model.center_heatmap_head.layers[-1].bias.detach().item() == pytest.approx(-4.6)


@pytest.mark.parametrize(
    ("network_class", "final_blocks_should_receive_gradient"),
    [
        (PlainConvUNetWithShallowCenterHeatmapHead, False),
        (PlainConvUNetWithFinalCenterHeatmapHead, True),
    ],
)
def test_center_loss_gradient_path(network_class, final_blocks_should_receive_gradient):
    torch.manual_seed(0)
    model = _make_network(network_class)
    output = model(torch.randn((1, 1, 16, 16, 16)))
    output["center_heatmap_logits"].mean().backward()

    center_head_has_gradient = any(
        parameter.grad is not None for parameter in model.center_heatmap_head.parameters()
    )
    final_blocks_has_gradient = any(
        parameter.grad is not None for parameter in model.final_blocks.parameters()
    )
    final_seg_has_gradient = any(
        parameter.grad is not None for parameter in model.final_seg_layer.parameters()
    )

    assert center_head_has_gradient
    assert final_blocks_has_gradient is final_blocks_should_receive_gradient
    assert not final_seg_has_gradient
