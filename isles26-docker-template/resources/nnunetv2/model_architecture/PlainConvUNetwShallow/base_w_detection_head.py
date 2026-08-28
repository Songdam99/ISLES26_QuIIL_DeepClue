from typing import Union, Type, List, Tuple
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd
import numpy as np

from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder
from dynamic_network_architectures.building_blocks.helper import get_matching_convtransp
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from nnunetv2.model_architecture.PlainConvUNetwShallow.base import PlainConvUNetwShallow


class PlainConvUNetWithShallowDetectionHead(PlainConvUNetwShallow):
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
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        deep_supervision: bool = False,
        nonlin_first: bool = False,
    ):
       
        super().__init__(
            n_shared_encoder, input_channels, n_stages, features_per_stage, conv_op, kernel_sizes, strides,
            n_conv_per_stage, num_classes, n_conv_per_stage_decoder, conv_bias, norm_op,
            norm_op_kwargs, dropout_op, dropout_op_kwargs, nonlin, nonlin_kwargs,
            deep_supervision, nonlin_first,
        )
        
        input_features_skip = self.encoder.output_channels[0]
        self.detection_head = self.encoder.conv_op(input_features_skip, 1, 1, 1, 0, bias=True)  

    def forward(self, x):
        skips = self.encoder(x)

        # deep branch
        deep_decoder_outputs, deep_before_seg = self.decoder(skips)

        shallow_skips = self.shallow_enhanced_module(skips[:self.n_shared_encoder], skips[-1])
        shallow_decoder_outputs, shallow_before_seg = self.shallow_decoder(shallow_skips)
        # * shallow regression output
        shallow_reg = self.detection_head(shallow_before_seg)

        # # fuse -> seg head
        out = torch.cat([deep_before_seg, shallow_before_seg], dim=1)  # [B, 2*final_dim, ...]
        out = self.final_seg_layer(self.final_blocks(out))

        return {
            'final_output': out,
            'shallow_decoder_outputs': shallow_decoder_outputs,
            'shallow_reg_output': shallow_reg,
            'deep_decoder_outputs': deep_decoder_outputs,
        }




class PlainConvUNetWithFinalDetectionHead(PlainConvUNetwShallow):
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
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        deep_supervision: bool = False,
        nonlin_first: bool = False,
    ):
       
        super().__init__(
            n_shared_encoder, input_channels, n_stages, features_per_stage, conv_op, kernel_sizes, strides,
            n_conv_per_stage, num_classes, n_conv_per_stage_decoder, conv_bias, norm_op,
            norm_op_kwargs, dropout_op, dropout_op_kwargs, nonlin, nonlin_kwargs,
            deep_supervision, nonlin_first,
        )
        
        input_features_skip = self.encoder.output_channels[0]
        self.detection_head = self.encoder.conv_op(input_features_skip, 1, 1, 1, 0, bias=True)

        

    def forward(self, x):
        skips = self.encoder(x)

        # deep branch
        deep_decoder_outputs, deep_before_seg = self.decoder(skips)

        shallow_skips = self.shallow_enhanced_module(skips[:self.n_shared_encoder], skips[-1])
        shallow_decoder_outputs, shallow_before_seg = self.shallow_decoder(shallow_skips)
        # # fuse -> seg head
        out = torch.cat([deep_before_seg, shallow_before_seg], dim=1)  # [B, 2*final_dim, ...]
        out = self.final_blocks(out)

        # * shallow regression output
        final_reg_output = self.detection_head(out)

        out = self.final_seg_layer(out)

        return {
            'final_output': out,
            'shallow_decoder_outputs': shallow_decoder_outputs,
            'final_reg_output': final_reg_output,
            'deep_decoder_outputs': deep_decoder_outputs,
        }




if __name__ == "__main__":
    data = torch.rand((1, 1, 128, 128, 128)).cuda()
    model = PlainConvUNetWithFinalDetectionHead(
        3,
        1,
        6,
        (32, 64, 125, 256, 320, 320),
        nn.Conv3d,
        3,
        (1, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2),
        1,
        (2, 2, 2, 2, 2),
        False,
        nn.BatchNorm3d,
        None,
        None,
        None,
        nn.ReLU,
        deep_supervision=True,
    ).cuda()
    
    y = model(data)
    print("final_output.shape:", y['final_output'].shape)
    print("shallow_reg_output.shape:", y['shallow_reg_output'].shape, y['shallow_reg_output'].unique())