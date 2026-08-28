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
from nnunetv2.model_architecture.PlainConvUNetwShallow.base import UNetDecoderCustom # .base import UNetDecoderCustom


class ShallowFeatEnhancedv2(nn.Module):
    def __init__(self, c_deep=320, c_shallow=128, ctx_ch=64, norm="instance"):
        super().__init__()

        # def N(c):
        #     return nn.InstanceNorm3d(c) if norm == "instance" else nn.GroupNorm(8, c)

        # def block(cin, cout, k=3, act=True):
        #     layers = [nn.Conv3d(cin, cout, k, padding=k // 2, bias=False), N(cout)]
        #     if act:
        #         layers.append(nn.LeakyReLU(inplace=True))
        #     return layers

        # For. Deep feature
        self.reduce = nn.Sequential(
            nn.Conv3d(c_deep, ctx_ch, kernel_size=1, bias=False),
            nn.InstanceNorm3d(ctx_ch, affine=True),
            nn.LeakyReLU(1e-2, inplace=True),
        )
        self.conv16 = nn.Sequential(
            nn.Conv3d(ctx_ch, ctx_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(ctx_ch, affine=True),
            nn.LeakyReLU(1e-2, inplace=True),
        )

        self.conv32 = nn.Sequential(
            nn.Conv3d(ctx_ch, ctx_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(ctx_ch, affine=True),
            nn.LeakyReLU(1e-2, inplace=True),
        )

        # self.fuse   = nn.Sequential(*block(c_shallow + ctx_ch, c_shallow, k=1), *block(c_shallow, c_shallow, act=False))
        self.fuse = nn.Sequential(
            nn.Conv3d(c_shallow + ctx_ch, c_shallow, kernel_size=1, bias=False),
            nn.InstanceNorm3d(c_shallow, affine=True),
            nn.LeakyReLU(1e-2, inplace=True),
        )
        self.gamma  = nn.Parameter(torch.ones(1, c_shallow, 1, 1, 1) * 1e-3)           # per-channel

    def forward(self, f_shallows, f_deep):
        f_shallow = f_shallows[-1]

        deep_ctx = self.reduce(f_deep)
        deep_ctx = F.interpolate(
            deep_ctx,
            scale_factor=4,
            mode="trilinear",
            align_corners=False,
        )  # [B, ctx_ch, 16,16,16]
        deep_ctx = self.conv16(deep_ctx)
        deep_ctx = F.interpolate(
            deep_ctx,
            size=f_shallow.shape[2:],
            mode="trilinear",
            align_corners=False,
        )  # [B, ctx_ch, 32,32,32]
        deep_ctx = self.conv32(deep_ctx)

        fuse = self.fuse(torch.cat([f_shallow, deep_ctx], dim=1))
        f_shallow = f_shallow + self.gamma * fuse

        return f_shallows[:-1] + [f_shallow]
    

class PlainConvUNetwShallowv3(PlainConvUNet):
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
            input_channels, n_stages, features_per_stage, conv_op, kernel_sizes, strides,
            n_conv_per_stage, num_classes, n_conv_per_stage_decoder, conv_bias, norm_op,
            norm_op_kwargs, dropout_op, dropout_op_kwargs, nonlin, nonlin_kwargs,
            deep_supervision, nonlin_first,
        )
        self.n_shared_encoder = n_shared_encoder

        def make_decoder(n, n_conv):
            return UNetDecoderCustom(n, True, self.encoder, num_classes, n_conv,
                                     deep_supervision, nonlin_first=nonlin_first)

        self.shallow_decoder = make_decoder(n_shared_encoder, n_conv_per_stage_decoder[:n_shared_encoder - 1])
        self.decoder         = make_decoder(n_stages, n_conv_per_stage_decoder)

        self.shallow_enhanced_module = ShallowFeatEnhancedv2(
            c_deep=features_per_stage[-1],
            c_shallow=features_per_stage[n_shared_encoder - 1],
        )

        final_dim = features_per_stage[0]
        self.final_blocks = StackedConvBlocks(
            2, self.encoder.conv_op, final_dim * 2, final_dim, 3, 1, conv_bias,
            norm_op, norm_op_kwargs, dropout_op, dropout_op_kwargs, nonlin, nonlin_kwargs, nonlin_first,
        )
        self.final_seg_layer = self.encoder.conv_op(final_dim, num_classes, 1, 1, 0, bias=True)
        print(f'[INFO] PlainConvUNetwShallow--v3: n_shared_encoder = {n_shared_encoder} (all encoder stages = {n_stages})')

    def forward(self, x):
        skips = self.encoder(x)

        # deep branch
        deep_decoder_outputs, deep_before_seg = self.decoder(skips)

        shallow_skips = self.shallow_enhanced_module(skips[:self.n_shared_encoder], skips[-1])
        shallow_decoder_outputs, shallow_before_seg = self.shallow_decoder(shallow_skips)

        # fuse -> seg head
        out = torch.cat([deep_before_seg, shallow_before_seg], dim=1)  # [B, 2*final_dim, ...]
        out = self.final_seg_layer(self.final_blocks(out))

        return {
            'final_output': out,
            'shallow_decoder_outputs': shallow_decoder_outputs,
            'deep_decoder_outputs': deep_decoder_outputs,
        }



# if __name__ == "__main__":
#     data = torch.rand((1, 1, 128, 128, 128)).cuda()
#     model = PlainConvUNetwShallow(
#         1,
#         6,
#         (32, 64, 125, 256, 320, 320),
#         nn.Conv3d,
#         3,
#         (1, 2, 2, 2, 2, 2),
#         (2, 2, 2, 2, 2, 2),
#         1,
#         (2, 2, 2, 2, 2),
#         False,
#         nn.BatchNorm3d,
#         None,
#         None,
#         None,
#         nn.ReLU,
#         deep_supervision=True,
#     ).cuda()
    
#     y = model(data)
#     print(data.shape)
#     # print(y.shape)