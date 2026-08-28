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
from .base import PlainConvUNetwShallow

class UNetDecoderCustomv2(nn.Module):
    def __init__(self,
                 feat_for_shallow_extract_stage: int,
                 # new parameters
                 n_shared_encoder:int,
                 extract_before_seg_layer: bool,
                 # base parameters
                 encoder: Union[PlainConvEncoder, ResidualEncoder],
                 num_classes: int,
                 n_conv_per_stage: Union[int, Tuple[int, ...], List[int]],
                 deep_supervision,
                 nonlin_first: bool = False,
                 norm_op: Union[None, Type[nn.Module]] = None,
                 norm_op_kwargs: dict | None = None,
                 dropout_op: Union[None, Type[_DropoutNd]] = None,
                 dropout_op_kwargs: dict | None = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = None,
                 nonlin_kwargs: dict | None = None,
                 conv_bias: bool | None = None
                 ):
        
        super().__init__()
        self.deep_supervision = deep_supervision
        self.encoder = encoder
        self.num_classes = num_classes
          
        n_stages_encoder = n_shared_encoder # len(encoder.output_channels)
        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * (n_stages_encoder - 1)
        assert len(n_conv_per_stage) == n_stages_encoder - 1, "n_conv_per_stage must have as many entries as we have " \
                                                          "resolution stages - 1 (n_stages in encoder - 1), " \
                                                          "here: %d" % n_stages_encoder

        transpconv_op = get_matching_convtransp(conv_op=encoder.conv_op)
        conv_bias = encoder.conv_bias if conv_bias is None else conv_bias
        norm_op = encoder.norm_op if norm_op is None else norm_op
        norm_op_kwargs = encoder.norm_op_kwargs if norm_op_kwargs is None else norm_op_kwargs
        dropout_op = encoder.dropout_op if dropout_op is None else dropout_op
        dropout_op_kwargs = encoder.dropout_op_kwargs if dropout_op_kwargs is None else dropout_op_kwargs
        nonlin = encoder.nonlin if nonlin is None else nonlin
        nonlin_kwargs = encoder.nonlin_kwargs if nonlin_kwargs is None else nonlin_kwargs


        # we start with the bottleneck and work out way up
        stages = []
        transpconvs = []
        seg_layers = []
        #* Setting
        for s in range(1, n_stages_encoder):
            input_features_below = encoder.output_channels[:n_shared_encoder][-s]
            input_features_skip = encoder.output_channels[:n_shared_encoder][-(s + 1)]
            stride_for_transpconv = encoder.strides[:n_shared_encoder][-s]
            transpconvs.append(transpconv_op(input_features_below, input_features_skip, stride_for_transpconv, stride_for_transpconv,bias=conv_bias))
            # input features to conv is 2x input_features_skip (concat input_features_skip with transpconv output)
            stages.append(StackedConvBlocks(
                n_conv_per_stage[s-1], encoder.conv_op, 2 * input_features_skip, input_features_skip,
                encoder.kernel_sizes[:n_shared_encoder][-(s + 1)], 1,
                conv_bias,
                norm_op,
                norm_op_kwargs,
                dropout_op,
                dropout_op_kwargs,
                nonlin,
                nonlin_kwargs,
                nonlin_first
            ))

            # we always build the deep supervision outputs so that we can always load parameters. If we don't do this
            # then a model trained with deep_supervision=True could not easily be loaded at inference time where
            # deep supervision is not needed. It's just a convenience thing
            seg_layers.append(encoder.conv_op(input_features_skip, num_classes, 1, 1, 0, bias=True))

        self.stages = nn.ModuleList(stages)
        self.transpconvs = nn.ModuleList(transpconvs)
        self.seg_layers = nn.ModuleList(seg_layers)
        self.extract_before_seg_layer = extract_before_seg_layer
        self.feat_for_shallow_extract_stage = feat_for_shallow_extract_stage


    def forward(self, skips):
        """
        we expect to get the skips in the order they were computed, so the bottleneck should be the last entry
        :param skips:
        :return:
        """
        lres_input = skips[-1]
        seg_outputs = []
        feat_to_shallow = None
        for s in range(len(self.stages)):
            x = self.transpconvs[s](lres_input)
            x = torch.cat((x, skips[-(s+2)]), 1)
            x = self.stages[s](x)
            if self.deep_supervision:
                seg_outputs.append(self.seg_layers[s](x))
            elif s == (len(self.stages) - 1):
                seg_outputs.append(self.seg_layers[-1](x))
            if s == self.feat_for_shallow_extract_stage:
                feat_to_shallow = x
            lres_input = x

        # invert seg outputs so that the largest segmentation prediction is returned first
        seg_outputs = seg_outputs[::-1]

        if not self.deep_supervision:
            r = seg_outputs[0]
        else:
            r = seg_outputs
        
        if self.extract_before_seg_layer:
            if feat_to_shallow is None:
                return r, lres_input
            else:
                return r, lres_input, feat_to_shallow
        else:
            r

class ShallowFeatEnhancedv2(nn.Module):
    def __init__(self, c_deep=320, c_shallow=128, norm="instance"):
        super().__init__()

        def N(c):
            return nn.InstanceNorm3d(c) if norm == "instance" else nn.GroupNorm(8, c)

        def block(cin, cout, k=3, act=True):
            layers = [nn.Conv3d(cin, cout, k, padding=k // 2, bias=False), N(cout)]
            if act:
                layers.append(nn.LeakyReLU(inplace=True))
            return layers
        
        self.proj_deep = nn.Sequential(*block(c_deep, c_shallow, k=1))                       # deep -> c_s
        self.fuse   = nn.Sequential(*block(c_shallow * 2, c_shallow, k=1), *block(c_shallow, c_shallow, act=False))
        self.gamma  = nn.Parameter(torch.ones(1, c_shallow, 1, 1, 1) * 1e-3)           # per-channel

    def forward(self, f_shallows, f_deep):

        f_shallow_last = f_shallows[-1]
        f_deep = self.proj_deep(f_deep)
        fuse = self.fuse(torch.cat([f_shallow_last, f_deep], dim=1))
        f_shallow_last = f_shallow_last + self.gamma * fuse

        return f_shallows[:-1] + [f_shallow_last]


class PlainConvUNetwShallowv2(PlainConvUNet):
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

        def make_decoder(n_encoder_stages, n_conv_decoder, feat_for_shallow_extract_stage):
            return UNetDecoderCustomv2(
                feat_for_shallow_extract_stage=feat_for_shallow_extract_stage,
                n_shared_encoder=n_encoder_stages,
                extract_before_seg_layer=True,
                encoder=self.encoder,
                num_classes=num_classes,
                n_conv_per_stage=n_conv_decoder,
                deep_supervision=deep_supervision,
                nonlin_first=nonlin_first
            )
        
        feat_stage_for_shallow = n_stages - n_shared_encoder - 1
        self.shallow_decoder = make_decoder(n_encoder_stages=n_shared_encoder, n_conv_decoder=n_conv_per_stage_decoder[:n_shared_encoder - 1], 
                                    feat_for_shallow_extract_stage=None)
        self.decoder         = make_decoder(n_encoder_stages=n_stages, n_conv_decoder=n_conv_per_stage_decoder, 
                                    feat_for_shallow_extract_stage=feat_stage_for_shallow)

        self.shallow_enhanced_module = ShallowFeatEnhancedv2(
            c_deep      = features_per_stage[n_shared_encoder - 1],
            c_shallow   = features_per_stage[n_shared_encoder - 1],
        )

        final_dim = features_per_stage[0]
        self.final_blocks = StackedConvBlocks(
            2, self.encoder.conv_op, final_dim * 2, final_dim, 3, 1, conv_bias,
            norm_op, norm_op_kwargs, dropout_op, dropout_op_kwargs, nonlin, nonlin_kwargs, nonlin_first,
        )
        self.final_seg_layer = self.encoder.conv_op(final_dim, num_classes, 1, 1, 0, bias=True)
        print(f'[INFO] PlainConvUNetwShallow: n_shared_encoder = {n_shared_encoder} (all encoder stages = {n_stages})')

    def forward(self, x):
        # encoder
        skips = self.encoder(x)
        # deep branch
        deep_decoder_outputs, deep_before_seg, feat_to_shallow = self.decoder(skips)
        
        shallow_skips = self.shallow_enhanced_module(
            skips[:self.n_shared_encoder],
            feat_to_shallow
        )
        shallow_decoder_outputs, shallow_before_seg = self.shallow_decoder(shallow_skips)

        # fuse -> seg head
        out = torch.cat([deep_before_seg, shallow_before_seg], dim=1)  # [B, 2*final_dim, ...]
        out = self.final_seg_layer(self.final_blocks(out))

        return {
            'final_output': out,
            'shallow_decoder_outputs': shallow_decoder_outputs,
            'deep_decoder_outputs': deep_decoder_outputs,
        }