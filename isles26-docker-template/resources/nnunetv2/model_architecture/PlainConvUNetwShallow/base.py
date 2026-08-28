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


class UNetDecoderCustom(nn.Module):
    def __init__(self,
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

    def forward(self, skips):
        """
        we expect to get the skips in the order they were computed, so the bottleneck should be the last entry
        :param skips:
        :return:
        """
        lres_input = skips[-1]
        seg_outputs = []
        for s in range(len(self.stages)):
            x = self.transpconvs[s](lres_input)
            x = torch.cat((x, skips[-(s+2)]), 1)
            x = self.stages[s](x)
            if self.deep_supervision:
                seg_outputs.append(self.seg_layers[s](x))
            elif s == (len(self.stages) - 1):
                seg_outputs.append(self.seg_layers[-1](x))
            lres_input = x

        # invert seg outputs so that the largest segmentation prediction is returned first
        seg_outputs = seg_outputs[::-1]

        if not self.deep_supervision:
            r = seg_outputs[0]
        else:
            r = seg_outputs
        
        if self.extract_before_seg_layer:
            return r, lres_input
        else:
            r
        # return r

    
    def compute_conv_feature_map_size(self, input_size):
        """
        IMPORTANT: input_size is the input_size of the encoder!
        :param input_size:
        :return:
        """
        # first we need to compute the skip sizes. Skip bottleneck because all output feature maps of our ops will at
        # least have the size of the skip above that (therefore -1)
        skip_sizes = []
        for s in range(len(self.encoder.strides) - 1):
            skip_sizes.append([i // j for i, j in zip(input_size, self.encoder.strides[s])])
            input_size = skip_sizes[-1]
        # print(skip_sizes)

        assert len(skip_sizes) == len(self.stages)

        # our ops are the other way around, so let's match things up
        output = np.int64(0)
        for s in range(len(self.stages)):
            # print(skip_sizes[-(s+1)], self.encoder.output_channels[-(s+2)])
            # conv blocks
            output += self.stages[s].compute_conv_feature_map_size(skip_sizes[-(s+1)])
            # trans conv
            output += np.prod([self.encoder.output_channels[-(s+2)], *skip_sizes[-(s+1)]], dtype=np.int64)
            # segmentation
            if self.deep_supervision or (s == (len(self.stages) - 1)):
                output += np.prod([self.num_classes, *skip_sizes[-(s+1)]], dtype=np.int64)
        return output
    

class ShallowFeatEnhanced(nn.Module):
    def __init__(self, c_deep=320, c_shallow=128, norm="instance"):
        super().__init__()

        def N(c):
            return nn.InstanceNorm3d(c) if norm == "instance" else nn.GroupNorm(8, c)

        def block(cin, cout, k=3, act=True):
            layers = [nn.Conv3d(cin, cout, k, padding=k // 2, bias=False), N(cout)]
            if act:
                layers.append(nn.LeakyReLU(inplace=True))
            return layers

        self.proj   = nn.Sequential(*block(c_deep, c_shallow, k=1))                       # deep -> c_s
        self.refine = nn.Sequential(*block(c_shallow, c_shallow), *block(c_shallow, c_shallow, act=False))
        self.fuse   = nn.Sequential(*block(c_shallow * 2, c_shallow, k=1), *block(c_shallow, c_shallow, act=False))
        self.gamma  = nn.Parameter(torch.ones(1, c_shallow, 1, 1, 1) * 1e-3)           # per-channel

    def forward(self, f_shallows, f_deep):
        f_shallow = f_shallows[-1]

        f_deep = self.proj(f_deep)
        f_deep = F.interpolate(f_deep, size=f_shallow.shape[2:], mode="trilinear", align_corners=False)
        f_deep = self.refine(f_deep)

        fuse = self.fuse(torch.cat([f_shallow, f_deep], dim=1))
        f_shallow = f_shallow + self.gamma * fuse

        return f_shallows[:-1] + [f_shallow]
    

class PlainConvUNetwShallow(PlainConvUNet):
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

        self.shallow_enhanced_module = ShallowFeatEnhanced(
            c_deep=features_per_stage[-1],
            c_shallow=features_per_stage[n_shared_encoder - 1],
        )

        final_dim = features_per_stage[0]
        self.final_blocks = StackedConvBlocks(
            2, self.encoder.conv_op, final_dim * 2, final_dim, 3, 1, conv_bias,
            norm_op, norm_op_kwargs, dropout_op, dropout_op_kwargs, nonlin, nonlin_kwargs, nonlin_first,
        )
        self.final_seg_layer = self.encoder.conv_op(final_dim, num_classes, 1, 1, 0, bias=True)
        print(f'[INFO] PlainConvUNetwShallow: n_shared_encoder = {n_shared_encoder} (all encoder stages = {n_stages})')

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