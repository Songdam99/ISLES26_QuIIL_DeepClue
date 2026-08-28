from typing import Union, Type, List, Tuple
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd
import numpy as np
from timm.models.helpers import named_apply
from timm.models.layers import trunc_normal_tf_
import math
from functools import partial


from dynamic_network_architectures.architectures.unet import PlainConvUNet
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.helper import maybe_convert_scalar_to_list, get_matching_pool_op

class SGRNet(PlainConvUNet):
    def __init__(
        self,
        input_channels: int,
        early_stages: int,
        deep_stages: int,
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
        # 
        # print('>>>>>>>>>>>>>>>>>>>>', early_stages, deep_stages, n_stages)
        super().__init__(input_channels, n_stages, features_per_stage, conv_op, kernel_sizes,
            strides, n_conv_per_stage, num_classes, n_conv_per_stage_decoder, conv_bias, norm_op, norm_op_kwargs,\
            dropout_op, dropout_op_kwargs, nonlin, nonlin_kwargs, deep_supervision, nonlin_first)
        
        del self.encoder
        # print('>>>>>>>>>>>>>>>>>>>>', early_stages, deep_stages, n_stages)
        # print('kernel_sizes:', kernel_sizes)
        # print('early_stages:', early_stages)
        self.shallow_encoder = PlainConvEncoder(
            input_channels,
            early_stages,
            features_per_stage[:early_stages],
            conv_op,
            kernel_sizes[:early_stages],
            strides[:early_stages],
            n_conv_per_stage[:early_stages],
            conv_bias,
            norm_op,
            norm_op_kwargs,
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            nonlin_kwargs,
            return_skips=True,
            nonlin_first=nonlin_first,
        )
        self.deep_encoder = ShallowRefinementConvEncoder(
            features_per_stage[early_stages - 1], # we take the output of the last shallow stage as input for the deep encoder
            deep_stages,
            features_per_stage[early_stages:],
            conv_op,
            kernel_sizes[early_stages:],
            strides[early_stages:],
            n_conv_per_stage[early_stages:],
            conv_bias,
            norm_op,
            norm_op_kwargs,
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            nonlin_kwargs,
            return_skips=True,
            nonlin_first=nonlin_first,
        )
        self.shallow_decoder = UNetDecoder(
            self.shallow_encoder, num_classes, n_conv_per_stage_decoder[:early_stages-1], deep_supervision, nonlin_first=nonlin_first
        )

        deep_features_per_stage = features_per_stage[early_stages - 1:]  # [125, 256, 320, 320]
        self.prompt_adapters = nn.ModuleList()
        for i in range(deep_stages):
            in_ch  = 1 if i == 0 else deep_features_per_stage[i - 1]
            out_ch = deep_features_per_stage[i]
            mid_ch = out_ch // 4 if i == 0 else out_ch
            self.prompt_adapters.append(PromptAdapter(in_ch, out_ch, mid_ch=mid_ch))
        
    def forward(self, x):
        # 1. shallow encoder + decoder
        shallow_skips = self.shallow_encoder(x)              # [s1, s2, s3]
        shallow_outputs = self.shallow_decoder(shallow_skips)

        # 2. shallow prediction → prompt
        # print('shallow_outputs[0]:', shallow_outputs[0].shape)
        shallow_prompt = F.softmax(shallow_outputs, dim=1)[:, 1:2].detach()
        shallow_prompt = F.max_pool3d(shallow_prompt, kernel_size=2, stride=2)

        shallow_prompts = []
        p = shallow_prompt
        for adapter in self.prompt_adapters:
            p = adapter(p)
            shallow_prompts.append(p)

        # 4. deep encoder (prompt-guided)
        deep_skips = self.deep_encoder(shallow_skips[-1], shallow_prompts)

        # 5. decoder
        final_output = self.decoder(shallow_skips + deep_skips)
        return {
            "final_output": final_output,
            "shallow_output": shallow_outputs,
        }

    def compute_conv_feature_map_size(self, input_size):
        pass

##################################################################
class PromptAdapter(nn.Module):
    def __init__(self, in_ch, out_ch, mid_ch=16):
        super().__init__()
        self.net = nn.Sequential(
            # stage 1
            nn.Conv3d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.InstanceNorm3d(mid_ch),
            nn.GELU(),

            # stage 2 - downsample (stride=2)
            nn.Conv3d(mid_ch, mid_ch, kernel_size=3, stride=2, padding=1, groups=mid_ch, bias=False),
            nn.InstanceNorm3d(mid_ch),
            nn.GELU(),

            # stage 3
            nn.Conv3d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.GELU(),
        )

    def forward(self, p):
        return self.net(p)
    
class ShallowRefinementConvEncoder(PlainConvEncoder):
    def __init__(self,
                 input_channels: int,
                 n_stages: int,
                 features_per_stage: Union[int, List[int], Tuple[int, ...]],
                 conv_op: Type[_ConvNd],
                 kernel_sizes: Union[int, List[int], Tuple[int, ...]],
                 strides: Union[int, List[int], Tuple[int, ...]],
                 n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
                 conv_bias: bool = False,
                 norm_op: Union[None, Type[nn.Module]] = None,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[None, Type[_DropoutNd]] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = None,
                 nonlin_kwargs: dict = None,
                 return_skips: bool = False,
                 nonlin_first: bool = False,
                 pool: str = 'conv'
                 ):

        super().__init__(input_channels, n_stages, features_per_stage, conv_op, kernel_sizes,
            strides, n_conv_per_stage, conv_bias, norm_op, norm_op_kwargs, dropout_op, dropout_op_kwargs,
            nonlin, nonlin_kwargs, return_skips, nonlin_first, pool)

        refine_stages = []
        for s in range(n_stages):
            refine_stages.append(ShallowRefinementConvBLock(input_channels))
            input_channels = features_per_stage[s]
        self.refine_stages = nn.ModuleList(refine_stages)

    def forward(self, x, shallow_prompts):
        assert len(shallow_prompts) == len(self.stages), f"expected {len(self.stages)} prompts, got {len(shallow_prompts)}"
        ret = []
        for stage, refine, prompt in zip(self.stages, self.refine_stages, shallow_prompts):
            x = refine(x, prompt)   # 1. refine
            x = stage(x)            # 2. encoder
            ret.append(x)
        
        return ret if self.return_skips else ret[-1]
        

class ShallowRefinementConvBLock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.refinement = MSCB(in_channels*2, in_channels, stride=1, kernel_sizes=[1,3,5], expansion_factor=2, dw_parallel=True, add=True, activation='relu6')
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x, shallow_prompt):
        ref = torch.cat([x, shallow_prompt], dim=1)
        x = x + self.alpha * self.refinement(ref)
        return x

########################### [EMCAD] https://github.com/SLDGroup/EMCAD/blob/main/lib/decoders.py
def act_layer(act, inplace=False, neg_slope=0.2, n_prelu=1):
    # activation layer
    act = act.lower()
    if act == 'relu':
        layer = nn.ReLU(inplace)
    elif act == 'relu6':
        layer = nn.ReLU6(inplace)
    elif act == 'leakyrelu':
        layer = nn.LeakyReLU(neg_slope, inplace)
    elif act == 'prelu':
        layer = nn.PReLU(num_parameters=n_prelu, init=neg_slope)
    elif act == 'gelu':
        layer = nn.GELU()
    elif act == 'hswish':
        layer = nn.Hardswish(inplace)
    else:
        raise NotImplementedError('activation layer [%s] is not found' % act)
    return layer

def channel_shuffle(x, groups):
    batchsize, num_channels, depth, height, width = x.data.size()
    channels_per_group = num_channels // groups    
    x = x.view(batchsize, groups, channels_per_group, depth, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batchsize, -1, depth, height, width)
    return x


def gcd(a, b):
    while b:
        a, b = b, a % b
    return a

# Other types of layers can go here (e.g., nn.Linear, etc.)
def _init_weights(module, name, scheme=''):
    if isinstance(module, nn.Conv2d) or isinstance(module, nn.Conv3d):
        if scheme == 'normal':
            nn.init.normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif scheme == 'trunc_normal':
            trunc_normal_tf_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif scheme == 'xavier_normal':
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif scheme == 'kaiming_normal':
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        else:
            # efficientnet like
            fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            fan_out //= module.groups
            nn.init.normal_(module.weight, 0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm3d):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.LayerNorm):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)

#   Multi-scale depth-wise convolution (MSDC)
class MSDC(nn.Module):
    def __init__(self, in_channels, kernel_sizes, stride, activation='relu6', dw_parallel=True):
        super(MSDC, self).__init__()

        self.in_channels = in_channels
        self.kernel_sizes = kernel_sizes
        self.activation = activation
        self.dw_parallel = dw_parallel

        self.dwconvs = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(self.in_channels, self.in_channels, kernel_size, stride, kernel_size // 2, groups=self.in_channels, bias=False),  # Conv2d → Conv3d
                nn.BatchNorm3d(self.in_channels),  # BatchNorm2d → BatchNorm3d
                act_layer(self.activation, inplace=True)
            )
            for kernel_size in self.kernel_sizes
        ])
        self.init_weights('normal')
    
    def init_weights(self, scheme=''):
        named_apply(partial(_init_weights, scheme=scheme), self)

    def forward(self, x):
        outputs = []
        for dwconv in self.dwconvs:
            dw_out = dwconv(x)
            outputs.append(dw_out)
            if self.dw_parallel == False:
                x = x + dw_out
        return outputs

class MSCB(nn.Module):
    def __init__(self, in_channels, out_channels, stride, kernel_sizes=[1,3,5], expansion_factor=2, dw_parallel=True, add=True, activation='relu6'):
        super(MSCB, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.kernel_sizes = kernel_sizes
        self.expansion_factor = expansion_factor
        self.dw_parallel = dw_parallel
        self.add = add
        self.activation = activation
        self.n_scales = len(self.kernel_sizes)
        assert self.stride in [1, 2]
        self.use_skip_connection = True if self.stride == 1 else False

        self.ex_channels = int(self.in_channels * self.expansion_factor)
        self.pconv1 = nn.Sequential(
            nn.Conv3d(self.in_channels, self.ex_channels, 1, 1, 0, bias=False),  # Conv2d → Conv3d
            nn.BatchNorm3d(self.ex_channels),  # BatchNorm2d → BatchNorm3d
            act_layer(self.activation, inplace=True)
        )
        self.msdc = MSDC(self.ex_channels, self.kernel_sizes, self.stride, self.activation, dw_parallel=self.dw_parallel)
        if self.add == True:
            self.combined_channels = self.ex_channels * 1
        else:
            self.combined_channels = self.ex_channels * self.n_scales
        self.pconv2 = nn.Sequential(
            nn.Conv3d(self.combined_channels, self.out_channels, 1, 1, 0, bias=False),  # Conv2d → Conv3d
            nn.BatchNorm3d(self.out_channels),  # BatchNorm2d → BatchNorm3d
        )
        if self.use_skip_connection and (self.in_channels != self.out_channels):
            self.conv1x1 = nn.Conv3d(self.in_channels, self.out_channels, 1, 1, 0, bias=False)  # Conv2d → Conv3d
        self.init_weights('normal')
    
    def init_weights(self, scheme=''):
        named_apply(partial(_init_weights, scheme=scheme), self)

    def forward(self, x):
        pout1 = self.pconv1(x)
        msdc_outs = self.msdc(pout1)
        if self.add == True:
            dout = 0
            for dwout in msdc_outs:
                dout = dout + dwout
        else:
            dout = torch.cat(msdc_outs, dim=1)
        dout = channel_shuffle(dout, gcd(self.combined_channels, self.out_channels))
        out = self.pconv2(dout)
        if self.use_skip_connection:
            if self.in_channels != self.out_channels:
                x = self.conv1x1(x)
            return x + out
        else:
            return out


# if __name__ == "__main__":
#     data = torch.rand((1, 1, 128, 128, 128)).cuda()
#     model = SGRNet(
#         1,
#         # 6,
#         3, 3, # early stages, deep stages
#         (32, 64, 125, 256, 320, 320),
#         nn.Conv3d,
#         3,
#         (1, 2, 2, 2, 2, 2),
#         (2, 2, 2, 2, 2, 2),
#         2,
#         (2, 2, 2, 2, 2),
#         False,
#         nn.BatchNorm3d,
#         None,
#         None,
#         None,
#         nn.ReLU,
#         deep_supervision=True,
#     )
#     model = model.cuda()
    
#     y = model(data)
#     print(data.shape)
    # print(y["final_output"].shape)



