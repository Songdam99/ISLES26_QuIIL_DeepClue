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

class PlainConvUNetwShallow_sg1_bneck(PlainConvUNetwShallow):
    
    def forward(self, x):
        skips = self.encoder(x)

        # deep branch
        deep_decoder_outputs, deep_before_seg = self.decoder(skips)

        shallow_skips = self.shallow_enhanced_module(skips[:self.n_shared_encoder], skips[-1].detach())
        shallow_decoder_outputs, shallow_before_seg = self.shallow_decoder(shallow_skips)

        # fuse -> seg head
        out = torch.cat([deep_before_seg, shallow_before_seg], dim=1)  # [B, 2*final_dim, ...]
        out = self.final_seg_layer(self.final_blocks(out))

        return {
            'final_output': out,
            'shallow_decoder_outputs': shallow_decoder_outputs,
            'deep_decoder_outputs': deep_decoder_outputs,
        }


class PlainConvUNetwShallow_sg2_latefusion(PlainConvUNetwShallow):
    
    def forward(self, x):
        skips = self.encoder(x)

        # deep branch
        deep_decoder_outputs, deep_before_seg = self.decoder(skips)

        shallow_skips = self.shallow_enhanced_module(skips[:self.n_shared_encoder], skips[-1])
        shallow_decoder_outputs, shallow_before_seg = self.shallow_decoder(shallow_skips)

        # fuse -> seg head
        out = torch.cat([deep_before_seg, shallow_before_seg.detach()], dim=1)  # [B, 2*final_dim, ...]
        out = self.final_seg_layer(self.final_blocks(out))

        return {
            'final_output': out,
            'shallow_decoder_outputs': shallow_decoder_outputs,
            'deep_decoder_outputs': deep_decoder_outputs,
        }

class PlainConvUNetwShallow_sg3_both(PlainConvUNetwShallow):
    
    def forward(self, x):
        skips = self.encoder(x)

        # deep branch
        deep_decoder_outputs, deep_before_seg = self.decoder(skips)

        shallow_skips = self.shallow_enhanced_module(skips[:self.n_shared_encoder], skips[-1].detach())
        shallow_decoder_outputs, shallow_before_seg = self.shallow_decoder(shallow_skips)

        # fuse -> seg head
        out = torch.cat([deep_before_seg, shallow_before_seg.detach()], dim=1)  # [B, 2*final_dim, ...]
        out = self.final_seg_layer(self.final_blocks(out))

        return {
            'final_output': out,
            'shallow_decoder_outputs': shallow_decoder_outputs,
            'deep_decoder_outputs': deep_decoder_outputs,
        }
