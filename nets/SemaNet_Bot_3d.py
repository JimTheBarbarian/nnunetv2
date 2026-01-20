import numpy as np
import math
import torch
from torch import nn
from torch.nn import functional as F
from typing import Union, Type, List, Tuple

from dynamic_network_architectures.building_blocks.helper import get_matching_convtransp

from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd
from dynamic_network_architectures.building_blocks.helper import convert_conv_op_to_dim

from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from dynamic_network_architectures.building_blocks.helper import get_matching_instancenorm, convert_dim_to_conv_op
from dynamic_network_architectures.initialization.weight_init import init_last_bn_before_add_to_0
from nnunetv2.utilities.network_initialization import InitWeights_He
from Sema import SEMABlock


class UpsampleLayer(nn.Module):
    def __init__(
            self,
            conv_op,
            input_channels,
            output_channels,
            pool_op_kernel_size,
            mode='nearest'
        ):
        super().__init__()
        self.conv = conv_op(input_channels, output_channels, kernel_size=1)
        self.pool_op_kernel_size = pool_op_kernel_size
        self.mode = mode
        
    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.pool_op_kernel_size, mode=self.mode)
        x = self.conv(x)
        return x
    

class SemaLayer(nn.Module):
    def __init__(self, input_dim, qkv_bias=True, num_heads=8, window_size=7, mlp_ratio=4.0, drop = 0., act_layer = nn.GELU, norm_layer = nn.LayerNorm, drop_path=0.):
        super(SemaLayer, self).__init__()
        self.sema_block = SEMABlock(input_dim, resolution=None, qkv_bias=qkv_bias, num_heads=num_heads,
                                    window_size=window_size, mlp_ratio=mlp_ratio, drop=drop, 
                                    act_layer=act_layer, norm_layer=norm_layer, drop_path=drop_path)
        self.norm = nn.LayerNorm(input_dim)


    def forward(self, x):
        B,C = x.shape[:2]
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]

        x_flat = x.view(B, C, n_tokens).transpose(-1,-2)  # B, L, C where L = H*W

        x_norm = self.norm(x_flat)
        x_norm = self.sema_block(x_norm,img_dims)

        out = x_norm.permute(0,2,1).view(B,C,*img_dims)

        return out

