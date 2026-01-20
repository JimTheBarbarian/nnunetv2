import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dynamic_network_architectures.building_blocks.residual import BasicBlockD
import math

from nnunetv2.nets.Sema import SEMABlock
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from dynamic_network_architectures.building_blocks.helper import get_matching_instancenorm, convert_dim_to_conv_op, convert_conv_op_to_dim
from nnunetv2.utilities.network_initialization import InitWeights_He

class UpsampleLayer(nn.Module):
    def __init__(self, conv_op, input_channels, output_channels, pool_op_kernel_size=3, mode= 'nearest'):
        super(UpsampleLayer, self).__init__()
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
        B,C,H,W = x.shape

        x_flat = x.view(B, C, H * W).permute(0, 2,1)  # B, L, C where L = H*W

        x_norm = self.norm(x_flat)
        x_norm = self.sema_block(x_norm,(H,W))

        out = x_norm.permute(0,2,1).view(B,C,H,W)

        return out
    

class BasicResBlock(nn.Module):
    def __init__(self,conv_op, input_channels, output_channels, 
                norm_op, norm_op_kwargs,  
                kernel_size = 3, padding=1, stride = 1, use1x1conv = False, 
                act = nn.LeakyReLU,
                act_kwargs = {'inplace': True}
                ):
        super(BasicResBlock, self).__init__()
        self.conv1 = conv_op(input_channels, output_channels, kernel_size=kernel_size, padding=padding, stride=stride)
        self.norm1 = norm_op(output_channels, **norm_op_kwargs)
        self.act1 = act(**act_kwargs)

        self.conv2 = conv_op(output_channels, output_channels, kernel_size=kernel_size, padding=padding)
        self.norm2 = norm_op(output_channels, **norm_op_kwargs)
        self.act2 = act(**act_kwargs)

        if use1x1conv:
            self.conv3 = conv_op(input_channels, output_channels, kernel_size=1, stride=stride)
        else:
            self.conv3 = None

    def forward(self, x):
        y = self.conv1(x)
        y = self.norm1(y)
        y = self.act1(y)
        y = self.conv2(y)
        y = self.norm2(y)
        y = self.act2(y)

        if self.conv3:
            x = self.conv3(x)
        return self.act2(x + y)


class UNetResEncoder(nn.Module):
    def __init__(self, input_channels, n_stages,features_per_stage, 
                 kernel_sizes, strides, n_blocks_per_stage, conv_bias = False,
                 conv_op=nn.Conv2d, norm_op=nn.BatchNorm2d, norm_op_kwargs=None,
                 use1x1conv=False, act=nn.LeakyReLU, act_kwargs=None,
                 return_skips=False, stem_channels = None):
        super(UNetResEncoder, self).__init__()
        if norm_op_kwargs is None:
            norm_op_kwargs = {}  

        if isinstance(kernel_sizes, int):
            kernel_sizes = [kernel_sizes] * n_stages
        if isinstance(features_per_stage, int):
            features_per_stage = [features_per_stage] * n_stages
        if isinstance(n_blocks_per_stage, int):
            n_blocks_per_stage = [n_blocks_per_stage] * n_stages
        if isinstance(strides, int):
            strides = [strides] * n_stages

        assert len(
            kernel_sizes) == n_stages, "kernel_sizes must have as many entries as we have resolution stages (n_stages)"
        assert len(
            n_blocks_per_stage) == n_stages, "n_conv_per_stage must have as many entries as we have resolution stages (n_stages)"
        assert len(
            features_per_stage) == n_stages, "features_per_stage must have as many entries as we have resolution stages (n_stages)"
        assert len(strides) == n_stages, "strides must have as many entries as we have resolution stages (n_stages). " \
                                         "Important: first entry is recommended to be 1, else we run strided conv drectly on the input"



        self.conv_pad_sizes = []
        for krnl in kernel_sizes:
            self.conv_pad_sizes.append([i // 2 for i in krnl])

        stem_channels = features_per_stage[0]

        self.stem = nn.Sequential(
            BasicResBlock(
                conv_op = conv_op,
                input_channels = input_channels,
                output_channels = stem_channels,
                norm_op=norm_op,
                norm_op_kwargs=norm_op_kwargs,
                kernel_size=kernel_sizes[0],
                padding=self.conv_pad_sizes[0],
                stride=1,
                act=act,
                act_kwargs=act_kwargs,
                use1x1conv=True
            ), 
            *[
                BasicBlockD(
                    conv_op = conv_op,
                    input_channels = stem_channels,
                    output_channels = stem_channels,
                    kernel_size = kernel_sizes[0],
                    stride = 1,
                    conv_bias = conv_bias,
                    norm_op = norm_op,
                    norm_op_kwargs = norm_op_kwargs,
                    nonlin = act,
                    nonlin_kwargs = act_kwargs,
                ) for _ in range(n_blocks_per_stage[0] - 1)
            ]
        )


        input_channels = stem_channels

        # we build the network

        stages = []

        for s in range(n_stages):
            stage = nn.Sequential(BasicResBlock(
                    conv_op = conv_op,
                    norm_op = norm_op,
                    norm_op_kwargs = norm_op_kwargs,
                    input_channels = input_channels,
                    output_channels = features_per_stage[s],
                    kernel_size = kernel_sizes[s],
                    padding=self.conv_pad_sizes[s],
                    stride=strides[s],
                    use1x1conv=True,
                    act = act,
                    act_kwargs = act_kwargs
                ),
                *[
                    BasicBlockD(
                        conv_op = conv_op,
                        input_channels = features_per_stage[s],
                        output_channels = features_per_stage[s],
                        kernel_size = kernel_sizes[s],
                        stride = 1,
                        conv_bias = conv_bias,
                        norm_op = norm_op,
                        norm_op_kwargs = norm_op_kwargs,
                        nonlin = act,
                        nonlin_kwargs = act_kwargs,
                    ) for _ in range(n_blocks_per_stage[s] - 1)
                ]
            )

            stages.append(stage)
            input_channels = features_per_stage[s]


        self.stages = nn.ModuleList(stages)
        self.output_channels = features_per_stage
        self.strides = strides
        self.return_skips = return_skips


        self.conv_op = conv_op
        self.norm_op = norm_op
        self.norm_op_kwargs = norm_op_kwargs
        self.act = act
        self.act_kwargs = act_kwargs
        self.conv_bias = conv_bias
        self.kernel_sizes = kernel_sizes


    def forward(self, x):
        if self.stem is not None:
            x = self.stem(x)
        
        ret = []

        for s in self.stages:
            #print(x.shape)
            x = s(x)
            ret.append(x)
        if self.return_skips:
            return ret
        else:
            return ret[-1]
        
    def compute_conv_feature_map_size(self, input_size):
        if self.stem is not None:
            output = self.stem.compute_conv_feature_map_size(input_size)
        else:
            output = np.int64(0)

        for s in range(len(self.stages)):
            output += self.stages[s].compute_conv_feature_map_size(input_size)
            input_size = [i // j for i, j in zip(input_size, self.strides[s])]

        return output
    

class UNetResDecoder(nn.Module):
    def __init__(self,
                 encoder,
                 num_classes,
                 n_conv_per_stage,
                 deep_supervision = False,
                 nonlin_first = False):

        super().__init__()
        self.deep_supervision = deep_supervision
        self.encoder = encoder
        self.num_classes = num_classes
        n_stages_encoder = len(encoder.output_channels)
        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * (n_stages_encoder - 1)
        assert len(n_conv_per_stage) == n_stages_encoder - 1, "n_conv_per_stage must have as many entries as we have " \
                                                          "resolution stages - 1 (n_stages in encoder - 1), " \
                                                          "here: %d" % n_stages_encoder

        stages = []
        upsample_layers = []

        seg_layers = []
        for s in range(1, n_stages_encoder):
            input_features_below = encoder.output_channels[-s]
            input_features_skip = encoder.output_channels[-(s + 1)]
            stride_for_upsampling = encoder.strides[-s]
            upsample_layers.append(UpsampleLayer(
                conv_op = encoder.conv_op,
                input_channels = input_features_below,
                output_channels = input_features_skip,
                pool_op_kernel_size = stride_for_upsampling,
                mode='nearest'
            ))

            stages.append(nn.Sequential(
                BasicResBlock(
                    conv_op = encoder.conv_op,
                    norm_op = encoder.norm_op,
                    norm_op_kwargs = encoder.norm_op_kwargs,
                    act = encoder.act,
                    act_kwargs = encoder.act_kwargs,
                    input_channels = 2 * input_features_skip if s < n_stages_encoder - 1 else input_features_skip,
                    output_channels = input_features_skip,
                    kernel_size = encoder.kernel_sizes[-(s + 1)],
                    padding=encoder.conv_pad_sizes[-(s + 1)],
                    stride=1,
                    use1x1conv=True
                ),
                *[
                    BasicBlockD(
                        conv_op = encoder.conv_op,
                        input_channels = input_features_skip,
                        output_channels = input_features_skip,
                        kernel_size = encoder.kernel_sizes[-(s + 1)],
                        stride = 1,
                        conv_bias = encoder.conv_bias,
                        norm_op = encoder.norm_op,
                        norm_op_kwargs = encoder.norm_op_kwargs,
                        nonlin = encoder.act,
                        nonlin_kwargs = encoder.act_kwargs,
                    ) for _ in range(n_conv_per_stage[s-1] - 1)
                ]
            ))
            seg_layers.append(encoder.conv_op(input_features_skip, num_classes, 1, 1, 0, bias=True))

        self.stages = nn.ModuleList(stages)
        self.upsample_layers = nn.ModuleList(upsample_layers)
        self.seg_layers = nn.ModuleList(seg_layers)

    def forward(self, skips):
        lres_input = skips[-1]
        seg_outputs = []
        #print('decoder')
        for s in range(len(self.stages)):
            x = self.upsample_layers[s](lres_input)
            if s < (len(self.stages) - 1):
                x = torch.cat((x, skips[-(s+2)]), 1)
            x = self.stages[s](x)
            if self.deep_supervision:
                seg_outputs.append(self.seg_layers[s](x))
            elif s == (len(self.stages) - 1):
                seg_outputs.append(self.seg_layers[-1](x))
            lres_input = x
            #print(lres_input.shape)
        seg_outputs = seg_outputs[::-1]

        if not self.deep_supervision:
            r = seg_outputs[0]
        else:
            r = seg_outputs
        return r

    def compute_conv_feature_map_size(self, input_size):
        skip_sizes = []
        for s in range(len(self.encoder.strides) - 1):
            skip_sizes.append([i // j for i, j in zip(input_size, self.encoder.strides[s])])
            input_size = skip_sizes[-1]

        assert len(skip_sizes) == len(self.stages)

        output = np.int64(0)
        for s in range(len(self.stages)):
            output += self.stages[s].compute_conv_feature_map_size(skip_sizes[-(s+1)])
            output += np.prod([self.encoder.output_channels[-(s+2)], *skip_sizes[-(s+1)]], dtype=np.int64)
            if self.deep_supervision or (s == (len(self.stages) - 1)):
                output += np.prod([self.num_classes, *skip_sizes[-(s+1)]], dtype=np.int64)
        return output




class SemaNet(nn.Module):
    def __init__(self,
                 input_channels,
                 n_stages,
                 features_per_stage,
                 num_classes,
                 kernel_sizes,
                 strides,
                 n_conv_per_stage,
                 n_conv_per_stage_decoder,
                 conv_bias = False,
                 conv_op=nn.Conv2d,
                 window_size=1,
                 norm_op=nn.BatchNorm2d,
                 norm_op_kwargs=None,
                 act=nn.LeakyReLU,
                 act_kwargs=None,
                 dropout_op=0.,
                 deep_supervision=False,
                 stem_channels=None,
                 dropout_op_kwargs=None
    ):
        super().__init__()
        n_blocks_per_stage = n_conv_per_stage
        if isinstance(n_blocks_per_stage, int):
            n_blocks_per_stage = [n_blocks_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)

        for s in range(math.ceil(n_stages / 2), n_stages):
            n_blocks_per_stage[s] = 1    

        for s in range(math.ceil((n_stages - 1) / 2 + 0.5), n_stages - 1):
            n_conv_per_stage_decoder[s] = 1

        assert len(n_blocks_per_stage) == n_stages, "n_conv_per_stage must have as many entries as we have resolution stages (n_stages)"
        assert len(
            n_conv_per_stage_decoder) == n_stages - 1, "n_conv_per_stage_decoder must have as many entries as we have resolution stages - 1 (n_stages in encoder - 1)"
        

        self.encoder = UNetResEncoder(
            input_channels,
            n_stages,
            features_per_stage,
            kernel_sizes,
            strides,
            n_blocks_per_stage,
            conv_bias=conv_bias,
            conv_op=conv_op,
            norm_op=norm_op,
            norm_op_kwargs=norm_op_kwargs,
            act=act,
            act_kwargs=act_kwargs,
            return_skips=True,
            stem_channels=stem_channels
        )

        self.sema = SemaLayer(
            input_dim=features_per_stage[-1], window_size=window_size
        )

        self.decoder = UNetResDecoder(self.encoder, num_classes, n_conv_per_stage_decoder, deep_supervision)


    def forward(self, x):
        #print(x.shape)
        skips = self.encoder(x)
        self.sema.resolution = (skips[-1].shape[-2], skips[-1].shape[-1])
        skips[-1] = self.sema(skips[-1])
        return self.decoder(skips)
    
    def compute_conv_feature_map_size(self, input_size):
        assert len(input_size) == convert_conv_op_to_dim(self.encoder.conv_op), "just give the image size without color/feature channels or " \
                                                                                "batch channel. Do not give input_size=(b, c, x, y(, z)). " \
                                                                                "Give input_size=(x, y(, z))!"
        return self.encoder.compute_conv_feature_map_size(input_size) + self.decoder.compute_conv_feature_map_size(input_size)

def get_sema_bot_2d_from_plans(
        plans_manager: PlansManager,
        dataset_json: dict,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        deep_supervision: bool = False,
):
    architecture = configuration_manager.configuration['architecture']
    arch_kwargs = architecture['arch_kwargs']
    conv_kernel_sizes = arch_kwargs['kernel_sizes']
    num_stages = len(conv_kernel_sizes) # TODO check that the configuration manager in nnunetv2 is same as in umamba
    dim = len(conv_kernel_sizes[0])

    conv_op = convert_dim_to_conv_op( dim)
    
    label_manager = plans_manager.get_label_manager(dataset_json)

    segmentation_network_class_name = "SemaNetBot"
    networkClass = SemaNet

    kwargs = {
        'SemaNetBot':{
        'conv_bias':True,
        'norm_op': get_matching_instancenorm(conv_op),
        'norm_op_kwargs': {'eps': 1e-5, 'affine': True},
        'dropout_op': None, 'dropout_op_kwargs': None,
        'act': nn.LeakyReLU, 'act_kwargs': {'inplace': True},

    }
    }
    
    conv_or_blocks_per_stage = {
        'n_conv_per_stage': arch_kwargs['n_conv_per_stage'],
        'n_conv_per_stage_decoder' :arch_kwargs['n_conv_per_stage_decoder']
    }
    strides = [tuple(s) for s in arch_kwargs['strides']]
    model = networkClass(
        input_channels=num_input_channels,
        n_stages=num_stages,
        features_per_stage=arch_kwargs['features_per_stage'],
        num_classes=label_manager.num_segmentation_heads,
        kernel_sizes=conv_kernel_sizes,
        strides=strides,
        deep_supervision=deep_supervision,
        conv_op=conv_op,
        stem_channels=arch_kwargs['features_per_stage'][0],  # Use first stage features as stem
        **kwargs[segmentation_network_class_name],
        **conv_or_blocks_per_stage
    )

    print(arch_kwargs)

    model.apply(InitWeights_He(1e-2))
    return model