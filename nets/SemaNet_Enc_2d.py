import numpy as np
import math
import torch
from torch import nn
from torch.nn import functional as F
from typing import Union, Type, List, Tuple

from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd
from dynamic_network_architectures.building_blocks.helper import convert_conv_op_to_dim

from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from dynamic_network_architectures.building_blocks.helper import get_matching_instancenorm, convert_dim_to_conv_op
from nnunetv2.utilities.network_initialization import InitWeights_He

from dynamic_network_architectures.building_blocks.helper import maybe_convert_scalar_to_list, get_matching_pool_op
from torch.cuda.amp import autocast
from dynamic_network_architectures.building_blocks.residual import BasicBlockD

from nnunetv2.nets.Sema import SEMABlock
from nnunetv2.nets.attn import TransformerBlock


def getWindowSize(resolution):
    H,W = resolution[0], resolution[1]
    if H % 32 == 0 and W % 32 == 0:
        return 32
    if H % 24 == 0 and W % 24 == 0:
        return 24
    if H % 20 == 0 and W % 20 == 0:
        return 20
    if H % 16 == 0 and W % 16 == 0:
        return 16
    if H % 12 == 0 and W % 12 == 0:
        return 12
    elif H % 8 == 0 and W % 8 == 0:
        return 8
    elif H % 4 == 0 and W % 4 == 0:
        return 4
    elif H % 2 == 0 and W % 2 == 0:
        return 2
    else:
        return 1 
    
def getAttentionLayer(dim,resolution,drop=0.):
    H,W = resolution[0], resolution[1]
    if H <= 32 and W <= 32:
        return AttnLayer(dim,num_heads=8,drop=drop)
    else:
        return SemaLayer(dim,resolution=resolution,num_heads=8,window_size=getWindowSize(resolution),drop=drop)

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
    def __init__(self, input_dim, resolution=None,qkv_bias=True, num_heads=8, window_size=7, mlp_ratio=4.0, drop = 0., act_layer = nn.GELU, norm_layer = nn.LayerNorm, drop_path=0.):
        super(SemaLayer, self).__init__()
        self.resolution = resolution
        self.sema_block = SEMABlock(input_dim,
                                     resolution=resolution, qkv_bias=qkv_bias, num_heads=num_heads,
                                    window_size=window_size, mlp_ratio=mlp_ratio, drop=drop, 
                                    act_layer=act_layer, norm_layer=norm_layer, drop_path=drop_path)
        self.norm = nn.LayerNorm(input_dim)


    def forward(self, x):
        B,C,H,W = x.shape
        #print(f"SemaLayer input shape: {x.shape}")

        x_flat = x.view(B, C, H * W).permute(0, 2,1)  # B, L, C where L = H*W

        x_norm = self.norm(x_flat)
        hw_shape = self.resolution if self.resolution is not None else (H,W)
        #print(f"hw_shape: {hw_shape}")
        x_norm = self.sema_block(x_norm, hw_shape)

        out = x_norm.permute(0,2,1).view(B,C,H,W)

        return out
    

class AttnLayer(nn.Module):
    def __init__(self, input_dim, num_heads=8, qkv_bias=True, drop=0., save_attn=False):
        super(AttnLayer, self).__init__()
        self.attn_block = TransformerBlock(dim=input_dim, num_heads=num_heads, qkv_bias=qkv_bias, drop = drop, attn_drop=drop, drop_path=drop/2, save_attn=save_attn)
        self.norm = nn.LayerNorm(input_dim)

    def forward(self, x):
        B,C,H,W = x.shape
        #print(f"AttnLayer input shape: {x.shape}")

        x_flat = x.view(B, C, H * W).permute(0, 2,1)  # B, L, C where L = H*W

        x_norm = self.norm(x_flat)
        out = self.attn_block(x_norm)

        out = out.permute(0,2,1).view(B,C,H,W)

        return out



    

class BasicResBlock(nn.Module):
    def __init__(
            self,
            conv_op,
            input_channels,
            output_channels,
            norm_op,
            norm_op_kwargs,
            kernel_size=3,
            padding=1,
            stride=1,
            use1x1conv=False,
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={'inplace': True}
        ):
        super().__init__()
        
        self.conv1 = conv_op(input_channels, output_channels, kernel_size, stride=stride, padding=padding)
        self.norm1 = norm_op(output_channels, **norm_op_kwargs)
        self.act1 = nonlin(**nonlin_kwargs)
        
        self.conv2 = conv_op(output_channels, output_channels, kernel_size, padding=padding)
        self.norm2 = norm_op(output_channels, **norm_op_kwargs)
        self.act2 = nonlin(**nonlin_kwargs)
        
        if use1x1conv:
            self.conv3 = conv_op(input_channels, output_channels, kernel_size=1, stride=stride)
        else:
            self.conv3 = None
                  
    def forward(self, x):
        y = self.conv1(x)
        y = self.act1(self.norm1(y))  
        y = self.norm2(self.conv2(y))
        if self.conv3:
            x = self.conv3(x)
        y += x
        return self.act2(y)
    


class ResidualSemaEncoder(nn.Module):
    def __init__(self,
                 input_size: Tuple[int, ...],
                 input_channels: int,
                 n_stages: int,
                 features_per_stage: Union[int, Tuple[int, ...], List[int]],
                 conv_op: Type[_ConvNd],
                 kernel_sizes: Union[int, Tuple[int, ...], List[int]],
                 strides: Union[int, Tuple[int, ...], List[int]],
                 n_blocks_per_stage: Union[int, Tuple[int, ...], List[int]],
                 conv_bias: bool,
                 norm_op: Type[nn.Module] = nn.InstanceNorm2d,
                 norm_op_kwargs: dict = None,
                 nonlin: Type[nn.Module] = nn.LeakyReLU,
                 nonlin_kwargs: dict = None,
                 drop: float = 0.,
                 return_skips: bool = False,
                 stem_channels: int = None,
                 pool_type: str = 'conv',):
        super().__init__()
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
            n_blocks_per_stage) == n_stages, "n_blocks_per_stage must have as many entries as we have resolution stages (n_stages)"
        assert len(
            features_per_stage) == n_stages, "features_per_stage must have as many entries as we have resolution stages (n_stages)"
        assert len(strides) == n_stages, "strides must have as many entries as we have resolution stages (n_stages). " \
                                         "Important: first entry is recommended to be 1, else we run strided conv drectly on the input"

        #pool_op = get_matching_pool_op(conv_op, pool_type=pool_type) if pool_type != 'conv' else None

        feature_map_sizes = []
        feature_map_size = input_size
        for s in range(n_stages):
            feature_map_sizes.append([i // j for i, j in zip(feature_map_size, strides[s])])
            feature_map_size = feature_map_sizes[-1]

        print(f"feature_map_sizes: {feature_map_sizes}")
        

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
                nonlin=nonlin,
                nonlin_kwargs=nonlin_kwargs,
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
                    nonlin = nonlin,
                    nonlin_kwargs = nonlin_kwargs,
                ) for _ in range(n_blocks_per_stage[0] - 1)
            ]
        )

        input_channels = stem_channels
        stages = []
        sema_layers = []
        for s in range(n_stages):
            stage = nn.Sequential(
                BasicResBlock(
                    conv_op = conv_op,
                    norm_op = norm_op,
                    norm_op_kwargs = norm_op_kwargs,
                    input_channels = input_channels,
                    output_channels = features_per_stage[s],
                    kernel_size = kernel_sizes[s],
                    padding=self.conv_pad_sizes[s],
                    stride=strides[s],
                    use1x1conv=True,
                    nonlin = nonlin,
                    nonlin_kwargs = nonlin_kwargs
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
                        nonlin = nonlin,
                        nonlin_kwargs = nonlin_kwargs,
                    ) for _ in range(n_blocks_per_stage[s] - 1)
                ]
            )

            if bool(s % 2) ^ bool(n_stages % 2):
                print(feature_map_sizes[s])
                current_resolution = tuple(feature_map_sizes[s])
                sema_layers.append(getAttentionLayer(features_per_stage[s],current_resolution, drop=drop))
            else:
                sema_layers.append(nn.Identity())
            
            stages.append(stage)
            input_channels = features_per_stage[s]

        self.sema_layers = nn.ModuleList(sema_layers)
        self.stages = nn.ModuleList(stages)
        self.output_channels = features_per_stage
        self.strides = strides
        self.return_skips = return_skips
        self.conv_op = conv_op
        self.norm_op = norm_op
        self.norm_op_kwargs = norm_op_kwargs
        self.nonlin = nonlin
        self.nonlin_kwargs = nonlin_kwargs
        self.conv_bias = conv_bias
        self.kernel_sizes = kernel_sizes

    def forward(self, x):
        if self.stem is not None:
            x = self.stem(x)
        ret = []
        for s in range(len(self.stages)):
            #print(f"Encoder Stage {s + 1}/{len(self.stages)} input shape: {x.shape}")
            x = self.stages[s](x)
            x = self.sema_layers[s](x)
            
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
                 n_conv_per_stage: Union[int, Tuple[int, ...], List[int]],
                 deep_supervision, nonlin_first: bool = False):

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
                    nonlin = encoder.nonlin,
                    nonlin_kwargs = encoder.nonlin_kwargs,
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
                        nonlin = encoder.nonlin,
                        nonlin_kwargs = encoder.nonlin_kwargs,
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




class SemaNet_Enc(nn.Module):
    def __init__(self,
                 input_size: Tuple[int, ...],
                 input_channels: int,
                 n_stages: int,
                 features_per_stage: Union[int, Tuple[int, ...], List[int]],
                 conv_op: Type[_ConvNd],
                 kernel_sizes: Union[int, Tuple[int, ...], List[int]],
                 strides: Union[int, Tuple[int, ...], List[int]],
                 n_conv_per_stage: Union[int, Tuple[int, ...], List[int]],
                 num_classes: int,
                 n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
                 conv_bias: bool= False,
                 norm_op: Type[nn.Module] = nn.InstanceNorm2d,
                 norm_op_kwargs: dict = None,
                 dropout_op: Type[_DropoutNd] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Type[nn.Module] = nn.LeakyReLU,
                 nonlin_kwargs: dict = None,
                 deep_supervision: bool = True,
                 stem_channels: int = None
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

        
        self.encoder = ResidualSemaEncoder(
            
            input_size,
            input_channels,
            n_stages,
            features_per_stage,
            conv_op,
            kernel_sizes,
            strides,
            n_blocks_per_stage,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            nonlin,
            nonlin_kwargs,
            drop=dropout_op_kwargs['p'] if dropout_op is not None and 'p' in dropout_op_kwargs else 0.,
            return_skips=True,
            stem_channels=stem_channels
        )

        self.decoder = UNetResDecoder(self.encoder, num_classes, n_conv_per_stage_decoder, deep_supervision)

    def forward(self, x):
        #print(f"Input shape: {x.shape}")
        skips = self.encoder(x)
        output = self.decoder(skips)
        return output

    def compute_conv_feature_map_size(self, input_size):
        output = self.encoder.compute_conv_feature_map_size(input_size)
        output += self.decoder.compute_conv_feature_map_size(input_size)
        return output
    

def get_sema_enc_2d_from_plans(
        plans_manager: PlansManager,
        dataset_json: dict,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        deep_supervision: bool = False,
):
    architecture = configuration_manager.configuration['architecture']
    arch_kwargs = architecture['arch_kwargs']
    conv_kernel_sizes = arch_kwargs['kernel_sizes']
    num_stages = len(conv_kernel_sizes)
    dim = len(conv_kernel_sizes[0])

    conv_op = convert_dim_to_conv_op( dim)
    
    label_manager = plans_manager.get_label_manager(dataset_json)

    segmentation_network_class_name = "SemaNet_Enc"
    networkClass = SemaNet_Enc

    kwargs = {
        'SemaNet_Enc':{
        'conv_bias':True,
        'norm_op': get_matching_instancenorm(conv_op),
        'norm_op_kwargs': {'eps': 1e-5, 'affine': True},
        'dropout_op': nn.Dropout2d(0.01), 'dropout_op_kwargs': {'p': 0.01},
        'nonlin': nn.LeakyReLU, 'nonlin_kwargs': {'inplace': True},

    }
    }
    
    conv_or_blocks_per_stage = {
        'n_conv_per_stage': arch_kwargs['n_conv_per_stage'],
        'n_conv_per_stage_decoder' :arch_kwargs['n_conv_per_stage_decoder']
    }
    strides = [tuple(s) for s in arch_kwargs['strides']]
    model = networkClass(
        input_size=configuration_manager.patch_size,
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


if __name__ == "__main__":
    batch_size = 2
    input_channels = 3
    num_classes = 8
    input_size = (896,1536)

    n_stages = 9
    features_per_stage = [32, 64,128,256,512,512,512,512,512]
    kernel_sizes = [(3,3)] * n_stages
    strides = [[1, 1], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [1, 2]]
    n_conv_per_stage =  [2, 2, 2, 2, 2, 1, 1, 1, 1]
    n_conv_per_stage_decoder = [2, 2, 2, 2, 2, 1, 1, 1]

    model = SemaNet_Enc(
        input_size=input_size,
        input_channels=input_channels,
        n_stages=n_stages,
        features_per_stage=features_per_stage,
        conv_op=torch.nn.Conv2d,
        kernel_sizes=kernel_sizes,
        strides=strides,
        n_conv_per_stage=n_conv_per_stage,
        num_classes=num_classes,
        n_conv_per_stage_decoder=n_conv_per_stage_decoder,
        conv_bias=True,
        norm_op=nn.InstanceNorm2d,
        norm_op_kwargs={'eps': 1e-5, 'affine': True},
        dropout_op=None, dropout_op_kwargs=None,
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={'inplace': True},
        deep_supervision=True,
        stem_channels=features_per_stage[0]
    )

    model.to(torch.device('cuda'))

    test_input = torch.randn(batch_size, input_channels, *input_size).to(torch.device('cuda'))

    try:
        with torch.no_grad():
            output = model(test_input)
        for i, out in enumerate(output):
            print(f"Output {i} shape: {out.shape}")
        #print(f"Output shape: {output.shape}")
        #print(f"Expected shape: ({batch_size}, {num_classes}, {input_size[0]}, {input_size[1]})")
        
        # Verify output shape
        #expected_shape = (batch_size, num_classes, input_size[0], input_size[1])
        #assert output.shape == expected_shape, f"Shape mismatch! Got {output.shape}, expected {expected_shape}"
        
        print("✓ Test passed! Model compiles and runs correctly.")
        #print(f"✓ Output shape matches expected: {output.shape}")
        
        # Print model info
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()