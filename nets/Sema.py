import torch
import torch.nn as nn 
import torch.nn.functional as F
from nnunetv2.utilities.rope import RotaryEmbedding
from timm.layers import DropPath, to_2tuple, trunc_normal_
import torch.utils.checkpoint as checkpoint
import math

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim=None, hidden_dim=None, act = nn.GELU,drop = 0.):
        super(MLP, self).__init__()
        output_dim = output_dim or input_dim
        hidden_dim = hidden_dim or input_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.act = act()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0,dilations=1,norm=nn.BatchNorm2d, groups=1, act=nn.GELU, drop=0.,bias = True):
        super(ConvLayer, self).__init__()
        self.dropout = nn.Dropout2d(drop,inplace = False) if drop > 0 else None
        self.conv = nn.Conv2d(in_channels,
                              out_channels,
                              kernel_size=(kernel_size,kernel_size),
                              stride=(stride,stride),
                              padding=(padding,padding),
                              dilation=(dilations,dilations),
                              groups=groups,
                              bias = bias)
        self.norm = norm(out_channels) if norm else None
        self.act = act() if act else None

    def forward(self, x):
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        return x
    

class RoPE(nn.Module):
    def __init__(self, shape, base = 10000):
        super(RoPE, self).__init__()

        channel_dims, feature_dim = shape[:-1], shape[-1]
        k_max = feature_dim // (2 * len(channel_dims))

        assert feature_dim *k_max == 0


        theta_ks = 1 / (base ** (torch.arange(0, k_max, dtype=torch.float32) / k_max))
        angles = torch.cat([t.unsqueeze(-1) * theta_ks for t in torch.meshgrid([torch.arange(d) for d in channel_dims], indexing='ij')], dim=-1)


        # rotations
        rotations_re = torch.cos(angles).unsqueeze(-1)  # [d1, d2, ..., dk, k_max, 1]
        rotations_im = torch.sin(angles).unsqueeze(-1)  # [d1, d2, ..., dk, k_max, 1]
        rotations = torch.cat([rotations_re, rotations_im], dim=-1)  # [d1, d2, ..., dk, k_max, 2]
        self.register_buffer('rotations', rotations)


    def forward(self, x):
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        
        x = torch.view_as_complex(x)  
        pe_x = torch.view_as_complex(self.rotations) * x
        return torch.view_as_real(pe_x).flatten(-2)



class LePEAttention(nn.Module):
    def __init__(self, dim, resolution, idx, num_heads=8, window_size=7,dim_out = None, attn_drop = 0., proj_drop = 0., qk_scale=None):
        super(LePEAttention, self).__init__()
        self.dim = dim 
        self.dim_out = dim_out or dim
        self.resolution = resolution
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.window_size = window_size
        self.scale = qk_scale or head_dim ** -0.5

        if idx == -1:
            H_sp, W_sp = self.resolution, self.resolution
        elif idx == 0:
            H_sp, W_sp = self.resolution, self.window_size
        elif idx == 1:
            H_sp, W_sp = self.resolution, self.window_size
        else:
            print ('Error: idx should be -1, 0, or 1')
            exit(0)

        self.H_sp = H_sp
        self.W_sp = W_sp

        stride = 1
        self.get_v = nn.Conv2d(dim,dim_out, kernel_size = 3, stride = stride, padding = 1, groups = dim)

        self.attn_drop = nn.Dropout(attn_drop)

    def im2cswin(self,x):
        B,N,C = x.shape
        H = W = int(math.sqrt(N))
        x = x.transpose(-2,-1).contiguous().view(B,C,H,W)
        x= img2windows(x, self.H_sp, self.W_sp)
        x = x.reshape(-1, self.H_sp * self.W_sp, self.num_heads,  C // self.num_heads).permute(0, 2, 1, 3).contiguous()
        return x


    def get_lepe(self,x,func):
        B, N, C = x.shape
        H = W = int(math.sqrt(N))
        x = x.transpose(-2, -1).contiguous().view(B, C, H, W)

        H_sp, W_sp = self.H_sp, self.W_sp
        x = x.view(B, C, H // H_sp, H_sp, W // W_sp, W_sp)
        x = x.permute(0, 2, 4, 1,3,5).contiguous().reshape(-1, C,H_sp, W_sp)

        lepe = func(x)
        lepe = lepe.reshape(-1, self.num_heads, C // self.num_heads, self.H_sp * self.W_sp).permute(0, 1,3, 2).contiguous()


        return x, lepe
    def forward(self, qkv):
        """
        x: B L C
        """
        q,k,v = qkv[0], qkv[1], qkv[2]

        H = W = self.resolution
        B, L, C = q.shape

        assert L == H * W, f"Input sequence length {L} does not match expected size {H * W}."

        q = self.im2cswin(q)
        k = self.im2cswin(k)
        v, lepe = self.get_lepe(v, self.get_v)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        attn = F.softmax(attn, dim=-1, dtype = attn.dtype)
        attn = self.attn_drop(attn)

        x = (attn @ v) + lepe
        x = x.transpose(1,2).reshape(-1, self.H_sp * self.W_sp, C)

        x = window2img(x,self.H_sp, self.W_sp,H,W).view(B,-1,C)

        return x

class SemaAttention(nn.Module):
    def __init__(self, dim, resolution=None, qkv_bias=True, num_heads=8,window_size=7):
        super(SemaAttention, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.qk = nn.Linear(dim, dim * 2, bias=qkv_bias)  # Q and K
        self.v = nn.Linear(dim, dim, bias=qkv_bias)  # V
        self.dropout = nn.Dropout(0.05)
        self.window_size = window_size
        if resolution is not None:
            self.ndim = len(resolution)
        else:
            self.ndim = 2
        self.resolution = resolution 
        self.rope = RotaryEmbedding(dim // num_heads, theta=10000)

        if self.ndim == 2:
            self.lepe_conv = nn.Conv2d(dim,dim, kernel_size=3, padding=1, groups=dim)
        elif self.ndim == 3:
            self.lepe_conv = nn.Conv3d(dim,dim, kernel_size=3, padding=1, groups=dim)
        self.sigmoid = nn.Sigmoid()

    def partition_windows(self,x,resolution = None):

        B,L,C = x.shape
        H = self.resolution[0]
        W = self.resolution[1]

        assert L == H * W, f"Input sequence length {L} does not match expected size {H * W}."


        x = x.view(B, H // self.window_size, self.window_size, W // self.window_size, self.window_size,C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, self.window_size * self.window_size, C)
        
        return x
    
    def unpartition_windows(self,x,window_size,H,W):
        B_w, L_w, C = x.shape
        B = B_w // (H // window_size * W // window_size)

        x = x.view(B, H // window_size, W // window_size, window_size, window_size, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, C)
        x = x.view(B,H,W,C)
        x = x.view(B,H*W, C)

        return x
    

    def compute_lepe(self, v):
        """
        Compute LePE (Locally Enhanced Positional Encoding)
        """
        B, L, C = v.shape
        H = W = int(math.sqrt(L))
        
        # Reshape to spatial format for convolution
        v_spatial = v.transpose(-2, -1).contiguous().view(B, C, H, W)
        
        # Apply depthwise convolution
        lepe = self.lepe_conv(v_spatial)
        
        # Reshape back to sequence format
        lepe = lepe.view(B, C, H * W).transpose(-2, -1)
        
        return lepe
    
    def forward(self, x):
        if self.ndim == 2:
            return self._forward_2d(x)
        elif self.ndim == 3:
            return self._forward_3d(x)

    def _forward_2d(self, x):
        """
        x: B, L, C where L = H*W (flattened spatial dimensions)
        """
        B, L, C = x.shape
 
        head_dim = C // self.num_heads

        if self.resolution is None:
            H = W = int(math.sqrt(L))
            self.resolution = (H, W)
        else:
            H, W = self.resolution
        assert L == H * W, f"Input sequence length {L} does not match expected size {H * W}."
        # 1. Generate Q, K, V
        qk = self.qk(x).reshape(B,L,2,C).permute(2,0,1,3)
        q, k = qk[0], qk[1]  # B, L, C
        v = self.v(x)  # B, L, C



        

        
        # 2. Divide into windows
        q = q.view(B,
                   self.resolution[0] // self.window_size,
                   self.window_size,
                   self.resolution[1] // self.window_size,
                   self.window_size,
                   self.num_heads,
                   head_dim).permute(0, 1, 3, 2, 4, 5, 6).contiguous().view(-1, self.window_size * self.window_size, self.num_heads, head_dim)
        k = k.view(B,
                   self.resolution[0] // self.window_size,
                   self.window_size,
                   self.resolution[1] // self.window_size,
                   self.window_size,
                   self.num_heads,
                   head_dim).permute(0, 1, 3, 2, 4, 5, 6).contiguous().view(-1, self.window_size * self.window_size, self.num_heads, head_dim)
        
        q = self.rope.rotate_queries_or_keys(q.permute(0,2,1,3)).permute(0,2,1,3)  
        k = self.rope.rotate_queries_or_keys(k.permute(0,2,1,3)).permute(0,2,1,3)

        v = v.view(B,
                   self.resolution[0] // self.window_size,
                   self.window_size,
                   self.resolution[1] // self.window_size,
                   self.window_size,
                   self.num_heads,
                   head_dim).permute(0, 1, 3, 2, 4, 5, 6).contiguous().view(-1, self.window_size * self.window_size, self.num_heads, head_dim)


        

        
        # Compute window attention
        scores = torch.einsum("blhe,bshe->bhls", q, k)  # B_w, num_heads, L_w, L_w
        scale = 1/head_dim**0.5
        scores = self.dropout(torch.softmax(scores * scale, dim=-1))  # B_w, num_heads, L_w, L_w
        scores = torch.einsum("bhls,bshd->blhd", scores, v)  # B_w, num_heads, L_w, head_dim
        

        scores= scores.view(B,
                            self.resolution[0] // self.window_size,
                            self.resolution[1] // self.window_size,
                            self.window_size,
                            self.window_size,
                            self.num_heads,
                            head_dim).permute(0, 1, 3, 2, 4, 5, 6).contiguous().reshape(B,L,C)
        
        v = v.view(B,
                   self.resolution[0] // self.window_size,
                   self.resolution[1] // self.window_size,
                   self.window_size,
                   self.window_size,
                   self.num_heads,
                   head_dim).permute(0, 1, 3, 2, 4, 5, 6).contiguous().reshape(B,self.resolution[0],self.resolution[1],C).permute(0,3,1,2)
        

        # 5. Compute LePE
        scores = scores + self.lepe_conv(v).permute(0,2,3,1).reshape(B,L,C)  # B, L, C

        # 6. Compute average V along sequence dimension
        VA = torch.mean(v.permute(0,2,3,1).reshape(B,L,C), dim=1,keepdim=True)     
        # 7. Combine and project output
        output = scores + VA  # B, L, hidden_dim

        return output
    
    def _forward_3d(self, x):
        B,L,C = x.shape
        head_dim = C // self.num_heads
        D,H,W = self.resolution

        assert L == D * H * W, f"Input sequence length {L} does not match expected size {D * H * W}."

        # 1. Generate Q, K, V
        qk = self.qk(x).reshape(B, L, 2, C).permute(2, 0, 1, 3)
        q, k = qk[0], qk[1]  # B, L, C
        v = self.v(x)  # B, L, C

        # 2. Divide into 3D windows
        q = q.view(B,
                D // self.window_size,
                self.window_size,
                H // self.window_size,
                self.window_size,
                W // self.window_size,
                self.window_size,
                self.num_heads,
                head_dim).permute(0, 1, 3, 5, 2, 4, 6, 7, 8).contiguous().view(-1, self.window_size**3, self.num_heads, head_dim)
        
        k = k.view(B,
                D // self.window_size,
                self.window_size,
                H // self.window_size,
                self.window_size,
                W // self.window_size,
                self.window_size,
                self.num_heads,
                head_dim).permute(0, 1, 3, 5, 2, 4, 6, 7, 8).contiguous().view(-1, self.window_size**3, self.num_heads, head_dim)

        # Apply RoPE to Q and K
        q = self.rope.rotate_queries_or_keys(q.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        k = self.rope.rotate_queries_or_keys(k.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)

        v = v.view(B,
                D // self.window_size,
                self.window_size,
                H // self.window_size,
                self.window_size,
                W // self.window_size,
                self.window_size,
                self.num_heads,
                head_dim).permute(0, 1, 3, 5, 2, 4, 6, 7, 8).contiguous().view(-1, self.window_size**3, self.num_heads, head_dim)

        # 3. Compute window attention
        scores = torch.einsum("blhe,bshe->bhls", q, k)  # B_w, num_heads, L_w, L_w
        scale = 1 / head_dim**0.5
        scores = self.dropout(torch.softmax(scores * scale, dim=-1))
        scores = torch.einsum("bhls,bshd->blhd", scores, v)  # B_w, L_w, num_heads, head_dim

        # 4. Reshape back to original format
        scores = scores.view(B,
                            D // self.window_size,
                            H // self.window_size,
                            W // self.window_size,
                            self.window_size,
                            self.window_size,
                            self.window_size,
                            self.num_heads,
                            head_dim).permute(0, 1, 4, 2, 5, 3, 6, 7, 8).contiguous().reshape(B, L, C)

        # 5. Prepare V for LePE computation
        v_for_lepe = v.view(B,
                        D // self.window_size,
                        H // self.window_size,
                        W // self.window_size,
                        self.window_size,
                        self.window_size,
                        self.window_size,
                        self.num_heads,
                        head_dim).permute(0, 1, 4, 2, 5, 3, 6, 7, 8).contiguous().reshape(B, D, H, W, C).permute(0, 4, 1, 2, 3)

        # 6. Compute LePE using 3D convolution
        scores = scores + self.lepe_conv(v_for_lepe).permute(0, 2, 3, 4, 1).reshape(B, L, C)

        # 7. Compute average V along sequence dimension
        VA = torch.mean(v_for_lepe.permute(0, 2, 3, 4, 1).reshape(B, L, C), dim=1, keepdim=True)

        # 8. Combine and return output
        output = scores + VA  # B, L, C

        return output
    def extra_repr(self):
        return f"dim={self.dim}, num_heads={self.num_heads}, window_size={self.window_size}"
    

    def flops(self,L):
        # Calculate FLOPs for 1 window with token length of N

        flops = 0

        flops += self.num_heads *L * (self.dim // self.num_heads) * L  # QK

        flops += self.num_heads * L * L * (self.dim // self.num_heads)  # Attention

        flops += 2 * L * self.dim


class SEMABlock(nn.Module):
    def __init__(self, dim, resolution=None, qkv_bias=True, num_heads=8, window_size=7, mlp_ratio=4.0, drop = 0., act_layer = nn.GELU, norm_layer = nn.LayerNorm, drop_path=0.):
        super(SEMABlock, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio
        self.resolution = resolution

        self.ndim = len(resolution) if resolution is not None else 2

        if self.ndim == 2:
            self.cpe1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
            self.dwc = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
            self.cpe2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        
        elif self.ndim == 3:
            self.cpe1 = nn.Conv3d(dim, dim, kernel_size=3, padding=1, groups=dim)
            self.dwc = nn.Conv3d(dim, dim, kernel_size=3, padding=1, groups=dim)
            self.cpe2 = nn.Conv3d(dim, dim, kernel_size=3, padding=1, groups=dim)
        else:
            raise NotImplementedError("Only 2D and 3D are supported")
        self.norm1 = norm_layer(dim)
        self.in_proj = nn.Linear(dim, dim, bias=True)
        self.act_proj = nn.Linear(dim, dim, bias=True)
        self.act = nn.SiLU()
        self.attn = SemaAttention(dim, resolution=self.resolution, qkv_bias=qkv_bias, num_heads=num_heads, window_size=window_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.out_proj = nn.Linear(dim, dim, bias=True)
        
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(dim, hidden_dim=int(dim * mlp_ratio), act=act_layer, drop=drop)

    def padding(self,x, hw_shape = None):
        B,L,C = x.shape
        if hw_shape is None:
            if self.ndim == 2:
                H = W = int(math.sqrt(L))
            elif self.ndim == 3:
                H = W = int(math.cbrt(L))
        self.attn.resolution = hw_shape
        if self.ndim == 2:
            H,W = hw_shape
            x = x.view(B,H,W,C)
            pad_input = (H % self.window_size) or (W % self.window_size)
            if pad_input:
                pad_l = pad_t = 0
                pad_r = (self.window_size - W % self.window_size) % self.window_size
                pad_b = (self.window_size - H % self.window_size) % self.window_size
                x = F.pad(x, (0,0,pad_l, pad_r, pad_t, pad_b))

            _, Hp, Wp, _ = x.shape
            return x.reshape(B, Hp * Wp, C), [Hp, Wp]
        elif self.ndim == 3:
            D,H,W = hw_shape
            x = x.view(B,D,H,W,C)
            pad_input = (D % self.window_size) or (H % self.window_size) or (W % self.window_size)
            if pad_input:
                pad_l = pad_t = pad_f = 0
                pad_r = (self.window_size - W % self.window_size) % self.window_size
                pad_b = (self.window_size - H % self.window_size) % self.window_size
                pad_bk = (self.window_size - D % self.window_size) % self.window_size
                x = F.pad(x, (0,0,pad_l, pad_r, pad_t, pad_b, pad_f, pad_bk))
            _, Dp, Hp, Wp, _ = x.shape
            return x.reshape(B, Dp * Hp * Wp, C), [Dp, Hp, Wp]
    def forward(self, x,hw_shape = None):

        if self.ndim == 2:
            return self._forward_2d(x,hw_shape)
        elif self.ndim == 3:
            return self._forward_3d(x,hw_shape)
        
    def _forward_2d(self, x, hw_shape):
        try:
            B, L, C = x.shape
        except:
            raise ValueError("Input tensor must be of shape (B, L, C) but has shape {}".format(x.shape))
        H, W = hw_shape
        assert L == H * W, f"Input sequence length {L} does not match expected size {H * W}."
        
        #print(x.shape)
        x, padded_shape = self.padding(x, hw_shape = hw_shape)
        B, L, C = x.shape
        #print(x.shape)
        H, W = padded_shape
        x = x + self.cpe1(x.reshape(B,H,W,C).permute(0,3,1,2)).flatten(2).permute(0,2,1)

        shortcut = x

        x = self.norm1(x)
        act_res = self.act(self.act_proj(x))
        x = self.in_proj(x).view(B,H,W,C)
        x = self.act(self.dwc(x.permute(0,3,1,2))).permute(0,2,3,1).view(B,L,C)

        # Linear Attention
        x = self.attn(x)

        x = self.out_proj(x * act_res)
        x = shortcut + self.drop_path(x)

        x = x + self.cpe2(x.reshape(B,H,W,C).permute(0,3,1,2)).flatten(2).permute(0,2,1)

        #if ho!= H or wo != W:
        #    x = x.view(B,H,W,C)[:,:ho,:wo,:].contiguous().view(B,ho*wo,C)
        
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x 
    
    def _forward_3d(self, x, hw_shape):
        B,L,C = x.shape
        D, H, W = hw_shape
        assert L == D * H * W, f"Input sequence length {L} does not match expected size {D * H * W}."
        x, padded_shape = self.padding(x, hw_shape = hw_shape)
        D,H,W = padded_shape

        x = x + self.cpe1(x.reshape(B,D,H,W,C))

        shortcut = x
        x = self.norm1(x)
        act_res = self.act(self.act_proj(x))

        x = self.in_proj(x).view(B,D,H,W,C)
        x = self.act(self.dwc(x.permute(0,4,1,2,3))).permute(0,2,3,4,1).view(B,L,C)

        x = self.attn(x)

        x = self.out_proj(x * act_res)
        x = shortcut + self.drop_path(x)

        x = x + self.cpe2(x.reshape(B,D,H,W,C)).permute(0,4,1,2,3).flatten(2).permute(0,2,1)

        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
    
    def extra_repr(self):
        return f"dim={self.dim}, resolution={self.resolution}, num_heads={self.num_heads}, window_size={self.window_size}, mlp_ratio={self.mlp_ratio}"
    
    def flops(self):
        flops = 0 
        H, W = self.resolution

        nW = H*W / self.window_size**2

        flops += nW * self.attn.flops(self.window_size**2)  # Attention

        flops += 2 * H * W * self.dim  

        return flops
    

class PatchMerging(nn.Module):
    r""" Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
    """

    def __init__(self, resolution, dim, ratio=4.0):
        super().__init__()
        self.resolution = resolution
        self.dim = dim
        in_channels = dim
        out_channels = 2 * dim
        self.conv = nn.Sequential(
            ConvLayer(in_channels, int(out_channels * ratio), kernel_size=1, norm=None),
            ConvLayer(int(out_channels * ratio), int(out_channels * ratio), kernel_size=3, stride=2, padding=1, groups=int(out_channels * ratio), norm=None),
            ConvLayer(int(out_channels * ratio), out_channels, kernel_size=1, act_func=None)
        )

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        # assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."
        x = self.conv(x.reshape(B, H, W, C).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)
        return x
    

class BasicLayer(nn.Module):
    """ A basic SEMA layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size=7, mlp_ratio=4., qkv_bias=True, drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList([
            SEMABlock(dim=dim, input_resolution=input_resolution, num_heads=num_heads, window_size=window_size,
                      mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop,
                      drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path, norm_layer=norm_layer)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"
    
    def flops(self):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        return flops

class Stem(nn.Module):
    r""" Stem

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.conv1 = ConvLayer(in_chans, embed_dim // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.conv2 = nn.Sequential(
            ConvLayer(embed_dim // 2, embed_dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            ConvLayer(embed_dim // 2, embed_dim // 2, kernel_size=3, stride=1, padding=1, bias=False, act_func=None)
        )
        self.conv3 = nn.Sequential(
            ConvLayer(embed_dim // 2, embed_dim * 4, kernel_size=3, stride=2, padding=1, bias=False),
            ConvLayer(embed_dim * 4, embed_dim, kernel_size=1, bias=False, act_func=None)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.conv1(x)
        x = self.conv2(x) + x
        x = self.conv3(x)
        out_size = (x.shape[2], x.shape[3])
        x = x.flatten(2).transpose(1, 2)
        return x, out_size










def img2windows(img, H_sp, W_sp):
    """
    img: B C H W
    """
    B, C, H, W = img.shape
    img_reshape = img.view(B, C, H // H_sp, H_sp, W // W_sp, W_sp)
    img_perm = img_reshape.permute(0, 2, 4, 3, 5, 1).contiguous().reshape(-1, H_sp* W_sp, C)
    return img_perm

def window2img(windows, H_sp, W_sp, H, W):
    B = int(windows.shape[0] / (H // H_sp * W // W_sp))

    img = windows.view(B, H // H_sp, W // W_sp, H_sp, W_sp, -1).permute(0, 1,3, 2, 4,5).contiguous().view(B,H,W,-1)

    return img




