# Adapted from yudingchuan/OMDNet, revision 4d0656b36b488c6acffe7fd0057bffa811d9d199.
# layers.py normalization/NAF and deblur_model.py RMSNorm/DTAM retained verbatim.
import torch
import torch.nn as nn
import math
from einops import rearrange
import numbers
from einops import rearrange



##########################################################################
## Layer Norm

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)  # to tuple
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, bias = False):
        super(LayerNorm, self).__init__()
        if bias:
            self.body = WithBias_LayerNorm(dim)
        else:
            self.body = BiasFree_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)
    



class BasicConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2
        layers = list()
        if transpose:
            padding = kernel_size // 2 - 1
            layers.append(
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(
                nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.GroupNorm(out_ch // 4, out_ch))
        if relu:
            layers.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm=False):
        super(ResBlock, self).__init__()
        self.res = nn.Sequential(
            BasicConv(in_ch, out_ch, kernel_size=3, stride=1, relu=True, norm=norm),
            BasicConv(out_ch, out_ch, kernel_size=3, stride=1, relu=False, norm=norm)
        )

    def forward(self, x):
        return self.res(x) + x


# *******************************
class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2
class LayerNormFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        N, C, H, W = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, C, 1, 1) * y + bias.view(1, C, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps

        N, C, H, W = grad_output.size()
        y, var, weight = ctx.saved_variables
        g = grad_output * weight.view(1, C, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)

        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1. / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return gx, (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0), grad_output.sum(dim=3).sum(dim=2).sum(
            dim=0), None
        
class LayerNorm2d(nn.Module):

    def __init__(self, channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.register_parameter('weight', nn.Parameter(torch.ones(channels)))
        self.register_parameter('bias', nn.Parameter(torch.zeros(channels)))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)
    
class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel,
                               bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        
        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp

        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)

        x = self.dropout1(x)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)

        x = self.dropout2(x)

        return y + x * self.gamma

class RMSNormPerHead(nn.Module):
    """RMS normalization applied per attention head on channel axis (without bias)."""
    def __init__(self, num_heads, head_channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.num_heads = num_heads
        self.head_channels = head_channels  # number of channels per head (2*c if V is 2c)
        self.weight = nn.Parameter(torch.ones(num_heads, head_channels))

    def forward(self, x):  
        # x: [B, H, 2c, N] or [B, H, 2c, H, W]
        B, H, C2, *rest = x.shape
        x_flat = x.view(B, H, C2, -1)  # flatten spatial dimensions
        x_norm = x_flat * torch.rsqrt(x_flat.pow(2).mean(dim=2, keepdim=True) + self.eps)
        x_norm = x_norm * self.weight.view(1, H, C2, 1)  # apply learnable per-head scale
        return x_norm.view(B, H, C2, *rest)

# def _lambda_schedule(l, base=0.8):
#     # Default λ initialization from paper: λ_init = 0.8 - 0.6 * exp(-0.3*(l-1))
#     return float(0.8 - 0.6 * math.exp(-0.3 * (l - 1)))

class DTAM(nn.Module):
    """
    Differential Transposed Attention Module.
    
    Key points:
      - Split Q/K into two parts (Q1,K1) and (Q2,K2), compute transposed attention separately, then subtract with λ scaling.
      - V has 2C channels
      - λ is reparameterized as λ = exp(λq1·λk1) - exp(λq2·λk2) + λ_init (shared across heads in the same layer).
      - Each head output is normalized with head-wise RMSNorm and multiplied by (1 - λ_init) to stabilize gradient.
    """
    def __init__(self, channels, num_heads=2, layer_index=1, dw_kernel=3):
        super().__init__()
        assert channels % num_heads == 0, "Channels must be divisible by num_heads"
        self.C = channels
        self.num_heads = num_heads
        self.c = channels // num_heads  # channels per head
        pad = dw_kernel // 2
        self.temperature1 = nn.Parameter(torch.ones(num_heads, 1, 1)/math.sqrt(self.c)) 
        self.temperature2 = nn.Parameter(torch.ones(num_heads, 1, 1)/math.sqrt(self.c)) 

        self.norm = LayerNorm(self.C, False)

        # Pointwise 1x1 convolution for Q, K, V
        self.q_pw = nn.Conv2d(self.C, 2*self.C, 1, bias=False)
        self.k_pw = nn.Conv2d(self.C, 2*self.C, 1, bias=False)
        self.v_pw = nn.Conv2d(self.C, 2*self.C, 1, bias=False)

        # Depthwise 3x3 convolution for local context (applied after 1x1)
        self.q_dw = nn.Conv2d(2*self.C, 2*self.C, dw_kernel, padding=pad, groups=2*self.C, bias=False)
        self.k_dw = nn.Conv2d(2*self.C, 2*self.C, dw_kernel, padding=pad, groups=2*self.C, bias=False)
        self.v_dw = nn.Conv2d(2*self.C, 2*self.C, dw_kernel, padding=pad, groups=2*self.C, bias=False)

        # RMSNorm applied per head on 2c channels
        self.head_norm = RMSNormPerHead(num_heads=self.num_heads, head_channels=2*self.c)

        # Output projection W_o: 2C -> C (maps concatenated heads back to original channels)
        self.proj_out = nn.Conv2d(2*self.C, self.C, 1, bias=False)

        # λ reparameterization (shared across heads; vector length = c)
        # self.lq1 = nn.Parameter(torch.zeros(self.c))
        # self.lk1 = nn.Parameter(torch.zeros(self.c))
        # self.lq2 = nn.Parameter(torch.zeros(self.c))
        # self.lk2 = nn.Parameter(torch.zeros(self.c))
        self.lq1 = nn.Parameter(torch.zeros(self.c, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lk1 = nn.Parameter(torch.zeros(self.c, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lq2 = nn.Parameter(torch.zeros(self.c, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lk2 = nn.Parameter(torch.zeros(self.c, dtype=torch.float32).normal_(mean=0, std=0.1))
        

        # initial λ value
        lam_init = 0.8
        self.register_buffer("lambda_init", torch.tensor(lam_init, dtype=torch.float32))

        # fixed factor (1 - λ_init) applied after RMSNorm to stabilize gradient
        self.register_buffer("one_minus_lambda_init", torch.tensor(1.0 - lam_init, dtype=torch.float32))

        self.logit_scale = nn.Parameter(torch.zeros(1))

    def _lambda_scalar(self):
        # λ = exp(λq1·λk1) - exp(λq2·λk2) + λ_init
        a = torch.exp(torch.sum(self.lq1 * self.lk1))
        b = torch.exp(torch.sum(self.lq2 * self.lk2))
        return a - b + self.lambda_init

    def forward(self, x):  # x: [B,C,H,W]
        B, C, H, W = x.shape
        N = H * W
        
        x_ = x
        x = self.norm(x)

        # Compute Q, K, V with local context (pointwise -> depthwise)
        q = self.q_dw(self.q_pw(x))  # [B,2C,H,W]
        k = self.k_dw(self.k_pw(x))
        v = self.v_dw(self.v_pw(x))  # [B,2C,H,W]

        # Reshape to separate heads
        q_all = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads) # [B,head,2c,N] 
        k_all = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads) # [B,head,2c,N]
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads) # [B,head,2c,N]

        # Split Q/K into two halves per head for differential attention
        q1, q2 = torch.split(q_all, self.c, dim=2)  # [B,Hd,c,N] x2
        k1, k2 = torch.split(k_all, self.c, dim=2)  # [B,Hd,c,N] x2

        # Compute channel-wise attention
        attn1 = torch.softmax((q1 @ k1.transpose(-2, -1)) * self.temperature1, dim=-1)
        attn2 = torch.softmax((q2 @ k2.transpose(-2, -1)) * self.temperature2, dim=-1)

        lam = self._lambda_scalar()
        attn = attn1 - lam * attn2  # differential attention

        v1, v2 = torch.split(v, self.c, dim=2)
        y1 = attn @ v1 # apply attention to V: [B,head,c,N]
        y2 = attn @ v2

        y = torch.cat([y1, y2], dim=2)

        # Head-wise RMSNorm followed by (1 - λ_init) scaling to stabilize gradients
        y = self.head_norm(y) * self.one_minus_lambda_init 

        # reshape back to [B,C,H,W] and apply output projection
        y = rearrange(y, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=H, w=W)
        out = self.proj_out(y)

        return out + x_
    
