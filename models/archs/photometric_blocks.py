import torch
import torch.nn as nn
import torch.nn.functional as F

from models.archs.base_arch import DepthwiseConv, LayerNorm2d, SimpleGate


class DynamicNAFBlock(nn.Module):
    """
    NAF-style block with FiLM modulation on both residual branches.
    """
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand

        # branch 1
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_channel, 1, 1, 0, bias=True)
        self.conv2 = DepthwiseConv(dw_channel, 3, 1, 1)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, 1, 1, 0, bias=True),
        )
        self.conv3 = nn.Conv2d(dw_channel // 2, c, 1, 1, 0, bias=True)
        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        # branch 2 (FFN)
        ffn_channel = FFN_Expand * c
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_channel, 1, 1, 0, bias=True)
        self.sg2 = SimpleGate()
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, 1, 1, 0, bias=True)
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

    def forward(self, x, beta_map, gamma_map):
        # branch 1
        y = self.norm1(x)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.sg(y)                      # (B, dw//2, H, W)
        y = y * self.sca(y)
        y = self.conv3(y)
        y = self.dropout1(y)
        y = x + y * beta_map                # FiLM1

        # branch 2
        z = self.conv4(self.norm2(y))
        z = self.sg2(z)
        z = self.conv5(z)
        z = self.dropout2(z)
        out = y + z * gamma_map             # FiLM2
        return out


class CrossAttention(nn.Module):
    def __init__(self, in_channels, head_count=4):
        super().__init__()
        self.head_count = head_count
        self.head_dim = in_channels // head_count

        self.query_proj = nn.Conv2d(in_channels, in_channels, 1)
        self.key_proj = nn.Conv2d(in_channels, in_channels, 1)
        self.value_proj = nn.Conv2d(in_channels, in_channels, 1)

        self.out_proj = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, inp_feat, guide_feat):
        B, C, H, W = inp_feat.shape

        # Query from input feature
        query = self.query_proj(inp_feat).view(B, self.head_count, self.head_dim, H * W).permute(0, 1, 3, 2) # (B, h, N, d)
        # Key, Value from guide feature
        guide_H, guide_W = guide_feat.shape[2:]
        key = self.key_proj(guide_feat).view(B, self.head_count, self.head_dim, guide_H * guide_W) # (B, h, d, M)
        value = self.value_proj(guide_feat).view(B, self.head_count, self.head_dim, guide_H * guide_W).permute(0, 1, 3, 2) # (B, h, M, d)

        # (B, h, N, d) @ (B, h, d, M) -> (B, h, N, M)
        attention_scores = torch.matmul(query, key) / (self.head_dim ** 0.5)
        attention_weights = F.softmax(attention_scores, dim=-1)

        # (B, h, N, M) @ (B, h, M, d) -> (B, h, N, d)
        attended_feat = torch.matmul(attention_weights, value)

        attended_feat = attended_feat.permute(0, 1, 3, 2).contiguous().view(B, C, H, W)

        return self.out_proj(attended_feat)


