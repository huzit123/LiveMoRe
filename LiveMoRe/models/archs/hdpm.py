"""HVI Dual-branch Photometric Modulation (Sec. 4.3)."""
import torch
from torch import nn
from torch.nn import functional as F

from .photometric_blocks import CrossAttention, DynamicNAFBlock
from models.archs.hvi_transform import RGBHVI


class HDPM(nn.Module):
    def __init__(self, input_channel=128, width=128, branch_channels=64,
                 condition_channels=16, blk_num=4, hvi_k=0.2):
        super().__init__()
        if min(input_channel, width, branch_channels, condition_channels, blk_num) < 1:
            raise ValueError('HDPM channel counts and block count must be positive')
        if input_channel % 4:
            raise ValueError('HDPM attention channels must be divisible by four')
        self.hvi = RGBHVI(hvi_k)  # Fixed exponent, as in Eq. (4).
        self.padder_size = 8
        self.intensity_encoder = self._encoder(1, condition_channels)
        # Like CIDNet, the color encoder reads H,V,I (not H,V alone).
        self.condition_encoder = self._encoder(3, condition_channels)
        self.intensity_intro = nn.Conv2d(input_channel + 1, branch_channels, 3, padding=1)
        self.color_intro = nn.Conv2d(input_channel + 3, branch_channels, 3, padding=1)
        self.intensity_map_head = self._self_head(input_channel, condition_channels, branch_channels)
        self.self_map_head = self._self_head(input_channel, condition_channels, branch_channels)
        self.intensity_blocks = nn.ModuleList([DynamicNAFBlock(branch_channels) for _ in range(blk_num)])
        self.color_blocks = nn.ModuleList([DynamicNAFBlock(branch_channels) for _ in range(blk_num)])

        # Reference context and spatial gate for Eq. (6).
        self.condition_projection = nn.Conv2d(condition_channels, input_channel, 1)
        self.cross_attention = CrossAttention(input_channel)
        self.guidance_processor = nn.Sequential(
            nn.Conv2d(input_channel, input_channel, 3, padding=1),
            nn.LeakyReLU(.1, inplace=True),
            nn.Conv2d(input_channel, input_channel, 3, padding=1))
        self.map_head = nn.Conv2d(input_channel, 2 * branch_channels, 3, padding=1)
        self.color_gate = nn.Sequential(
            nn.Conv2d(2 * input_channel + condition_channels, 32, 1),
            nn.LeakyReLU(.1, inplace=True), nn.Conv2d(32, 1, 1), nn.Sigmoid())
        nn.init.zeros_(self.color_gate[2].weight)
        nn.init.zeros_(self.color_gate[2].bias)
        self.downsample = nn.Upsample(scale_factor=.125, mode='bilinear', align_corners=False)
        self.merge = nn.Conv2d(2 * branch_channels, width, 3, padding=1)
        self.skip_projection = nn.Conv2d(input_channel, width, 3, padding=1)
        self.ending = nn.Sequential(nn.Conv2d(width, 3, 3, padding=1))

    @staticmethod
    def _encoder(channels, condition_channels):
        return nn.Sequential(nn.Conv2d(channels, condition_channels, 3, padding=1),
                             nn.LeakyReLU(.1, inplace=True),
                             nn.Conv2d(condition_channels, condition_channels, 3, padding=1))

    @staticmethod
    def _self_head(input_channel, condition_channels, branch_channels):
        return nn.Sequential(nn.Conv2d(input_channel + condition_channels, 64, 1),
                             nn.LeakyReLU(.1, inplace=True),
                             nn.Conv2d(64, 2 * branch_channels, 3, padding=1))

    def check_image_size(self, x):
        _, _, h, w = x.shape
        pad_h, pad_w = (-h) % self.padder_size, (-w) % self.padder_size
        if not (pad_h or pad_w):
            return x
        return F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

    def _prepare_hvi(self, rgb, feature):
        if rgb is None:
            raise ValueError('HDPM requires target_rgb and ref_rgb')
        if rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.shape[0] != feature.shape[0]:
            raise ValueError('HDPM RGB conditions must be B,3,H,W with matching batch size')
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            rgb = F.interpolate(rgb.float(), size=feature.shape[-2:], mode='bilinear', align_corners=False)
            return self.check_image_size(self.hvi(rgb))

    @staticmethod
    def _activate(maps):
        beta, gamma = maps.chunk(2, dim=1)
        return beta.tanh(), gamma.sigmoid()

    def forward(self, inp, guide, target_rgb=None, ref_rgb=None, ref_available=None):
        batch, _, h, w = inp.shape
        target_hvi = self._prepare_hvi(target_rgb, inp)
        ref_hvi = self._prepare_hvi(ref_rgb, guide)
        inp, guide = self.check_image_size(inp), self.check_image_size(guide)
        target_i = target_hvi[:, 2:3]
        intensity_condition = self.intensity_encoder(target_i)
        target_condition = self.condition_encoder(target_hvi)
        ref_condition = self.condition_encoder(ref_hvi)

        # Both projections read ALL fused channels; only their RGB-derived inputs differ.
        feat_i = self.intensity_intro(torch.cat((inp, target_i), dim=1))
        feat_hv = self.color_intro(torch.cat((inp, target_hvi), dim=1))
        beta_i, gamma_i = self._activate(self.intensity_map_head(
            torch.cat((inp, intensity_condition), dim=1)))

        query = self.downsample(inp) + self.condition_projection(self.downsample(target_condition))
        reference = self.downsample(guide) + self.condition_projection(self.downsample(ref_condition))
        context = self.guidance_processor(self.cross_attention(query, reference))
        context = F.interpolate(context, size=inp.shape[-2:], mode='bilinear', align_corners=False)
        gate = self.color_gate(torch.cat((inp, target_condition, context), dim=1))
        if ref_available is not None:
            gate = gate * ref_available.reshape(batch, 1, 1, 1).to(gate)
        beta_hv, gamma_hv = self._activate(self.self_map_head(
            torch.cat((inp, target_condition), dim=1)) + gate * self.map_head(context))
        self.last_color_gate = gate[:, :, :h, :w].detach()

        for block_i, block_hv in zip(self.intensity_blocks, self.color_blocks):
            feat_i = block_i(feat_i, beta_i, gamma_i)
            feat_hv = block_hv(feat_hv, beta_hv, gamma_hv)
        feat = self.skip_projection(inp) + self.merge(torch.cat((feat_i, feat_hv), dim=1))
        out_low = self.ending(feat)
        return feat[:, :, :h, :w], out_low[:, :, :h, :w]
