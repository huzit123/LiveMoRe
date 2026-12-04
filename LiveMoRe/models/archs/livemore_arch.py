"""LiveMoRe: Motion-aware Reference Refinement Network for Live Photo enhancement."""
import torch
from torch import nn
from torch.nn import functional as F

from .base_arch import ContentExtractor
from .checkpoint import rename_hb_state_dict
from .hdpm import HDPM
from .mtaf import MTAF
from .rta import RTA
from .swin_transformer_arch import SwinBlock


class FeatureRefinement(nn.Module):
    """Residual Swin Transformer refinement before RGB reconstruction."""

    def __init__(self, channels, depths, num_heads, window_size, use_checkpoint):
        super().__init__()
        self.body = SwinBlock(embed_dim=channels, depths=depths, num_heads=num_heads,
                              window_size=window_size, use_checkpoint=use_checkpoint)
        self.conv = nn.Conv2d(channels, channels, 3, 1, 1)

    def forward(self, features):
        return features + self.conv(self.body(features))


class ReconstructionHead(nn.Module):
    """Upsample the H/4 by W/4 feature grid to reference resolution."""

    def __init__(self, channels):
        super().__init__()
        self.upconv1 = nn.Conv2d(channels, 64 * 4, 3, 1, 1)
        self.upconv2 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_hr = nn.Conv2d(16, 16, 3, 1, 1)
        self.conv_last = nn.Conv2d(16, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.pixel_shuffle = nn.PixelShuffle(2)

    def forward(self, features):
        features = self.lrelu(self.pixel_shuffle(self.upconv1(features)))
        features = self.lrelu(self.pixel_shuffle(self.upconv2(features)))
        return self.conv_last(self.lrelu(self.conv_hr(features)))


class LiveMoRe(nn.Module):
    """Nine-frame temporal fusion, reference texture transfer, HVI modulation.

    Inputs are RGB tensors in [0, 1]: LQ (B, 27, h, w), reference (B, 3, H, W).
    Frame index 4 is the target. H and W must be multiples of 8 and at least 64.
    Returns the restored RGB image and the auxiliary RGB image at H/4 by W/4.
    """

    def __init__(self, ngf=128, depths=(4, 4), num_heads=(4, 4), window_size=8,
                 use_checkpoint=True, hvi_k=0.2, condition_channels=16,
                 branch_channels=64, rta_chunk_size=64):
        super().__init__()
        if rta_chunk_size < 1:
            raise ValueError('rta_chunk_size must be positive')
        self.reference_encoder = ContentExtractor(in_nc=3, out_nc=ngf, nf=16, n_blocks=4)
        self.mtaf = MTAF(num_feat=ngf, use_checkpoint=use_checkpoint)
        self.rta = RTA(channels=ngf, chunk=rta_chunk_size, use_checkpoint=use_checkpoint)
        self.hdpm = HDPM(input_channel=ngf, width=ngf, branch_channels=branch_channels,
                         condition_channels=condition_channels, blk_num=4, hvi_k=hvi_k)
        self.refinement = FeatureRefinement(ngf, depths, num_heads, window_size, use_checkpoint)
        self.reconstruction = ReconstructionHead(ngf)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Accept renamed LiveMoRe weights or original HB weights with strict checks."""
        return super().load_state_dict(rename_hb_state_dict(state_dict), strict=strict, assign=assign)

    def forward(self, img_lq, img_ref):
        if img_lq.ndim != 4 or img_lq.shape[1] != 27:
            raise ValueError('LiveMoRe expects nine RGB frames concatenated as B,27,h,w')
        if img_ref.ndim != 4 or img_ref.shape[1] != 3 or img_ref.shape[0] != img_lq.shape[0]:
            raise ValueError('Reference must be B,3,H,W with a matching batch size')
        h, w = img_ref.shape[-2:]
        if min(h, w) < 64 or h % 8 or w % 8:
            raise ValueError('Reference height and width must be multiples of 8 and at least 64')
        center = self.mtaf.center
        target_rgb = img_lq[:, 3 * center:3 * (center + 1)]
        resized_lq = F.interpolate(img_lq, size=(h // 2, w // 2), mode='bilinear')
        lq_features, temporal_features = self.mtaf(resized_lq)
        ref_features = self.reference_encoder(img_ref)
        fh, fw = lq_features.shape[-2:]
        pad = (0, (-fw) % 8, 0, (-fh) % 8)
        lq_features, temporal_features = [F.pad(v, pad, mode='replicate')
                                          for v in (lq_features, temporal_features)]
        structure = self.rta(lq_features, temporal_features, ref_features)[..., :fh, :fw]
        enhanced, output_low = self.hdpm(structure, ref_features,
                                        target_rgb=target_rgb, ref_rgb=img_ref)
        output = self.reconstruction(self.refinement(enhanced))
        return output, output_low
