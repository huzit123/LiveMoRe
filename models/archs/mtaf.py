"""Multi-scale Temporal Alignment and Fusion (Sec. 4.1).

Encoder/DCN conventions derive from Burstormer; NAFBlock and DTAM derive
from OMDNet revision 4d0656b36b488c6acffe7fd0057bffa811d9d199.
"""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.ops import DeformConv2d

from .burstormer_eda import BFA
from .omoblur_official import NAFBlock, DTAM


def pixel_grid(h, w, device, dtype):
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                          torch.arange(w, device=device, dtype=dtype), indexing='ij')
    return torch.stack((x, y), dim=0)[None]


def normalize_grid(coords, h, w):
    # align_corners=False pixel centers, including size-one dimensions.
    return torch.stack((2 * (coords[:, 0] + .5) / w - 1,
                        2 * (coords[:, 1] + .5) / h - 1), dim=-1)


def flow_to_dcn(flow, groups=8, kernel=3):
    """flow is (dx,dy); torchvision DCN uses interleaved (dy,dx) per tap."""
    n, _, h, w = flow.shape
    return flow[:, [1, 0]].reshape(n, 1, 2, h, w).expand(
        -1, groups * kernel * kernel, -1, -1, -1).reshape(n, -1, h, w)


def temporal_task(flow, source, target):
    """Fixed-image, robust normalized-luminance reconstruction; no GT input.

    Weighting attenuates inconsistent observations but is not an occlusion label.
    It is detached and has a floor. Flow still receives spatial sampling gradients.
    """
    h, w = flow.shape[-2:]
    coords = pixel_grid(h, w, flow.device, flow.dtype) + flow
    grid = normalize_grid(coords, h, w)
    warped = F.grid_sample(source, grid, align_corners=False, padding_mode='border')
    valid = ((coords[:, :1] >= 0) & (coords[:, :1] <= w - 1) &
             (coords[:, 1:] >= 0) & (coords[:, 1:] <= h - 1)).to(flow.dtype)
    error = ((warped - target).square() + 1e-6).sqrt()
    reliability = (.05 + .95 * torch.exp(-error.detach() / .5)) * valid
    photo = (reliability * error).sum() / reliability.sum().clamp_min(1)
    # Penalize leaving the frame rather than letting a learned flow hide errors.
    outside = (F.relu(-coords[:, 0]) + F.relu(coords[:, 0] - (w - 1)) +
               F.relu(-coords[:, 1]) + F.relu(coords[:, 1] - (h - 1))).mean()
    smooth = flow.sum() * 0
    if h > 1:
        smooth = smooth + (flow[:, :, 1:] - flow[:, :, :-1]).abs().mean()
    if w > 1:
        smooth = smooth + (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean()
    return photo, smooth + outside, valid.mean()


class CoarseToFineAlignment(nn.Module):
    """Motion branch predicts sampling; appearance is extracted after alignment."""
    def __init__(self, channels=32, max_increment=2):
        super().__init__()
        c = channels
        self.max_increment = max_increment
        self.pair = nn.Sequential(nn.Conv2d(3*c + 2, c, 1), NAFBlock(c))
        self.motion = nn.Sequential(DTAM(c, num_heads=2), nn.Conv2d(c, c, 3, padding=1))
        # Official DTAM declares this scalar but never reads it in forward.
        self.motion[0].logit_scale.requires_grad_(False)
        self.flow_head = nn.Conv2d(c, 2, 3, padding=1)
        self.offset_head = nn.Conv2d(c, 8*3*9, 3, padding=1)
        self.deform = DeformConv2d(c, c, 3, padding=2, dilation=2, groups=8)
        self.appearance = nn.Sequential(nn.Conv2d(3*c, c, 1), NAFBlock(c),
                                        nn.Conv2d(c, c, 3, padding=1))
        self.score = nn.Conv2d(3*c, 1, 3, padding=1)
        # Small nonzero heads allow early motion-feature gradients. DCN is NOT
        # assumed to be identity at zero offsets (it has learned grouped kernels).
        nn.init.normal_(self.flow_head.weight, std=1e-3)
        nn.init.zeros_(self.flow_head.bias)
        nn.init.normal_(self.offset_head.weight, std=1e-3)
        nn.init.zeros_(self.offset_head.bias)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, source, anchor, coarse_flow, coarse_appearance):
        with torch.autocast(device_type=source.device.type, enabled=False):
            source, anchor = source.float(), anchor.float()
            pair = self.pair(torch.cat((source, anchor, source-anchor, coarse_flow.float()), 1))
            motion = self.motion(pair)
            flow = coarse_flow.float() + self.max_increment * self.flow_head(motion).tanh()
            offset_yx, logits = self.offset_head(motion).split((144, 72), 1)
            residual = 2 * offset_yx.tanh()
            aligned = self.deform(source, flow_to_dcn(flow) + residual, logits.sigmoid())
            appearance = self.appearance(torch.cat((aligned, anchor, coarse_appearance.float()), 1))
            score = self.score(torch.cat((aligned, anchor, (aligned-anchor).abs()), 1))
            return appearance, motion, flow, score, residual.square().mean()


class MTAF(nn.Module):
    """Three-scale temporal alignment with a fixed center-frame anchor per sample."""
    def __init__(self, num_feat=128, channels=32, use_checkpoint=True):
        super().__init__()
        self.num_frame, self.center = 9, 4
        self.use_checkpoint = use_checkpoint
        self.head = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(12, channels, 3, padding=1),
                                  nn.LeakyReLU(.1, inplace=True))
        self.encoder = nn.ModuleList([
            nn.Sequential(*[BFA(channels, 1 if i == 0 else 2, 1, 2.66, False, 'WithBias')
                            for _ in range(2)]) for i in range(2)])
        self.down = nn.ModuleList([nn.Conv2d(channels, channels, 3, 2, 1) for _ in range(2)])
        self.levels = nn.ModuleList([CoarseToFineAlignment(channels, 2 if i < 2 else 4) for i in range(3)])
        self.center_appearance = nn.ModuleList([NAFBlock(channels) for _ in range(3)])
        self.decode = nn.ModuleList([nn.Sequential(nn.Conv2d(channels*2, channels, 1),
                                                  NAFBlock(channels)) for _ in range(3)])
        self.target_project = nn.Conv2d(channels, num_feat, 3, padding=1)
        self.appearance_project = nn.Conv2d(channels, num_feat, 3, padding=1)
        self.last_aux, self.last_stats = {}, {}
        self.record_diagnostics = False

    def _run(self, module, *args):
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    @staticmethod
    def _gray(frames, size):
        flat = frames.flatten(0, 1).float()
        gray = (flat * flat.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        gray = F.interpolate(gray, size=size, mode='area')
        gray = F.avg_pool2d(F.pad(gray, (1, 1, 1, 1), mode='replicate'), 3, 1)
        mean = gray.mean((-2, -1), keepdim=True)
        std = gray.var((-2, -1), unbiased=False, keepdim=True).add(.01).sqrt()
        return (gray-mean)/std

    def forward(self, stack):
        n, _, ih, iw = stack.shape
        if stack.shape[1] != 27 or ih % 2 or iw % 2:
            raise ValueError('Expected N,27,even H,even W RGB stack')
        frames = stack.reshape(n, 9, 3, ih, iw)
        with torch.autocast(device_type=stack.device.type, enabled=False):
            flat = self.head(frames.flatten(0, 1).float())
            h, w = flat.shape[-2:]
            flat = F.pad(flat, (0, (-w) % 4, 0, (-h) % 4), mode='replicate')
            l0 = self._run(self.encoder[0], flat)
            l1 = self._run(self.encoder[1], self.down[0](l0))
            pyramid = [l0, l1, self.down[1](l1)]
            # Anchors are views of the independently encoded center; never written
            # by neighbor updates. Gradients through the anchors remain enabled.
            anchors = [v.reshape(n, 9, -1, *v.shape[-2:])[:, 4] for v in pyramid]
            coarse_flow = coarse_a = decoded = None
            losses, smooths, penalties, validity, magnitudes, entropies = [], [], [], [], [], []
            for level in (2, 1, 0):
                feat = pyramid[level].reshape(n, 9, -1, *pyramid[level].shape[-2:])
                anchor = anchors[level]
                _, c, sh, sw = anchor.shape
                neighbors = torch.cat((feat[:, :4], feat[:, 5:]), 1).reshape(n*8, c, sh, sw)
                repeated = anchor[:, None].expand(-1, 8, -1, -1, -1).reshape_as(neighbors)
                if coarse_flow is None:
                    previous_flow = neighbors.new_zeros(n*8, 2, sh, sw)
                    previous_a = torch.zeros_like(neighbors)
                else:
                    previous_flow = F.interpolate(coarse_flow, size=(sh, sw), mode='bilinear', align_corners=False)*2
                    previous_a = F.interpolate(coarse_a, size=(sh, sw), mode='bilinear', align_corners=False)
                a, m, flow, score, penalty = self._run(
                    self.levels[level], neighbors, repeated, previous_flow, previous_a)
                coarse_flow, coarse_a = flow, a
                a = a.reshape(n, 8, c, sh, sw)
                # Center remains an explicit candidate and a separate residual path.
                center_a = self.center_appearance[level](anchor)
                candidates = torch.cat((a[:, :4], center_a[:, None], a[:, 4:]), 1)
                scores = score.reshape(n, 8, 1, sh, sw)
                weights = torch.cat((scores[:, :4], torch.zeros_like(scores[:, :1]), scores[:, 4:]), 1).softmax(1)
                appearance = (weights*candidates).sum(1)
                up = torch.zeros_like(appearance) if decoded is None else F.interpolate(
                    decoded, size=(sh, sw), mode='bilinear', align_corners=False)
                decoded = self._run(self.decode[level], torch.cat((appearance, up), 1))
                if self.training and torch.is_grad_enabled():
                    # Include padding in the observation grid, using replicated
                    # borders like the feature path rather than stretching it.
                    base_gray = self._gray(frames, (h, w))
                    base_gray = F.pad(base_gray, (0, (-w) % 4, 0, (-h) % 4), mode='replicate')
                    gray = F.interpolate(base_gray, size=(sh, sw), mode='area').reshape(n, 9, 1, sh, sw)
                    src = torch.cat((gray[:, :4], gray[:, 5:]), 1).reshape(n*8, 1, sh, sw)
                    tgt = gray[:, 4:5].expand(-1, 8, -1, -1, -1).reshape_as(src)
                    photo, smooth, valid = temporal_task(flow, src, tgt)
                    losses.append(photo); smooths.append(smooth); penalties.append(penalty)
                    validity.append(valid.detach())
                magnitudes.append(flow.detach().square().sum(1).sqrt().mean())
                entropies.append(-(weights.detach().clamp_min(1e-8).log()*weights.detach()).sum(1).mean())
            target = self.target_project(anchors[0][..., :h, :w])
            appearance = self.appearance_project(decoded[..., :h, :w])
            self.last_aux = {}
            if losses:
                self.last_aux = {'photo': torch.stack(losses).mean(),
                                 'smooth': torch.stack(smooths).mean(),
                                 'offset_reg': torch.stack(penalties).mean()}
            self.last_stats = {}
            if self.record_diagnostics:
                self.last_stats = {'temporal_flow_absmean': torch.stack(magnitudes).mean(),
                                   'temporal_weight_entropy': torch.stack(entropies).mean()}
                if validity:
                    self.last_stats['temporal_valid_ratio'] = torch.stack(validity).mean()
            return target + .1*appearance, appearance


