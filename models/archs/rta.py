"""Reference Texture Aggregation: retrieval, local refinement, SWCA (Sec. 4.2)."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .mtaf import pixel_grid, normalize_grid
from .omoblur_official import NAFBlock
from .reference_retrieval import TopKReferenceRetrieval

def sample_candidate_patches(feature, origins, patch_size, delta=None):
    """Sample M patches from ONE original Ref without replicating its full map."""
    m = origins.shape[0]
    h, w = feature.shape[-2:]
    coords = pixel_grid(patch_size, patch_size, feature.device, feature.dtype) + origins[:, :, None, None]
    if delta is not None:
        coords = coords + delta
    valid = ((coords[:, :1] >= 0) & (coords[:, :1] <= w-1) &
             (coords[:, 1:] >= 0) & (coords[:, 1:] <= h-1))
    grid = normalize_grid(coords, h, w).reshape(1, m*patch_size, patch_size, 2)
    sampled = F.grid_sample(feature, grid, padding_mode='border', align_corners=False)
    sampled = sampled.reshape(feature.shape[1], m, patch_size, patch_size).permute(1, 0, 2, 3)
    return sampled, valid


class LocalReferenceRefinement(nn.Module):
    """Top-K coordinates initialize local sampling in the ORIGINAL Ref map."""
    def __init__(self, channels=128, descriptor=32, patch=8, ref_stride=2,
                 margin=2, chunk=64, use_checkpoint=True):
        super().__init__()
        self.patch, self.ref_stride, self.margin, self.chunk = patch, ref_stride, margin, chunk
        self.use_checkpoint = use_checkpoint
        self.target_desc = nn.Conv2d(channels, descriptor, 1)
        self.ref_desc = nn.Conv2d(channels, descriptor, 1)
        self.offset = nn.Sequential(nn.Conv2d(descriptor*2, descriptor, 3, padding=1),
                                    nn.GELU(), nn.Conv2d(descriptor, 2, 3, padding=1))
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)
        self.record_diagnostics = False
        self.last_stats = {}

    def _chunk(self, ref, ref_desc, query, origins):
        p, r = self.patch, self.margin
        context, _ = sample_candidate_patches(ref_desc, origins-r, p+2*r)
        extended_query = F.pad(query, (r, r, r, r), mode='replicate')
        delta = self.margin * self.offset(torch.cat((extended_query, context), 1)).tanh()
        delta = delta[..., r:r+p, r:r+p]
        values, valid = sample_candidate_patches(ref, origins, p, delta)
        return values, valid.to(values.dtype), delta.abs().mean()

    def forward(self, target, ref, indices):
        with torch.autocast(device_type=target.device.type, enabled=False):
            target, ref = target.float(), ref.float()
            n, c, h, w = target.shape
            p = self.patch
            if h % p or w % p:
                raise ValueError('Ref align expects feature grid padded to patch size')
            td, rd = self.target_desc(target), self.ref_desc(ref)
            outputs, masks, shifts = [], [], []
            for b in range(n):
                idx = indices[b]
                k, gh, gw = idx.shape
                if (gh*p, gw*p) != (h, w):
                    raise ValueError('Top-K grid differs from target patch grid')
                # Query-major, candidate-minor ordering matches original reorder.
                query = F.unfold(td[b:b+1], p, stride=p).transpose(1, 2).reshape(
                    gh*gw, td.shape[1], p, p)
                query = query[:, None].expand(-1, k, -1, -1, -1).reshape(-1, td.shape[1], p, p)
                ids = idx.permute(1, 2, 0).reshape(-1)
                nw_ref = (ref.shape[-1]-p)//self.ref_stride + 1
                origins = torch.stack(((ids % nw_ref)*self.ref_stride,
                                       (ids // nw_ref)*self.ref_stride), 1).to(ref.dtype)
                vals, valid_parts = [], []
                for start in range(0, ids.numel(), self.chunk):
                    args = (ref[b:b+1], rd[b:b+1], query[start:start+self.chunk],
                            origins[start:start+self.chunk])
                    if self.training and self.use_checkpoint and torch.is_grad_enabled():
                        value, valid, shift = checkpoint(self._chunk, *args, use_reentrant=False)
                    else:
                        value, valid, shift = self._chunk(*args)
                    vals.append(value); valid_parts.append(valid); shifts.append(shift.detach())
                vals = torch.cat(vals).reshape(gh*gw, k, c, p, p).permute(1, 2, 3, 4, 0)
                outputs.append(F.fold(vals.reshape(1, k*c*p*p, gh*gw), (h, w), p, stride=p))
                valid = torch.cat(valid_parts).reshape(gh*gw, k, 1, p, p).permute(1, 2, 3, 4, 0)
                masks.append(F.fold(valid.reshape(1, k*p*p, gh*gw), (h, w), p, stride=p))
            output, mask = torch.cat(outputs), torch.cat(masks)
            self.last_stats = {}
            if self.record_diagnostics:
                self.last_stats = {'ref_local_shift_absmean': torch.stack(shifts).mean(),
                                   'ref_candidate_valid_ratio': mask.detach().mean()}
            return output, mask


class TextureFusion(nn.Module):
    """Appearance-only residual fusion; no motion restoration branch or gate."""
    def __init__(self, channels=128, hidden=64):
        super().__init__()
        self.appearance = nn.Sequential(nn.Conv2d(channels*3, hidden, 1), NAFBlock(hidden),
                                        nn.Conv2d(hidden, channels, 3, padding=1))
        self.record_diagnostics = False
        self.last_stats = {}

    def forward(self, target, appearance, texture):
        with torch.autocast(device_type=target.device.type, enabled=False):
            target, appearance, texture = [v.float() for v in (target, appearance, texture)]
            a = self.appearance(torch.cat((target, appearance, texture), 1))
            out = target + .1*a
            self.last_stats = {}
            if self.record_diagnostics:
                self.last_stats = {'rta_fusion_rms': a.detach().square().mean().sqrt(),
                                   'rta_texture_rms': texture.detach().square().mean().sqrt()}
            return out


class SimilarWindowCrossAttention(nn.Module):
    def __init__(self,
                 in_channels,
                 embed_dim,
                 num_heads=4,
                 patch_size=8,
                 qkv_bias=True,
                 attn_drop=0.0,
                 proj_drop=0.0,
                 auto_pad=True,
                 return_attn=False):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.patch_size = patch_size
        self.auto_pad = auto_pad
        self.return_attn = return_attn

        # Normalize each local token before projection.
        self.q_ln  = nn.LayerNorm(in_channels)
        self.kv_ln = nn.LayerNorm(in_channels)

        self.q_proj = nn.Linear(in_channels, embed_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(in_channels, embed_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(in_channels, embed_dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(embed_dim, in_channels, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)

        self.skip_proj = nn.Linear(in_channels, in_channels, bias=True)

        # self.diag_lambda = nn.Parameter(torch.tensor(1.0))
        self.alpha = nn.Parameter(torch.tensor(0.3))

        self.use_cosine = True

    def _unfold_no_overlap(self, x):
        """
        Split a feature map into non-overlapping windows.
        """
        B, C_total, H, W = x.shape
        P = self.patch_size
        
        # Pad to a full window grid when requested.
        pad_h = (P - H % P) % P
        pad_w = (P - W % P) % P
        if self.auto_pad and (pad_h or pad_w):
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
            H_pad, W_pad = H + pad_h, W + pad_w
        else:
            H_pad = H - (H - P) % P
            W_pad = W - (W - P) % P
            x = x[:, :, :H_pad, :W_pad]
            
        # Output shape: (B, C_total * P * P, Nwin).
        cols = F.unfold(x, kernel_size=P, stride=P) 
        return cols, (H_pad, W_pad, pad_h if self.auto_pad else 0, pad_w if self.auto_pad else 0)

    def _fold_back(self, cols, H_pad, W_pad):
        P = self.patch_size
        x = F.fold(cols, output_size=(H_pad, W_pad), kernel_size=P, stride=P)
        return x

    def forward(self, x, g, key_mask=None):
        """
        x: (B, C, H, W) - Query Image
        g: (B, K*C, H, W) - stacked reference candidates.
        """
        B, C, H, W = x.shape
        B_g, C_g, H_g, W_g = g.shape
        
        # Infer the number of reference candidates from the channel count.
        assert B == B_g, "Batch size mismatch"
        assert C_g % C == 0, f"Ref channels ({C_g}) must be multiple of Input channels ({C})"
        K = C_g // C  # K=3
        
        # -----------------------------------------------------------
        # 2. Window Partition (Unfold)
        # -----------------------------------------------------------
        x_cols, (H_pad, W_pad, pad_h, pad_w) = self._unfold_no_overlap(x) # (B, C*T, Nwin)
        g_cols, _ = self._unfold_no_overlap(g)                            # (B, K*C*T, Nwin)
        
        Nwin = x_cols.shape[-1]
        P = self.patch_size
        T = P * P  # e.g., 64

        # -----------------------------------------------------------
        # 3. Reshape and Expand Tokens
        # -----------------------------------------------------------
        # Query tokens: (B, Nwin, T, C).
        x_tokens = x_cols.view(B, C, T, Nwin).permute(0, 3, 2, 1).contiguous()
        
        # Key/value tokens: split K candidates and append them along the token axis.
        # Unfold uses candidate-major / channel-major / spatial-major order.
        g_tokens = (g_cols.view(B, K, C, T, Nwin)
                    .permute(0, 4, 1, 3, 2).contiguous()
                    .view(B, Nwin, K * T, C))
        
        x_tokens_n = self.q_ln(x_tokens)
        g_tokens_n = self.kv_ln(g_tokens)

        q = self.q_proj(x_tokens_n)          # (B, N, T, E)
        k = self.k_proj(g_tokens_n)          # (B, N, K*T, E)
        v = self.v_proj(g_tokens_n)          # (B, N, K*T, E)
        
        # Multi-head split
        Hh = self.num_heads
        Dh = self.head_dim
        
        q = q.view(B, Nwin, T, Hh, Dh).permute(0, 1, 3, 2, 4)       # (B, N, Hh, T, Dh)
        k = k.view(B, Nwin, K * T, Hh, Dh).permute(0, 1, 3, 2, 4)   # (B, N, Hh, K*T, Dh)
        v = v.view(B, Nwin, K * T, Hh, Dh).permute(0, 1, 3, 2, 4)   # (B, N, Hh, K*T, Dh)
        
        # Cosine Similarity
        if self.use_cosine:
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)
            
        # Attention Matrix: (B, N, Hh, T, K*T)
        # Query length is T; key length is K*T.
        attn = torch.matmul(q, k.transpose(-2, -1)) 
        
        # -----------------------------------------------------------
        # 5. Modified Diagonal Bias (Multi-Candidate)
        # -----------------------------------------------------------
        # Optional diagonal bias for same-position matches across candidates.
        
        # Single-candidate bias: (1, 1, 1, T, T).
        # eye = torch.eye(T, device=attn.device, dtype=attn.dtype).view(1, 1, 1, T, T)
        
        # Repeat across candidates: (1, 1, 1, T, K*T).
        # diag_bias = eye.repeat(1, 1, 1, 1, K) 
        
        # attn = attn + self.diag_lambda * diag_bias
        
        # Softmax & Aggregate
        attn = attn * self.scale
        valid_window = None
        if key_mask is not None:
            mask_cols, _ = self._unfold_no_overlap(key_mask)
            mask_tokens = mask_cols.view(B, K, T, Nwin).permute(0, 3, 1, 2).reshape(B, Nwin, K*T).bool()
            valid_window = mask_tokens.any(-1)
            # Avoid all-inf rows. Invalid windows are replaced by x_base below,
            # including the output projection bias.
            safe_mask = mask_tokens | ~valid_window[..., None]
            attn = attn.masked_fill(~safe_mask[:, :, None, None, :], float('-inf'))
        attn = attn.softmax(dim=-1) # Softmax over K*T dimension
        attn = self.attn_drop(attn)
        
        # Output: (B, N, Hh, T, Dh) -> Aggregated from K*T values
        y = torch.matmul(attn, v) 
        
        # -----------------------------------------------------------
        # 6. Final Projection & Skip
        # -----------------------------------------------------------
        y = y.permute(0, 1, 3, 2, 4).contiguous().view(B, Nwin, T, Hh * Dh)
        y = self.proj(y)
        y = self.proj_drop(y)
        
        x_base = self.skip_proj(x_tokens_n)
        # Stable mixing avoids subtract/add cancellation under BF16.
        # Compute this small operation in FP32, then restore the feature dtype.
        mixed_dtype = y.dtype
        with torch.autocast(device_type=y.device.type, enabled=False):
            y = (1.0 - self.alpha.float()) * x_base.float() + self.alpha.float() * y.float()
        if valid_window is not None:
            y = torch.where(valid_window[:, :, None, None], y, x_base.float())
        y = y.to(mixed_dtype)
        
        # Fold back
        y_cols = y.permute(0, 3, 2, 1).contiguous().view(B, C * T, Nwin)
        y_img = self._fold_back(y_cols, H_pad, W_pad)
        
        if self.auto_pad and (pad_h or pad_w):
            y_img = y_img[:, :, :H, :W]
            
        if self.return_attn:
            return y_img, attn
            
        return y_img


class RTA(nn.Module):
    """Retrieve and refine reference textures, then fuse temporal information."""
    def __init__(self, channels=128, chunk=64, use_checkpoint=True):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.retrieval = TopKReferenceRetrieval(
            patch_size=8, stride=8, downsample_ratio=2, is_norm=True,
            norm_input=True, ref_stride=2, topk=3)
        self.local_refinement = LocalReferenceRefinement(
            channels=channels, chunk=chunk, use_checkpoint=use_checkpoint)
        self.swca = SimilarWindowCrossAttention(
            in_channels=channels, embed_dim=channels, num_heads=4, patch_size=8)
        self.texture_fusion = TextureFusion(channels=channels)

    def forward(self, target, temporal, reference):
        # Retrieval indices are discrete; original reference samples and the
        # local refinement offsets retain their differentiable paths.
        with torch.no_grad():
            _, indices, _ = self.retrieval(target.detach(), reference.detach())
        candidates, mask = self.local_refinement(target, reference, indices)
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            texture = checkpoint(self.swca, target, candidates, mask, use_reentrant=False)
        else:
            texture = self.swca(target, candidates, mask)
        return self.texture_fusion(target, temporal, texture)
