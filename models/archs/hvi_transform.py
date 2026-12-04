"""RGB->HVI conditioning, adapted from HVI-CIDNet/net/HVI_transform.py.

Uses CIDNet's exponent convention (density_k=0.2), not its reciprocal.
The transform deliberately runs in FP32, including under AMP.
HDPM uses the fixed exponent; an optional bounded scalar is also supported.
"""
# MIT License
# Copyright (c) 2024 Fediory Feng
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import math

import torch
from torch import nn


class RGBHVI(nn.Module):
    def __init__(self, k=0.2, learnable=False):
        super().__init__()
        if not math.isfinite(k) or k <= 0:
            raise ValueError('HVI exponent must be finite and positive')
        self.register_buffer('density_k', torch.tensor([k], dtype=torch.float32))
        self.learnable = learnable
        if learnable:
            # A3 uses one shared scalar for target/ref. Bound the exponent to
            # avoid non-positive values and extreme radius compression.
            self.k_min, self.k_max = 0.02, 1.0
            if not self.k_min < k < self.k_max:
                raise ValueError('Learnable HVI k must start strictly inside (0.02, 1.0)')
            fraction = (k - self.k_min) / (self.k_max - self.k_min)
            self.raw_density_k = nn.Parameter(torch.tensor([math.log(fraction / (1 - fraction))], dtype=torch.float32))

    @property
    def current_k(self):
        if self.learnable:
            return self.k_min + (self.k_max - self.k_min) * self.raw_density_k.float().sigmoid()
        return self.density_k.float()

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError('RGBHVI expects B,3,H,W RGB in [0,1]')
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            rgb = rgb.float().clamp(0, 1)
            value = rgb.amax(dim=1)
            minimum = rgb.amin(dim=1)
            delta = value - minimum
            eps = 1e-8
            r, g, b = rgb.unbind(dim=1)
            # Preserve CIDNet's assignment priority: red > green > blue.
            hue = torch.where(b == value, 4 + (r - g) / (delta + eps),
                              torch.zeros_like(value))
            hue = torch.where(g == value, 2 + (b - r) / (delta + eps), hue)
            hue = torch.where(r == value, ((g - b) / (delta + eps)) % 6, hue)
            hue = torch.where(delta == 0, torch.zeros_like(hue), hue) / 6
            saturation = delta / (value + eps)
            radius = (torch.sin(value * (math.pi / 2)) + eps).pow(self.current_k)
            angle = 2 * math.pi * hue
            return torch.stack((radius * saturation * angle.cos(),
                                radius * saturation * angle.sin(), value), dim=1)
