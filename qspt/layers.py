"""Convolutional waveform encoder / decoder, ConvNeXt blocks and the decoder-side transformer.

The waveform encoder and decoder follow DAC (https://github.com/descriptinc/descript-audio-codec)
and the transformer follows the Mimi transformer of Moshi (https://github.com/kyutai-labs/moshi).
"""
import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- DAC blocks


@torch.jit.script
def snake(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    return x.reshape(shape)


class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return snake(x, self.alpha)


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int = 1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            nn.Conv1d(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            nn.Conv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


def _residual_stack(dim: int) -> List[nn.Module]:
    return [ResidualUnit(dim, dilation=1), ResidualUnit(dim, dilation=3), ResidualUnit(dim, dilation=9)]


class WaveEncoder(nn.Module):
    """Waveform (B, 1, T) -> latents (B, latent_dim, T / prod(strides))."""

    def __init__(self, channels: int, strides: List[int], latent_dim: int):
        super().__init__()
        layers = [nn.Conv1d(1, channels, kernel_size=7, padding=3)]
        for stride in strides:
            layers += _residual_stack(channels)
            layers += [
                Snake1d(channels),
                nn.Conv1d(channels, channels * 2, kernel_size=2 * stride, stride=stride,
                          padding=math.ceil(stride / 2)),
            ]
            channels *= 2
        layers += [Snake1d(channels), nn.Conv1d(channels, latent_dim, kernel_size=3, padding=1)]
        self.layers = nn.Sequential(*layers)
        self.hop_length = math.prod(strides)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # Right-pad to a multiple of the hop length.
        length = wav.shape[-1]
        wav = F.pad(wav, (0, math.ceil(length / self.hop_length) * self.hop_length - length))
        return self.layers(wav)


class WaveDecoder(nn.Module):
    """Latents (B, latent_dim, T) -> waveform (B, 1, T * prod(rates))."""

    def __init__(self, latent_dim: int, channels: int, rates: List[int]):
        super().__init__()
        layers = [nn.Conv1d(latent_dim, channels, kernel_size=7, padding=3)]
        for rate in rates:
            layers += [
                Snake1d(channels),
                nn.ConvTranspose1d(channels, channels // 2, kernel_size=2 * rate, stride=rate,
                                   padding=math.ceil(rate / 2)),
            ]
            channels //= 2
            layers += _residual_stack(channels)
        layers += [Snake1d(channels), nn.Conv1d(channels, 1, kernel_size=7, padding=3), nn.Tanh()]
        self.layers = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.layers(z)


# ------------------------------------------------------------------------------- ConvNeXt


class ConvNeXtBlock(nn.Module):
    """1-D ConvNeXt block (https://github.com/facebookresearch/ConvNeXt)."""

    def __init__(self, dim: int, intermediate_dim: int):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(self.dwconv(x).transpose(1, 2))
        y = self.pwconv2(self.act(self.pwconv1(y))).transpose(1, 2)
        return x + y


# ------------------------------------------------------------------------------------ RoPE


def _rotate(x: torch.Tensor, positions: torch.Tensor, max_period: float) -> torch.Tensor:
    """Rotary embedding of x (B, H, L, D) at positions (L,) or (B, L)."""
    B, H, L, D = x.shape
    freqs = torch.exp(torch.arange(D // 2, device=x.device, dtype=torch.float32) * (-math.log(max_period) * 2 / D))
    angles = freqs * positions.to(torch.float32).reshape(-1, 1, L, 1)
    cos, sin = torch.cos(angles), torch.sin(angles)
    x = x.reshape(B, H, L, D // 2, 2)
    xr, xi = x[..., 0].float(), x[..., 1].float()
    out = torch.stack([xr * cos - xi * sin, xr * sin + xi * cos], dim=-1)
    return out.to(x.dtype).reshape(B, H, L, D)


def apply_rope(q: torch.Tensor, k: torch.Tensor, pos_q: torch.Tensor, pos_k: torch.Tensor,
               max_period: float = 10_000) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate queries (B, H, N, D) and keys (B, H, T, D) at their own positions."""
    return _rotate(q, pos_q, max_period), _rotate(k, pos_k, max_period)


# ----------------------------------------------------------------------------- Transformer


class TransformerLayer(nn.Module):
    """Pre-norm transformer layer with full (non-causal) RoPE self-attention and layer scale."""

    def __init__(self, dim: int, num_heads: int, dim_feedforward: int):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.attn_scale = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim_feedforward, bias=False)
        self.linear2 = nn.Linear(dim_feedforward, dim, bias=False)
        self.ffn_scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv_proj(self.norm1(x)).view(B, T, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        pos = torch.arange(T, device=x.device)
        q, k = apply_rope(q, k, pos, pos)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, C)
        x = x + self.attn_scale * self.out_proj(attn)
        return x + self.ffn_scale * self.linear2(F.gelu(self.linear1(self.norm2(x))))


class Transformer(nn.Module):
    """Stack of ``TransformerLayer`` operating on channel-first (B, C, T) tensors."""

    def __init__(self, dim: int, num_layers: int, num_heads: int, dim_feedforward: int):
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(dim, num_heads, dim_feedforward) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        for layer in self.layers:
            x = layer(x)
        return x.transpose(1, 2)
