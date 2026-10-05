"""Quantizers: FSQ for the semantic stream and residual VQ for the acoustic streams.

The residual VQ follows DAC (https://github.com/descriptinc/descript-audio-codec).
"""
import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class FSQ(nn.Module):
    """Finite Scalar Quantization (https://arxiv.org/abs/2309.15505) with a single codebook.

    Operates on channel-first tensors: (B, dim, T) <-> codes (B, 1, T).
    """

    def __init__(self, dim: int, levels: List[int]):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.int32), persistent=False)
        basis = torch.cumprod(torch.tensor([1] + list(levels[:-1])), dim=0, dtype=torch.int32)
        self.register_buffer("basis", basis, persistent=False)
        self.codebook_size = math.prod(levels)
        self.project_in = nn.Linear(dim, len(levels))
        self.project_out = nn.Linear(len(levels), dim)

    def _bound(self, z: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        half_l = (self.levels - 1) * (1 - eps) / 2
        offset = torch.where(self.levels % 2 == 0, 0.5, 0.0)
        shift = (offset / half_l).tan()
        return (z + shift).tanh() * half_l - offset

    def forward(self, x: torch.Tensor):
        """Returns the quantized features (B, dim, T) and codes (B, 1, T)."""
        z = self._bound(self.project_in(x.transpose(1, 2)))
        half_width = self.levels // 2
        # Straight-through form kept on purpose: z + (round(z) - z) is not bit-identical
        # to round(z) in floating point, and the released token ids depend on it.
        z_q = (z + (z.round() - z)) / half_width
        codes = ((z_q * half_width + half_width) * self.basis).sum(dim=-1).to(torch.int32)
        return self.project_out(z_q).transpose(1, 2), codes.unsqueeze(1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """codes (B, 1, T) -> quantized features (B, dim, T)."""
        half_width = self.levels // 2
        digits = (codes.squeeze(1).unsqueeze(-1) // self.basis) % self.levels
        z_q = (digits - half_width) / half_width
        return self.project_out(z_q).transpose(1, 2)


class VectorQuantizer(nn.Module):
    """Factorized, l2-normalized VQ (Improved VQGAN), as used in DAC."""

    def __init__(self, dim: int, codebook_size: int, codebook_dim: int):
        super().__init__()
        self.in_proj = nn.Conv1d(dim, codebook_dim, kernel_size=1)
        self.out_proj = nn.Conv1d(codebook_dim, dim, kernel_size=1)
        self.codebook = nn.Embedding(codebook_size, codebook_dim)

    def forward(self, x: torch.Tensor):
        """x (B, dim, T) -> quantized (B, dim, T), codes (B, T)."""
        z = self.in_proj(x)
        B, D, T = z.shape
        flat = F.normalize(z.transpose(1, 2).reshape(B * T, D))
        codebook = F.normalize(self.codebook.weight)
        dist = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ codebook.t() + codebook.pow(2).sum(1, keepdim=True).t()
        codes = (-dist).max(1)[1].view(B, T)
        z_q = F.embedding(codes, self.codebook.weight).transpose(1, 2)
        # Straight-through form kept on purpose (see FSQ.forward): it determines the
        # residual passed to the next quantizer and hence the released token ids.
        return self.out_proj(z + (z_q - z)), codes

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.embedding(codes, self.codebook.weight).transpose(1, 2))


class ResidualVQ(nn.Module):
    """Residual vector quantization (SoundStream)."""

    def __init__(self, dim: int, num_quantizers: int, codebook_size: int, codebook_dim: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [VectorQuantizer(dim, codebook_size, codebook_dim) for _ in range(num_quantizers)]
        )

    def forward(self, x: torch.Tensor, num_quantizers: int) -> torch.Tensor:
        """x (B, dim, T) -> codes (B, num_quantizers, T)."""
        residual = x
        codes = []
        for layer in self.layers[:num_quantizers]:
            quantized, layer_codes = layer(residual)
            residual = residual - quantized
            codes.append(layer_codes)
        return torch.stack(codes, dim=1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """codes (B, n, T) -> sum of the first n quantized vectors (B, dim, T)."""
        out = 0.0
        for i in range(codes.shape[1]):
            out = out + self.layers[i].decode(codes[:, i])
        return out
