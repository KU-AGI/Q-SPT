"""Q-Former compressors.

- ``SemanticQFormer``: compresses SenseVoice features (~16.67 Hz) to exactly N tokens (6.25 Hz).
  Shared, tiled queries; causal self-attention; causal sliding-window cross-attention; RoPE.
- ``AcousticQFormer``: compresses waveform-encoder latents (12.5 Hz) to 6.25 Hz with one
  query per overlapping window.
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import apply_rope


class Attention(nn.Module):
    """Multi-head attention followed by a residual connection and LayerNorm (BERT style)."""

    def __init__(self, dim: int, num_heads: int, use_rope: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.use_rope = use_rope
        self.mha = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        pos_q: Optional[torch.Tensor] = None,
        pos_k: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Self-attention if ``context`` is None, otherwise cross-attention to ``context``.

        ``attn_mask`` is a boolean mask where True marks positions that may not be attended.
        """
        if self.use_rope:
            out = self._rope_attention(x, x if context is None else context, attn_mask, pos_q, pos_k)
        else:
            context = x if context is None else context
            out, _ = self.mha(x, context, context, attn_mask=attn_mask,
                              key_padding_mask=key_padding_mask, need_weights=False)
        return self.norm(x + out)

    def _rope_attention(self, x, context, attn_mask, pos_q, pos_k) -> torch.Tensor:
        B, N, C = x.shape
        T = context.shape[1]
        H = self.num_heads
        w, b = self.mha.in_proj_weight, self.mha.in_proj_bias
        if context is x:
            q, k, v = F.linear(x, w, b).chunk(3, dim=-1)
        else:
            q = F.linear(x, w[:C], b[:C])
            k = F.linear(context, w[C:2 * C], b[C:2 * C])
            v = F.linear(context, w[2 * C:], b[2 * C:])
        q = q.view(B, N, H, C // H).transpose(1, 2)
        k = k.view(B, T, H, C // H).transpose(1, 2)
        v = v.view(B, T, H, C // H).transpose(1, 2)
        q, k = apply_rope(q, k, pos_q, pos_k)
        bias = None
        if attn_mask is not None:
            bias = torch.zeros(attn_mask.shape, dtype=q.dtype, device=q.device).masked_fill(attn_mask, float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, bias)
        return self.mha.out_proj(out.transpose(1, 2).reshape(B, N, C))


class QFormerLayer(nn.Module):
    """Self-attention over the queries -> cross-attention to the input features -> FFN."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, use_rope: bool = False):
        super().__init__()
        self.self_attn = Attention(dim, num_heads, use_rope=use_rope)
        self.cross_attn = Attention(dim, num_heads, use_rope=use_rope)
        self.ffn_in = nn.Linear(dim, ffn_dim)
        self.ffn_out = nn.Linear(ffn_dim, dim)
        self.ffn_norm = nn.LayerNorm(dim)

    def forward(
        self,
        queries: torch.Tensor,
        features: torch.Tensor,
        self_mask: Optional[torch.Tensor] = None,
        cross_mask: Optional[torch.Tensor] = None,
        cross_padding_mask: Optional[torch.Tensor] = None,
        self_pos: Optional[torch.Tensor] = None,
        cross_pos_q: Optional[torch.Tensor] = None,
        cross_pos_k: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.self_attn(queries, attn_mask=self_mask, pos_q=self_pos, pos_k=self_pos)
        h = self.cross_attn(h, features, attn_mask=cross_mask, key_padding_mask=cross_padding_mask,
                            pos_q=cross_pos_q, pos_k=cross_pos_k)
        return self.ffn_norm(h + self.ffn_out(F.gelu(self.ffn_in(h))))


class SemanticQFormer(nn.Module):
    """Compresses (B, C, T) features into exactly ``num_tokens`` tokens (B, C, num_tokens).

    Token ``i`` attends to the features ``[end_i - window, end_i)`` with
    ``end_i = ceil((i + 1) * T / num_tokens)``, and to the tokens ``<= i``.
    """

    def __init__(self, dim: int, num_layers: int, num_heads: int, ffn_dim: int,
                 num_queries: int = 8, window: int = 16):
        super().__init__()
        self.window = window
        self.queries = nn.Parameter(torch.zeros(1, num_queries, dim))
        self.input_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([QFormerLayer(dim, num_heads, ffn_dim, use_rope=True) for _ in range(num_layers)])
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        B, C, T = x.shape
        N = num_tokens
        reps = math.ceil(N / self.queries.shape[1])
        h = self.queries.repeat(1, reps, 1)[:, :N].expand(B, -1, -1).contiguous()
        features = self.input_norm(x.transpose(1, 2))

        # RoPE positions: token indices for self-attention; for cross-attention each token
        # is placed at the last feature frame it can see.
        t = torch.arange(T, device=x.device)
        # end_i = ceil((i + 1) * T / N), in exact integer arithmetic.
        end = (((torch.arange(N, device=x.device) + 1) * T + N - 1) // N).clamp(1, T)
        cross_mask = (t[None] >= end[:, None]) | (t[None] < (end - self.window).clamp(min=0)[:, None])
        self_mask = torch.ones(N, N, dtype=torch.bool, device=x.device).triu(diagonal=1)

        for layer in self.layers:
            h = layer(
                h, features,
                self_mask=self_mask,
                cross_mask=cross_mask[None, None],
                self_pos=torch.arange(N, device=x.device),
                cross_pos_q=(end - 1)[None].expand(B, N),
                cross_pos_k=t,
            )
        return self.output_norm(h).transpose(1, 2)


class AcousticQFormer(nn.Module):
    """Compresses (B, C, T) latents to (B, C, ceil(T / stride)): one query per window of frames."""

    def __init__(self, dim: int, num_layers: int, num_heads: int, ffn_dim: int,
                 window: int = 3, stride: int = 2):
        super().__init__()
        self.window = window
        self.stride = stride
        self.queries = nn.Parameter(torch.zeros(1, 1, dim))
        self.input_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([QFormerLayer(dim, num_heads, ffn_dim) for _ in range(num_layers)])
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        L = max(1, math.ceil(T / self.stride))
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        x = F.pad(x, (0, max(0, (L - 1) * self.stride + self.window - T)))

        # (B, C, T) -> (B * L, window, C)
        windows = x.unfold(-1, self.window, self.stride)[:, :, :L]
        windows = windows.permute(0, 2, 3, 1).reshape(B * L, self.window, C)
        frame = torch.arange(L, device=x.device)[:, None] * self.stride + torch.arange(self.window, device=x.device)
        padding_mask = (frame >= T).repeat(B, 1)

        h = self.queries.expand(B * L, -1, -1).contiguous()
        for layer in self.layers:
            h = layer(h, windows, cross_padding_mask=padding_mask)
        return self.output_norm(h).reshape(B, L, C).transpose(1, 2)
