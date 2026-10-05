"""Q-SPT: 16 kHz speech <-> 8 token streams at 6.25 Hz.

Encoding
    semantic: SenseVoice (~16.67 Hz) -> semantic_qformer -> semantic_encoder -> FSQ      (1 x 32768)
    acoustic: acoustic_encoder (12.5 Hz) -> acoustic_qformer (6.25 Hz)
              -> minus the decoded semantic features -> residual VQ                  (7 x 4096)
Decoding
    semantic_decoder(FSQ) + residual VQ -> mask-token upsampling (12.5 Hz) -> transformer -> decoder
"""
import dataclasses
import json
import math
import os
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn

from .layers import ConvNeXtBlock, Transformer, WaveDecoder, WaveEncoder
from .qformer import AcousticQFormer, SemanticQFormer
from .quantizers import FSQ, ResidualVQ

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


@dataclass
class QSPTConfig:
    sample_rate: int = 16000
    latent_dim: int = 512
    # Acoustic branch
    encoder_channels: int = 32
    encoder_strides: List[int] = field(default_factory=lambda: [4, 4, 5, 8, 2])
    acoustic_qformer_layers: int = 3
    acoustic_qformer_heads: int = 8
    acoustic_qformer_ffn_dim: int = 2048
    acoustic_qformer_window: int = 3
    acoustic_qformer_stride: int = 2
    acoustic_codebooks: int = 7
    acoustic_codebook_size: int = 4096
    acoustic_codebook_dim: int = 8
    # Semantic branch
    sensevoice: str = "FunAudioLLM/SenseVoiceSmall"  # Hugging Face repo id or local directory
    sensevoice_dim: int = 512
    semantic_qformer_layers: int = 3
    semantic_qformer_heads: int = 8
    semantic_qformer_ffn_dim: int = 2048
    semantic_qformer_queries: int = 8
    semantic_qformer_window: int = 16
    convnext_dim: int = 768
    convnext_ffn_dim: int = 2048
    convnext_layers: int = 4
    fsq_levels: List[int] = field(default_factory=lambda: [8, 8, 8, 8, 8])
    # Decoder
    upsample_factor: int = 2
    transformer_layers: int = 1
    transformer_heads: int = 8
    transformer_ffn_dim: int = 2048
    decoder_channels: int = 1536
    decoder_rates: List[int] = field(default_factory=lambda: [2, 8, 5, 4, 4])


class QSPT(nn.Module):
    """Q-SPT speech tokenizer.

    Example:
        >>> codec = QSPT.from_pretrained("KU-AGI/Q-SPT").cuda()
        >>> wav, sr = torchaudio.load("speech.wav")
        >>> codes = codec.encode(wav, sr)   # (1, 8, N)
        >>> recon = codec.decode(codes)     # (1, 1, ~N * 2560), 16 kHz
    """

    def __init__(self, config: Optional[QSPTConfig] = None):
        super().__init__()
        cfg = config or QSPTConfig()
        self.config = cfg
        dim = cfg.latent_dim

        self.acoustic_encoder = WaveEncoder(cfg.encoder_channels, cfg.encoder_strides, dim)
        self.acoustic_qformer = AcousticQFormer(
            dim,
            num_layers=cfg.acoustic_qformer_layers,
            num_heads=cfg.acoustic_qformer_heads,
            ffn_dim=cfg.acoustic_qformer_ffn_dim,
            window=cfg.acoustic_qformer_window,
            stride=cfg.acoustic_qformer_stride,
        )
        self.acoustic_quantizer = ResidualVQ(
            dim, cfg.acoustic_codebooks, cfg.acoustic_codebook_size, cfg.acoustic_codebook_dim
        )

        self.semantic_qformer = SemanticQFormer(
            cfg.sensevoice_dim,
            num_layers=cfg.semantic_qformer_layers,
            num_heads=cfg.semantic_qformer_heads,
            ffn_dim=cfg.semantic_qformer_ffn_dim,
            num_queries=cfg.semantic_qformer_queries,
            window=cfg.semantic_qformer_window,
        )
        self.semantic_encoder = nn.Sequential(
            nn.Conv1d(cfg.sensevoice_dim, cfg.convnext_dim, kernel_size=1),
            *[ConvNeXtBlock(cfg.convnext_dim, cfg.convnext_ffn_dim) for _ in range(cfg.convnext_layers)],
        )
        self.semantic_quantizer = FSQ(cfg.convnext_dim, cfg.fsq_levels)
        self.semantic_decoder = nn.Sequential(
            *[ConvNeXtBlock(cfg.convnext_dim, cfg.convnext_ffn_dim) for _ in range(cfg.convnext_layers)],
            nn.Conv1d(cfg.convnext_dim, dim, kernel_size=1),
        )

        self.mask_token = nn.Parameter(torch.zeros(1, dim, 1))
        self.transformer = Transformer(
            dim,
            num_layers=cfg.transformer_layers,
            num_heads=cfg.transformer_heads,
            dim_feedforward=cfg.transformer_ffn_dim,
        )
        self.decoder = WaveDecoder(dim, cfg.decoder_channels, cfg.decoder_rates)
        # SenseVoice is loaded on first use and kept out of the state dict.
        object.__setattr__(self, "_sensevoice", None)

    # ------------------------------------------------------------------ properties

    @property
    def sample_rate(self) -> int:
        return self.config.sample_rate

    @property
    def hop_length(self) -> int:
        """Waveform samples per token frame (2560, i.e. 6.25 Hz at 16 kHz)."""
        return self.acoustic_encoder.hop_length * self.config.acoustic_qformer_stride

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop_length

    @property
    def num_quantizers(self) -> int:
        return 1 + self.config.acoustic_codebooks

    @property
    def device(self) -> torch.device:
        return self.mask_token.device

    def num_tokens(self, num_samples: int) -> int:
        """Number of token frames produced for ``num_samples`` samples of 16 kHz audio."""
        return max(1, math.ceil(num_samples / self.hop_length))

    # --------------------------------------------------------------------- loading

    @classmethod
    def from_pretrained(cls, path_or_repo: str, sensevoice: Optional[str] = None) -> "QSPT":
        """Load weights from a Hugging Face repo id (e.g. ``"KU-AGI/Q-SPT"``) or a local directory.

        Args:
            path_or_repo: Hub repo id or a directory containing ``config.json`` and ``model.safetensors``.
            sensevoice: optional Hub repo id or local directory of SenseVoiceSmall.
        """
        from safetensors.torch import load_file

        if os.path.isdir(path_or_repo):
            config_path = os.path.join(path_or_repo, CONFIG_NAME)
            weights_path = os.path.join(path_or_repo, WEIGHTS_NAME)
        else:
            from huggingface_hub import hf_hub_download

            config_path = hf_hub_download(path_or_repo, CONFIG_NAME)
            weights_path = hf_hub_download(path_or_repo, WEIGHTS_NAME)

        with open(config_path) as f:
            config = QSPTConfig(**json.load(f))
        if sensevoice is not None:
            config.sensevoice = sensevoice

        model = cls(config)
        model.load_state_dict(load_file(weights_path), strict=True)
        return model.eval()

    def save_pretrained(self, save_directory: str) -> None:
        from safetensors.torch import save_file

        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, CONFIG_NAME), "w") as f:
            json.dump(dataclasses.asdict(self.config), f, indent=2)
        state = {k: v.contiguous() for k, v in self.state_dict().items()}
        save_file(state, os.path.join(save_directory, WEIGHTS_NAME), metadata={"format": "pt"})

    def _sensevoice_encoder(self):
        if self._sensevoice is None:
            from .sensevoice import SenseVoiceEncoder

            object.__setattr__(self, "_sensevoice", SenseVoiceEncoder(self.config.sensevoice))
        return self._sensevoice.to(self.device)

    # ---------------------------------------------------------------------- encode

    def _to_mono_16k(self, wav: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """(C, T) or (T,) audio -> (1, 1, T') mono float audio at 16 kHz."""
        wav = wav.float().reshape(-1, wav.shape[-1]).mean(dim=0)
        if sample_rate != self.sample_rate:
            import torchaudio

            wav = torchaudio.functional.resample(wav, sample_rate, self.sample_rate)
        return wav.view(1, 1, -1)

    @torch.no_grad()
    def _encode_utterance(self, wav: torch.Tensor, num_quantizers: int) -> torch.Tensor:
        """(1, 1, T) audio at 16 kHz -> (1, num_quantizers, N) codes."""
        wav = wav.to(self.device)
        acoustic = self.acoustic_qformer(self.acoustic_encoder(wav))
        semantic = self.semantic_qformer(self._sensevoice_encoder()(wav[0, 0]), num_tokens=acoustic.shape[-1])
        semantic, semantic_codes = self.semantic_quantizer(self.semantic_encoder(semantic))
        if num_quantizers == 1:
            return semantic_codes.long()

        residual = acoustic - self.semantic_decoder(semantic)
        acoustic_codes = self.acoustic_quantizer(residual, num_quantizers - 1)
        return torch.cat([semantic_codes.long(), acoustic_codes.long()], dim=1)

    @torch.no_grad()
    def encode(
        self,
        wav: torch.Tensor,
        sample_rate: int = 16000,
        num_quantizers: int = 8,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Convert speech into tokens.

        Args:
            wav: waveform in [-1, 1], either one utterance of shape ``(T,)`` or ``(C, T)``
                (as returned by ``torchaudio.load``) or a padded batch of shape ``(B, C, T)``.
                Multi-channel audio is averaged to mono.
            sample_rate: sample rate of ``wav``; other rates are resampled to 16 kHz.
            num_quantizers: number of token streams to return (1 to 8).
            lengths: valid number of samples of each batch item (only for ``(B, C, T)`` input).

        Returns:
            LongTensor of shape ``(B, num_quantizers, N)`` at 6.25 Hz. Stream 0 holds the
            semantic tokens (32768 codes) and streams 1-7 the acoustic tokens (4096 codes).
            Batch items are encoded one by one and right-padded with 0.
        """
        if self.training:
            raise RuntimeError("Q-SPT must be in eval mode; call model.eval() first.")
        if not 1 <= num_quantizers <= self.num_quantizers:
            raise ValueError(f"num_quantizers must be between 1 and {self.num_quantizers}.")

        if wav.dim() < 3:
            if lengths is not None:
                raise ValueError("lengths is only supported for batched (B, C, T) input.")
            utterances = [wav]
        else:
            if lengths is None:
                lengths = [wav.shape[-1]] * wav.shape[0]
            if len(lengths) != wav.shape[0]:
                raise ValueError("lengths must have one entry per batch item.")
            utterances = [wav[i, :, : int(n)] for i, n in enumerate(lengths)]
        if any(x.shape[-1] == 0 for x in utterances):
            raise ValueError("audio must not be empty.")

        codes = [self._encode_utterance(self._to_mono_16k(x, sample_rate), num_quantizers) for x in utterances]
        out = codes[0].new_zeros(len(codes), num_quantizers, max(c.shape[-1] for c in codes))
        for i, c in enumerate(codes):
            out[i, :, : c.shape[-1]] = c[0]
        return out

    # ---------------------------------------------------------------------- decode

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Convert tokens back into speech.

        Args:
            codes: ``(B, n_q, N)`` tokens with the semantic stream first. Any ``1 <= n_q <= 8``
                works; ``codes[:, :1]`` gives a semantic-only reconstruction.

        Returns:
            ``(B, 1, N * 2560 - 16)`` waveform at 16 kHz.
        """
        if codes.dim() != 3 or not 1 <= codes.shape[1] <= self.num_quantizers:
            raise ValueError(f"codes must have shape (B, n_q, N) with 1 <= n_q <= {self.num_quantizers}.")
        codes = codes.to(self.device).long()
        z = self.semantic_decoder(self.semantic_quantizer.decode(codes[:, :1]))
        if codes.shape[1] > 1:
            z = z + self.acoustic_quantizer.decode(codes[:, 1:])

        # 6.25 Hz -> 12.5 Hz: insert a learned mask token after every frame.
        B, C, N = z.shape
        r = self.config.upsample_factor
        mask = self.mask_token.expand(B, -1, N)
        z = torch.stack([z] + [mask] * (r - 1), dim=-1).reshape(B, C, r * N)

        return self.decoder(self.transformer(z))
