"""Frozen SenseVoiceSmall encoder that provides the semantic input features.

The features are the SenseVoiceSmall hidden states after the main encoder blocks
(before the ``tp_encoders``), with the four prompt frames removed: 512-d at ~16.67 Hz.
"""
import logging
import os

import torch
import torch.nn as nn

NUM_PROMPT_FRAMES = 4


def _download(path_or_repo: str) -> str:
    if os.path.isdir(path_or_repo):
        return path_or_repo
    from huggingface_hub import snapshot_download

    return snapshot_download(
        path_or_repo,
        allow_patterns=["model.pt", "config.yaml", "configuration.json", "am.mvn", "*.bpe.model"],
    )


class SenseVoiceEncoder(nn.Module):
    """16 kHz waveform -> SenseVoice features (1, 512, T)."""

    def __init__(self, path_or_repo: str = "FunAudioLLM/SenseVoiceSmall"):
        super().__init__()
        # Importing FunASR switches the root logger to INFO; restore it to keep the output quiet.
        root = logging.getLogger()
        level, handlers = root.level, root.handlers[:]
        from funasr import AutoModel
        from funasr.frontends.wav_frontend import WavFrontend

        root.setLevel(level)
        root.handlers[:] = handlers

        model = AutoModel(model=_download(path_or_repo), device="cpu", disable_update=True, check_latest=False,
                          log_level="WARNING")
        self.model = model.model.eval().requires_grad_(False)
        # Filterbank front end (runs on CPU). Q-SPT was trained without CMVN.
        self.frontend = WavFrontend(
            cmvn_file=None, fs=16000, window="hamming", n_mels=80,
            frame_length=25, frame_shift=10, lfr_m=7, lfr_n=6, dither=0.0,
        )

    def _add_prompts(self, fbank: torch.Tensor) -> torch.Tensor:
        """Prepend the [language=auto, event, emotion, text-norm=woitn] prompt embeddings."""
        ids = [self.model.lid_dict["auto"], 1, 2, self.model.textnorm_dict["woitn"]]
        prompts = self.model.embed(torch.tensor([ids], device=fbank.device))
        return torch.cat([prompts.expand(fbank.shape[0], -1, -1), fbank], dim=1)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: (T,) waveform in [-1, 1] at 16 kHz."""
        wav = wav.reshape(1, -1).float().cpu()
        fbank, _ = self.frontend(wav, [wav.shape[-1]])

        device = next(self.model.parameters()).device
        encoder = self.model.encoder
        with torch.autocast(device_type=device.type, enabled=False):
            x = self._add_prompts(fbank.to(device))
            x = encoder.embed(x * encoder.output_size() ** 0.5)
            mask = torch.ones(1, 1, x.shape[1], device=device)
            for layer in list(encoder.encoders0) + list(encoder.encoders):
                x, mask = layer(x, mask)[:2]
            x = encoder.after_norm(x)
        return x[:, NUM_PROMPT_FRAMES:].transpose(1, 2).contiguous()
