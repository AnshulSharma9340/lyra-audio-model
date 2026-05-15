"""Torch STFT / ISTFT modules.

Wraps `torch.stft` / `torch.istft` so they're picklable and ONNX-friendly.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class STFT(nn.Module):
    def __init__(
        self,
        n_fft: int = 960,
        hop_length: int = 480,
        win_length: int | None = None,
        window: str = "hann",
        center: bool = True,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.center = center
        if window == "hann":
            win = torch.hann_window(self.win_length)
        else:
            raise ValueError(f"Unsupported window: {window}")
        self.register_buffer("window", win, persistent=False)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """[B, T] -> [B, F, T'] complex tensor."""
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        spec = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            return_complex=True,
        )
        return spec


class ISTFT(nn.Module):
    def __init__(
        self,
        n_fft: int = 960,
        hop_length: int = 480,
        win_length: int | None = None,
        window: str = "hann",
        center: bool = True,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.center = center
        if window == "hann":
            win = torch.hann_window(self.win_length)
        else:
            raise ValueError(f"Unsupported window: {window}")
        self.register_buffer("window", win, persistent=False)

    def forward(self, spec: torch.Tensor, length: int | None = None) -> torch.Tensor:
        """[B, F, T'] complex -> [B, T]."""
        wav = torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            length=length,
            return_complex=False,
        )
        return wav
