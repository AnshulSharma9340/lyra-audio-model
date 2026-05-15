"""Streaming overlap-add buffer.

The torch ISTFT already does overlap-add internally per call, but for true
sample-by-sample streaming (one frame in -> one frame of samples out) we keep
our own ring buffer so adjacent frames cross-fade without clicks.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class OverlapAdd(nn.Module):
    def __init__(self, frame_length: int, hop_length: int, window: str = "hann") -> None:
        super().__init__()
        if window == "hann":
            win = torch.hann_window(frame_length)
        else:
            raise ValueError(f"Unsupported window: {window}")
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.register_buffer("window", win, persistent=False)
        self.register_buffer("buffer", torch.zeros(frame_length), persistent=False)

    def reset(self) -> None:
        self.buffer.zero_()

    def push(self, frame: torch.Tensor) -> torch.Tensor:
        """Push one windowed frame, return `hop_length` finished output samples."""
        if frame.shape[-1] != self.frame_length:
            raise ValueError(f"Expected frame length {self.frame_length}, got {frame.shape[-1]}")
        windowed = frame * self.window
        self.buffer = self.buffer + windowed
        out = self.buffer[: self.hop_length].clone()
        # Shift the buffer left by hop_length, padding the tail with zeros.
        shifted = torch.zeros_like(self.buffer)
        shifted[: self.frame_length - self.hop_length] = self.buffer[self.hop_length :]
        self.buffer = shifted
        return out
