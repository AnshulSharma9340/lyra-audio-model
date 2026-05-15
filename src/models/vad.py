"""Voice Activity Detection head.

A small frame-level binary classifier that taps off the encoder bottleneck.
Used two ways:

1. As a *gate* at inference time — if the probability of speech is low, we can
   skip the heavy denoising forward pass and pass the input through unchanged
   (or attenuated).
2. As an *auxiliary loss* at training time — supervising VAD makes the shared
   encoder features more speech-aware.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange


class VADHead(nn.Module):
    def __init__(self, in_channels: int, freq_bins: int, hidden_size: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        feat = in_channels * freq_bins
        self.net = nn.Sequential(
            nn.Linear(feat, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, F', T] -> logits [B, T]"""
        flat = rearrange(x, "b c f t -> b t (c f)")
        return self.net(flat).squeeze(-1)
