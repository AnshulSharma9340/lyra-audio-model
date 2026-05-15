"""Encoder: stack of causal 2-D conv blocks that downsample the frequency axis.

Input  : [B, C_in, F_erb, T]    ERB-compressed log-magnitude (+ instantaneous)
Output : [B, C_out, F', T]      latent features
        plus a list of skip tensors for the U-Net decoder.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .layers import ConvBlock


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels: Sequence[int],
        kernel_size: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (1, 2),
        activation: str = "relu",
        norm: str = "batch",
        causal: bool = True,
    ) -> None:
        super().__init__()
        layers: list[ConvBlock] = []
        prev = in_channels
        for ch in channels:
            layers.append(
                ConvBlock(
                    in_channels=prev,
                    out_channels=ch,
                    kernel_size=tuple(kernel_size),
                    stride=tuple(stride),
                    activation=activation,
                    norm=norm,
                    causal=causal,
                )
            )
            prev = ch
        self.layers = nn.ModuleList(layers)
        self.out_channels = prev

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        skips: list[torch.Tensor] = []
        for layer in self.layers:
            x = layer(x)
            skips.append(x)
        return x, skips
