"""Decoder: mirror of the encoder with U-Net skip connections.

Input  : [B, C_in, F', T]     bottleneck features (from recurrent stage)
         + list of skips      from the encoder (in encoder order — we reverse)
Output : [B, C_out, F_erb, T] decoded features ready for the deep-filter head.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .layers import ConvBlock


class Decoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels: Sequence[int],
        kernel_size: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (1, 2),
        activation: str = "relu",
        skip_connections: bool = True,
    ) -> None:
        super().__init__()
        self.skip = skip_connections
        layers: list[ConvBlock] = []
        prev = in_channels
        for ch in channels:
            in_ch = prev + (prev if skip_connections else 0)
            layers.append(
                ConvBlock(
                    in_channels=in_ch,
                    out_channels=ch,
                    kernel_size=tuple(kernel_size),
                    stride=tuple(stride),
                    activation=activation,
                    norm="batch",
                    causal=True,
                    transposed=True,
                )
            )
            prev = ch
        self.layers = nn.ModuleList(layers)
        self.out_channels = prev

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        """`skips` is the encoder's per-layer outputs in encoder order."""
        rev_skips = list(reversed(skips))
        for i, layer in enumerate(self.layers):
            if self.skip:
                sk = rev_skips[min(i, len(rev_skips) - 1)]
                # Align spatial dims to handle stride mismatches.
                if sk.shape != x.shape:
                    sk = nn.functional.interpolate(
                        sk, size=x.shape[-2:], mode="nearest"
                    )
                x = torch.cat([x, sk], dim=1)
            x = layer(x)
        return x
