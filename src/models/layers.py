"""Building-block layers shared across encoder, decoder, and heads.

All convolutions are *causal along the time axis*. We achieve this by
left-padding by (kernel_t - 1) and using zero padding on the right of zero,
so no information leaks from future frames. Frequency axis can be padded
symmetrically because there's no causality requirement there.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CausalConv2d(nn.Module):
    """2-D conv with causal padding on the time axis.

    Expects input shape [B, C, F, T]. Time = last dim, freq = second-to-last.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int] = (1, 1),
        dilation: tuple[int, int] = (1, 1),
        bias: bool = True,
    ) -> None:
        super().__init__()
        kf, kt = kernel_size
        df, dt = dilation
        self.pad_f = ((kf - 1) * df) // 2
        self.pad_t = (kt - 1) * dt
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(self.pad_f, 0),
            dilation=dilation,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.pad(x, (self.pad_t, 0))  # left-pad time
        return self.conv(x)


class CausalConvTranspose2d(nn.Module):
    """Transposed 2-D conv with causal trimming on the time axis."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int] = (1, 1),
        bias: bool = True,
    ) -> None:
        super().__init__()
        kf, kt = kernel_size
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=((kf - 1) // 2, 0),
            bias=bias,
        )
        self.trim_t = kt - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.deconv(x)
        if self.trim_t > 0:
            out = out[..., : -self.trim_t]
        return out


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int] = (1, 1),
        activation: str = "relu",
        norm: str = "batch",
        causal: bool = True,
        transposed: bool = False,
    ) -> None:
        super().__init__()
        Conv = CausalConvTranspose2d if transposed else CausalConv2d
        if not causal:
            raise NotImplementedError("Only causal variants are supported here.")
        self.conv = Conv(in_channels, out_channels, kernel_size, stride=stride, bias=norm != "batch")
        self.norm = self._build_norm(norm, out_channels)
        self.act = self._build_activation(activation)

    @staticmethod
    def _build_norm(name: str, channels: int) -> nn.Module:
        if name == "batch":
            return nn.BatchNorm2d(channels)
        if name == "layer":
            return nn.GroupNorm(1, channels)
        if name == "none":
            return nn.Identity()
        raise ValueError(f"Unknown norm: {name}")

    @staticmethod
    def _build_activation(name: str) -> nn.Module:
        if name == "relu":
            return nn.ReLU(inplace=True)
        if name == "elu":
            return nn.ELU(inplace=True)
        if name == "gelu":
            return nn.GELU()
        if name == "tanh":
            return nn.Tanh()
        raise ValueError(f"Unknown activation: {name}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))
