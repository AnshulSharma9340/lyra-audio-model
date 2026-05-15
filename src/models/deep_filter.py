"""Deep Filtering head.

Instead of predicting a real-valued gain mask per (t, k), the network outputs a
short complex FIR filter `h_i(t, k)` for i = 0 .. N-1. The cleaned spectrum is

    Y(t, k) = sum_{i=0..N-1} h_i(t, k) * X(t - i, k)

This corrects both magnitude *and* phase, eliminating the watery / robotic
artefacts of pure magnitude masking. For high-frequency bins (where phase
matters less and compute matters more) we fall back to a simple real gain
mask — toggled via `n_freqs_low` / `upper_band_gain` in the config.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import CausalConv2d


class DeepFilterHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_fft: int,
        order: int = 5,
        n_freqs_low: int = 64,
        upper_band_gain: bool = True,
    ) -> None:
        super().__init__()
        self.n_freqs = n_fft // 2 + 1
        self.n_freqs_low = min(n_freqs_low, self.n_freqs)
        self.order = order
        self.upper_band_gain = upper_band_gain

        # Low-band: 2 (real, imag) * order channels per (t, k).
        low_out = 2 * order
        self.low_head = CausalConv2d(in_channels, low_out, kernel_size=(3, 3))

        if upper_band_gain and self.n_freqs_low < self.n_freqs:
            self.high_head = CausalConv2d(in_channels, 1, kernel_size=(3, 3))
        else:
            self.high_head = None

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """features: [B, C, F_decoded, T] — F_decoded must equal n_freqs.

        Returns:
            low_filter: [B, order, n_freqs_low, T] complex
            high_gain:  [B, n_freqs - n_freqs_low, T] real, in [0, 1]   (or None)
        """
        if features.shape[-2] != self.n_freqs:
            raise ValueError(
                f"DeepFilterHead expects F == {self.n_freqs}, got {features.shape[-2]}"
            )
        low = self.low_head(features[..., : self.n_freqs_low, :])
        re, im = low.chunk(2, dim=1)
        # torch.complex requires float/double; under bf16/fp16 autocast we must cast back.
        low_complex = torch.complex(re.float(), im.float())  # [B, order, n_freqs_low, T]

        high_gain = None
        if self.high_head is not None:
            high = features[..., self.n_freqs_low :, :]
            high_gain = torch.sigmoid(self.high_head(high)).squeeze(1)

        return {"low_filter": low_complex, "high_gain": high_gain}


def apply_deep_filter(
    spec: torch.Tensor,
    low_filter: torch.Tensor,
    high_gain: torch.Tensor | None,
    n_freqs_low: int,
) -> torch.Tensor:
    """Apply the predicted filter to the noisy spectrum.

    Args:
        spec: [B, F, T] complex — input noisy spectrum.
        low_filter: [B, order, n_freqs_low, T] complex.
        high_gain: [B, F - n_freqs_low, T] real, or None.

    Returns:
        cleaned: [B, F, T] complex.
    """
    B, F_, T = spec.shape
    order = low_filter.shape[1]

    # Pad spec along time so we can index t-i for i = 0..order-1 without going OOB.
    spec_padded = F_pad_time(spec, order - 1)
    # Build a windowed view: for each t, gather x[t-i] for i = 0..order-1.
    # We construct an order-deep stack by shifting time.
    stacks = []
    for i in range(order):
        stacks.append(spec_padded[..., order - 1 - i : order - 1 - i + T])
    stack = torch.stack(stacks, dim=1)  # [B, order, F, T] complex

    low_stack = stack[:, :, :n_freqs_low, :]                 # [B, order, n_freqs_low, T]
    low_out = (low_filter * low_stack).sum(dim=1)            # [B, n_freqs_low, T] complex

    if high_gain is not None:
        high_in = spec[:, n_freqs_low:, :]
        high_out = high_in * high_gain                       # complex * real broadcast
        out = torch.cat([low_out, high_out], dim=1)
    else:
        # If no upper-band head, leave high freqs unchanged (or you could repeat).
        if F_ > n_freqs_low:
            out = torch.cat([low_out, spec[:, n_freqs_low:, :]], dim=1)
        else:
            out = low_out
    return out


def F_pad_time(spec: torch.Tensor, pad_left: int) -> torch.Tensor:
    """Left-pad along the last (time) axis for complex tensors."""
    if pad_left <= 0:
        return spec
    real = F.pad(spec.real, (pad_left, 0))
    imag = F.pad(spec.imag, (pad_left, 0))
    return torch.complex(real, imag)
