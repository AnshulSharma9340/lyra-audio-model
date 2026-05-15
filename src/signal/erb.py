"""ERB (Equivalent Rectangular Bandwidth) filterbank.

Compresses a linear-frequency spectrogram into a small number of perceptually
spaced bands. Used to feed the neural network — full-band magnitudes are too
high-dimensional and have wasted resolution at high frequencies.

Reference: Moore & Glasberg 1990. We use the Glasberg-Moore formula for ERB
center frequencies and triangular weighting between adjacent centers.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _hz_to_erb(hz: torch.Tensor) -> torch.Tensor:
    return 21.4 * torch.log10(1.0 + 0.00437 * hz)


def _erb_to_hz(erb: torch.Tensor) -> torch.Tensor:
    return (10.0 ** (erb / 21.4) - 1.0) / 0.00437


def _erb_centers(n_bands: int, fmin: float, fmax: float) -> torch.Tensor:
    e_min = float(_hz_to_erb(torch.tensor(max(fmin, 1.0))))
    e_max = float(_hz_to_erb(torch.tensor(fmax)))
    e = torch.linspace(e_min, e_max, n_bands)
    return _erb_to_hz(e)


def _build_erb_matrix(n_freqs: int, sample_rate: int, n_bands: int, fmin: float, fmax: float) -> torch.Tensor:
    """Triangular ERB bank as a [n_bands, n_freqs] non-negative matrix."""
    centers = _erb_centers(n_bands + 2, fmin, fmax)  # pad on both sides for triangles
    bin_freqs = torch.linspace(0, sample_rate / 2, n_freqs)
    fb = torch.zeros(n_bands, n_freqs)
    for i in range(n_bands):
        f_lo, f_ctr, f_hi = centers[i], centers[i + 1], centers[i + 2]
        rising = (bin_freqs - f_lo) / max(float(f_ctr - f_lo), 1.0e-6)
        falling = (f_hi - bin_freqs) / max(float(f_hi - f_ctr), 1.0e-6)
        tri = torch.clamp(torch.minimum(rising, falling), min=0.0)
        fb[i] = tri
    # Row-normalize so each band sums to 1 (energy-preserving in average).
    norms = fb.sum(dim=1, keepdim=True).clamp(min=1.0e-8)
    return fb / norms


class ERBFilterBank(nn.Module):
    """Linear spectrogram (magnitude) <-> ERB-compressed features."""

    def __init__(
        self,
        n_fft: int = 960,
        sample_rate: int = 48000,
        n_bands: int = 32,
        fmin: float = 0.0,
        fmax: float | None = None,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.n_freqs = n_fft // 2 + 1
        self.sample_rate = sample_rate
        self.n_bands = n_bands
        fmax = fmax if fmax is not None else sample_rate / 2.0
        fb = _build_erb_matrix(self.n_freqs, sample_rate, n_bands, fmin, fmax)
        self.register_buffer("forward_matrix", fb, persistent=False)              # [B, F]
        # Pseudo-inverse for ERB -> linear reconstruction (broadcast back to F bins).
        inv = torch.linalg.pinv(fb)                                                # [F, B]
        self.register_buffer("inverse_matrix", inv, persistent=False)

    def to_erb(self, magnitude: torch.Tensor) -> torch.Tensor:
        """[B, F, T] -> [B, n_bands, T]."""
        return torch.einsum("bf t, k f -> b k t", magnitude, self.forward_matrix)

    def from_erb(self, erb_mag: torch.Tensor) -> torch.Tensor:
        """[B, n_bands, T] -> [B, F, T]."""
        return torch.einsum("b k t, f k -> b f t", erb_mag, self.inverse_matrix)

    def log_erb(self, magnitude: torch.Tensor, eps: float = 1.0e-5) -> torch.Tensor:
        return torch.log(self.to_erb(magnitude) + eps)
