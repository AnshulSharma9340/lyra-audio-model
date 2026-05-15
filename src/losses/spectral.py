"""Asymmetric spectral loss.

Penalises over-suppression of speech much more than under-suppression of
noise. Built on power-compressed magnitudes (||X|^c) to weight perceptually
important regions and on the complex spectrogram for phase awareness.

    L = ||clean^c - est^c||_2^2
    +  alpha * relu(clean^c - est^c)_2^2          # extra hit when est < clean
    +  beta  * ||clean_complex^c - est_complex^c||_2^2

Defaults match common DeepFilterNet ablations.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AsymmetricSpectralLoss(nn.Module):
    def __init__(
        self,
        compression: float = 0.3,
        alpha: float = 4.0,
        beta: float = 0.5,
        eps: float = 1.0e-8,
    ) -> None:
        super().__init__()
        self.c = compression
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def _compress_mag(self, spec: torch.Tensor) -> torch.Tensor:
        return spec.abs().clamp(min=self.eps).pow(self.c)

    def _compress_complex(self, spec: torch.Tensor) -> torch.Tensor:
        mag = self._compress_mag(spec)
        phase = spec / (spec.abs().clamp(min=self.eps))
        return mag * phase

    def forward(self, est_spec: torch.Tensor, target_spec: torch.Tensor) -> torch.Tensor:
        est_m = self._compress_mag(est_spec)
        tgt_m = self._compress_mag(target_spec)

        mag_l2 = (est_m - tgt_m).pow(2).mean()
        # Penalise over-suppression: target > estimate.
        gap = torch.relu(tgt_m - est_m)
        asym = gap.pow(2).mean()

        est_c = self._compress_complex(est_spec)
        tgt_c = self._compress_complex(target_spec)
        cplx_l2 = (est_c - tgt_c).abs().pow(2).mean()

        return mag_l2 + self.alpha * asym + self.beta * cplx_l2
