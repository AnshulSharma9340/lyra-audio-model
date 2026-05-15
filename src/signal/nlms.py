"""Normalised Least-Mean-Squares (NLMS) adaptive filter for linear AEC.

This is the classical first stage of the echo canceller: model the linear
acoustic path from loudspeaker to microphone as an FIR filter, adapt the taps
online to minimise the difference between the predicted echo and the observed
mic signal. What's left (the residual) is fed to the neural post-filter.

Implementation is batched and runs on whatever device the tensors live on,
but the inner sample loop is sequential — that's intrinsic to the algorithm.
For training we don't backprop through NLMS; we run it as a preprocessor.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class NLMS(nn.Module):
    def __init__(self, filter_length: int = 1024, step_size: float = 0.2, regularization: float = 1.0e-6) -> None:
        super().__init__()
        self.filter_length = filter_length
        self.mu = step_size
        self.reg = regularization

    def forward(self, mic: torch.Tensor, far: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            mic: [B, T] microphone signal (contains near-end speech + echo + noise).
            far: [B, T] far-end reference (loudspeaker playback).

        Returns:
            residual: [B, T] mic minus estimated linear echo.
            taps: [B, L] final adapted taps (for logging / further use).
        """
        if mic.shape != far.shape:
            raise ValueError(f"mic {mic.shape} and far {far.shape} must be the same shape")
        B, T = mic.shape
        L = self.filter_length
        device = mic.device
        dtype = mic.dtype

        # Pad far-end on the left so we have history for the first L samples.
        far_padded = torch.nn.functional.pad(far, (L - 1, 0))
        # Build a sliding-window view: [B, T, L] where row t is x[t-L+1 .. t].
        far_unfold = far_padded.unfold(dimension=-1, size=L, step=1)  # [B, T, L]

        taps = torch.zeros(B, L, device=device, dtype=dtype)
        residual = torch.zeros(B, T, device=device, dtype=dtype)

        for t in range(T):
            x = far_unfold[:, t, :]                                # [B, L]
            y_hat = (taps * x).sum(dim=-1)                         # [B]
            e = mic[:, t] - y_hat                                  # [B]
            residual[:, t] = e
            norm = (x * x).sum(dim=-1) + self.reg                  # [B]
            update = (self.mu * e / norm).unsqueeze(-1) * x        # [B, L]
            taps = taps + update

        return residual, taps
