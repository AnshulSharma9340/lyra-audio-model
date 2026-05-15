"""Scale-Invariant Signal-to-Distortion Ratio loss.

SI-SDR = 10 log10 ( ||alpha * s||^2 / ||alpha * s - s_hat||^2 )
where alpha = <s_hat, s> / <s, s> projects the estimate onto the target so
absolute gain isn't penalised.

Higher is better → loss is the negative.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def si_sdr_loss(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    """estimate, target: [B, T]. Returns scalar mean loss = -SI-SDR (dB)."""
    if estimate.shape != target.shape:
        raise ValueError(f"Shape mismatch: {estimate.shape} vs {target.shape}")
    # Zero-mean so the projection isn't dominated by DC.
    s = target - target.mean(dim=-1, keepdim=True)
    s_hat = estimate - estimate.mean(dim=-1, keepdim=True)
    dot = (s_hat * s).sum(dim=-1, keepdim=True)
    energy = (s * s).sum(dim=-1, keepdim=True) + eps
    proj = dot / energy * s
    noise = s_hat - proj
    ratio = (proj.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps)
    sdr = 10.0 * torch.log10(ratio)
    return -sdr.mean()


class SISDRLoss(nn.Module):
    def forward(self, estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return si_sdr_loss(estimate, target)
