"""Objective speech quality metrics.

- PESQ: standard reference-based call-quality metric (ITU-T P.862).
- STOI: short-time objective intelligibility (Taal et al. 2011).
- SI-SDR: scale-invariant SDR — the same one we train against.
- ERLE: Echo Return Loss Enhancement — AEC-specific.
- spectral_l1: simple magnitude-spectrogram L1 for sanity checks.

PESQ requires the input/reference to be 16 kHz mono. STOI works at any rate
but the original reference uses 10 kHz. The helpers below downsample as
needed.
"""
from __future__ import annotations

import numpy as np
import torch
import torchaudio.functional as AF


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().float().numpy()


def pesq_score(estimate: torch.Tensor, target: torch.Tensor, sample_rate: int, mode: str = "wb") -> float:
    """Wideband (mode='wb') PESQ at 16 kHz."""
    from pesq import pesq  # imported lazily so the package isn't a hard requirement

    if sample_rate != 16000:
        estimate = AF.resample(estimate, sample_rate, 16000)
        target = AF.resample(target, sample_rate, 16000)
    e = _to_numpy(estimate.squeeze())
    t = _to_numpy(target.squeeze())
    return float(pesq(16000, t, e, mode))


def stoi_score(estimate: torch.Tensor, target: torch.Tensor, sample_rate: int, extended: bool = False) -> float:
    from pystoi import stoi

    e = _to_numpy(estimate.squeeze())
    t = _to_numpy(target.squeeze())
    return float(stoi(t, e, sample_rate, extended=extended))


def si_sdr_score(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-8) -> float:
    """Higher is better. Reported in dB."""
    s = target - target.mean()
    s_hat = estimate - estimate.mean()
    dot = (s_hat * s).sum()
    energy = (s * s).sum() + eps
    proj = dot / energy * s
    noise = s_hat - proj
    ratio = (proj.pow(2).sum() + eps) / (noise.pow(2).sum() + eps)
    return float(10.0 * torch.log10(ratio))


def erle_score(
    mic_with_echo: torch.Tensor,
    aec_output: torch.Tensor,
    eps: float = 1.0e-10,
) -> float:
    """Echo Return Loss Enhancement (dB). Higher = more echo removed."""
    p_in = mic_with_echo.pow(2).mean()
    p_out = aec_output.pow(2).mean() + eps
    return float(10.0 * torch.log10(p_in / p_out))


def spectral_l1(estimate: torch.Tensor, target: torch.Tensor, n_fft: int = 960) -> float:
    e = torch.stft(estimate, n_fft=n_fft, return_complex=True).abs()
    t = torch.stft(target, n_fft=n_fft, return_complex=True).abs()
    return float((e - t).abs().mean())
