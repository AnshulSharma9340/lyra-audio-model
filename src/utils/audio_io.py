"""Audio I/O helpers — read/write 1-D mono float32 tensors at a target rate."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF


def load_wav(path: str | Path, target_sr: int | None = None, mono: bool = True) -> tuple[torch.Tensor, int]:
    """Return (waveform [T] or [C, T], sample_rate)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # [T, C]
    wav = torch.from_numpy(data.T)  # [C, T]
    if mono and wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if target_sr is not None and sr != target_sr:
        wav = AF.resample(wav, sr, target_sr)
        sr = target_sr
    if mono:
        wav = wav.squeeze(0)
    return wav, sr


def save_wav(path: str | Path, waveform: torch.Tensor, sample_rate: int, bitdepth: int = 16) -> None:
    """Write a 1-D or 2-D [C, T] tensor as WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = waveform.detach().cpu()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    arr = wav.numpy().T  # [T, C]
    subtype = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}.get(bitdepth, "PCM_16")
    sf.write(str(path), arr, sample_rate, subtype=subtype)


def resample(waveform: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    if orig_sr == target_sr:
        return waveform
    return AF.resample(waveform, orig_sr, target_sr)


def rms(waveform: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    return torch.sqrt(torch.mean(waveform ** 2, dim=-1) + eps)


def scale_to_snr(signal: torch.Tensor, noise: torch.Tensor, snr_db: float) -> torch.Tensor:
    """Return a scaled noise tensor that gives the requested SNR vs `signal`."""
    sig_rms = rms(signal)
    noi_rms = rms(noise)
    target = sig_rms / (10.0 ** (snr_db / 20.0))
    return noise * (target / (noi_rms + 1.0e-8))


def peak_normalize(waveform: torch.Tensor, peak: float = 0.99) -> torch.Tensor:
    p = waveform.abs().max()
    if p < 1.0e-8:
        return waveform
    return waveform * (peak / p)
