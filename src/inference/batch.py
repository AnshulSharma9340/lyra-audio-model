"""Offline / batched inference — process an entire utterance at once.

Best for evaluation and offline cleanup. Streaming inference is in
`streaming.py` and is the path you'd use in a real-time call.
"""
from __future__ import annotations

from pathlib import Path

import torch

from ..models.audio_model import AudioEnhancementModel
from ..utils.audio_io import load_wav, save_wav


@torch.no_grad()
def enhance_tensor(
    model: AudioEnhancementModel,
    noisy: torch.Tensor,
    far_end: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """noisy: [T] or [B, T]. Returns the same shape."""
    model.eval()
    if noisy.dim() == 1:
        squeeze = True
        noisy = noisy.unsqueeze(0)
        if far_end is not None and far_end.dim() == 1:
            far_end = far_end.unsqueeze(0)
    else:
        squeeze = False
    noisy = noisy.to(device)
    if far_end is not None:
        far_end = far_end.to(device)
    out = model(noisy, far_end=far_end)
    clean = out.clean_wav.cpu()
    return clean.squeeze(0) if squeeze else clean


def enhance_file(
    model: AudioEnhancementModel,
    input_path: str | Path,
    output_path: str | Path,
    far_path: str | Path | None = None,
    sample_rate: int = 48000,
    device: torch.device | str = "cpu",
) -> None:
    noisy, _ = load_wav(input_path, target_sr=sample_rate, mono=True)
    far = None
    if far_path is not None:
        far, _ = load_wav(far_path, target_sr=sample_rate, mono=True)
        # Pad/trim the far-end to match the mic length.
        if far.shape[-1] < noisy.shape[-1]:
            far = torch.nn.functional.pad(far, (0, noisy.shape[-1] - far.shape[-1]))
        elif far.shape[-1] > noisy.shape[-1]:
            far = far[..., : noisy.shape[-1]]
    clean = enhance_tensor(model, noisy, far_end=far, device=device)
    save_wav(output_path, clean, sample_rate)
