"""VAD binary cross-entropy.

Labels are derived on the fly from the clean target — a frame is speech-active
if its RMS exceeds an adaptive threshold. We supply the threshold relative to
the per-utterance peak so it's robust to gain.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def derive_vad_labels(
    clean_wav: torch.Tensor,
    frame_length: int,
    hop_length: int,
    rel_db_threshold: float = -40.0,
) -> torch.Tensor:
    """[B, T] -> [B, n_frames] in {0.0, 1.0}."""
    B, T = clean_wav.shape
    # Frame and compute per-frame RMS.
    n_frames = 1 + (T - frame_length) // hop_length if T >= frame_length else 1
    pad = max(0, frame_length + (n_frames - 1) * hop_length - T)
    if pad > 0:
        clean_wav = F.pad(clean_wav, (0, pad))
    frames = clean_wav.unfold(-1, frame_length, hop_length)  # [B, n_frames, frame_length]
    rms = frames.pow(2).mean(dim=-1).sqrt() + 1.0e-9
    peak = rms.amax(dim=-1, keepdim=True).clamp(min=1.0e-9)
    rel_db = 20.0 * torch.log10(rms / peak)
    return (rel_db > rel_db_threshold).float()


class VADBCELoss(nn.Module):
    def __init__(
        self,
        frame_length: int,
        hop_length: int,
        rel_db_threshold: float = -40.0,
        pos_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.rel_db_threshold = rel_db_threshold
        self.register_buffer("pos_weight", torch.tensor([pos_weight]), persistent=False)

    def forward(self, vad_logits: torch.Tensor, clean_wav: torch.Tensor) -> torch.Tensor:
        labels = derive_vad_labels(
            clean_wav, self.frame_length, self.hop_length, self.rel_db_threshold
        )
        # Align lengths — STFT center=True may add +/-1 frame.
        T = min(vad_logits.shape[-1], labels.shape[-1])
        return F.binary_cross_entropy_with_logits(
            vad_logits[..., :T], labels[..., :T], pos_weight=self.pos_weight
        )
