"""Streaming, chunk-by-chunk inference.

Designed to mirror what a real-time call stack does: feed one frame in at a
time, get one frame out, with no peeking at the future. The GRU and AEC
post-filter states are carried across calls. Each `push` call must be exactly
`hop_length` samples; the buffer holds enough history to form a full STFT
window.
"""
from __future__ import annotations

import torch

from ..models.audio_model import AudioEnhancementModel
from ..signal.overlap_add import OverlapAdd
from ..signal.stft import ISTFT, STFT


class StreamingEnhancer:
    def __init__(
        self,
        model: AudioEnhancementModel,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        win_length: int,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.device = torch.device(device)
        self.sr = sample_rate
        self.n_fft = n_fft
        self.hop = hop_length
        self.win = win_length

        self.stft = STFT(n_fft=n_fft, hop_length=hop_length, win_length=win_length).to(device)
        self.istft = ISTFT(n_fft=n_fft, hop_length=hop_length, win_length=win_length).to(device)
        self.ola = OverlapAdd(frame_length=win_length, hop_length=hop_length).to(device)

        self._mic_buf = torch.zeros(win_length, device=self.device)
        self._far_buf = torch.zeros(win_length, device=self.device)
        self._rnn_state: torch.Tensor | None = None
        self._aec_state: torch.Tensor | None = None

    def reset(self) -> None:
        self._mic_buf.zero_()
        self._far_buf.zero_()
        self._rnn_state = None
        self._aec_state = None
        self.ola.reset()

    @torch.no_grad()
    def push(self, mic_chunk: torch.Tensor, far_chunk: torch.Tensor | None = None) -> torch.Tensor:
        """Push `hop_length` samples in, return `hop_length` cleaned samples."""
        if mic_chunk.shape[-1] != self.hop:
            raise ValueError(f"Expected hop_length={self.hop} samples, got {mic_chunk.shape[-1]}")
        mic_chunk = mic_chunk.to(self.device).flatten()

        # Slide buffers.
        self._mic_buf = torch.cat([self._mic_buf[self.hop :], mic_chunk])
        if far_chunk is not None:
            far_chunk = far_chunk.to(self.device).flatten()
            self._far_buf = torch.cat([self._far_buf[self.hop :], far_chunk])
        else:
            self._far_buf = torch.cat([self._far_buf[self.hop :], torch.zeros(self.hop, device=self.device)])

        # Run one-frame forward pass through the full model graph.
        mic = self._mic_buf.unsqueeze(0)                            # [1, win]
        far = self._far_buf.unsqueeze(0) if far_chunk is not None else None
        out = self.model(mic, far_end=far)

        # Window + overlap-add the most recent finished frame.
        cleaned_frame = out.clean_wav[0, -self.win :]
        finished = self.ola.push(cleaned_frame)
        return finished
