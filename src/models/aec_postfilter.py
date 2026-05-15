"""Neural AEC post-filter.

Stage A (NLMS) removes the linear echo. What's left — non-linear distortions
from the loudspeaker, late reflections the NLMS hasn't converged on yet,
double-talk artefacts — gets cleaned up by this small recurrent head.

Inputs (per frame, per freq bin):
    - magnitude of the mic signal (or NLMS residual)
    - magnitude of the far-end reference
    - magnitude of the predicted echo (NLMS output)
    - cosine of the phase difference between mic and far-end

Output: a complex mask that's multiplied onto the NLMS residual spectrum.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import CausalConv2d


class AECPostFilter(nn.Module):
    def __init__(self, in_channels: int = 4, hidden_size: int = 64, n_freqs: int | None = None) -> None:
        super().__init__()
        self.conv1 = CausalConv2d(in_channels, hidden_size, kernel_size=(3, 3))
        self.conv2 = CausalConv2d(hidden_size, hidden_size, kernel_size=(3, 3))
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.head_real = CausalConv2d(hidden_size, 1, kernel_size=(1, 1))
        self.head_imag = CausalConv2d(hidden_size, 1, kernel_size=(1, 1))
        self.n_freqs = n_freqs

    def forward(
        self,
        residual_spec: torch.Tensor,
        far_spec: torch.Tensor,
        echo_estimate_spec: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All specs are [B, F, T] complex.

        Returns (cleaned_residual_spec, new_state).
        """
        eps = 1.0e-6
        mic_mag = residual_spec.abs().clamp(min=eps).log()
        far_mag = far_spec.abs().clamp(min=eps).log()
        echo_mag = echo_estimate_spec.abs().clamp(min=eps).log()
        # Phase coherence between mic residual and far-end.
        phase_diff = torch.cos(residual_spec.angle() - far_spec.angle())

        feats = torch.stack([mic_mag, far_mag, echo_mag, phase_diff], dim=1)  # [B, 4, F, T]
        h = nn.functional.relu(self.conv1(feats))
        h = nn.functional.relu(self.conv2(h))

        B, C, F_, T = h.shape
        flat = h.mean(dim=2).transpose(1, 2)             # [B, T, C] — pool over freq for the RNN
        rnn_out, new_state = self.gru(flat, state)
        rnn_out = rnn_out.transpose(1, 2).unsqueeze(2).expand(B, C, F_, T)
        h = h + rnn_out                                  # additive residual

        re = self.head_real(h).squeeze(1)
        im = self.head_imag(h).squeeze(1)
        mask = torch.complex(torch.tanh(re), torch.tanh(im))
        return residual_spec * mask, new_state
