"""Causal GRU bottleneck.

The encoder produces [B, C, F', T]. We collapse the (C, F') axes into a single
feature axis and run a unidirectional GRU along T. Output is reshaped back to
4-D so the decoder can keep its conv-shape contract.

A streaming-friendly state interface is exposed so inference can carry hidden
state across chunks without re-running the GRU on every frame.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from einops import rearrange


class CausalGRU(nn.Module):
    def __init__(
        self,
        in_channels: int,
        freq_bins: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        rnn_type: str = "gru",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.freq_bins = freq_bins
        feat_dim = in_channels * freq_bins
        self.in_proj = nn.Linear(feat_dim, hidden_size)
        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}[rnn_type]
        self.rnn = rnn_cls(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.out_proj = nn.Linear(hidden_size, feat_dim)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn_type = rnn_type

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        h = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        if self.rnn_type == "lstm":
            c = torch.zeros_like(h)
            return (h, c)
        return h

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | tuple]:
        """x: [B, C, F', T] -> [B, C, F', T]"""
        B, C, F_, T = x.shape
        flat = rearrange(x, "b c f t -> b t (c f)")
        flat = self.in_proj(flat)
        out, new_state = self.rnn(flat, state)
        out = self.out_proj(out)
        out = rearrange(out, "b t (c f) -> b c f t", c=C, f=F_)
        return out, new_state
