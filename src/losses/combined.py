"""Combined weighted loss across all heads."""
from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn

from ..models.audio_model import ModelOutput
from .si_sdr import si_sdr_loss
from .spectral import AsymmetricSpectralLoss
from .vad_loss import VADBCELoss


class CombinedLoss(nn.Module):
    def __init__(
        self,
        components: list[Mapping],
        audio_cfg: Mapping,
    ) -> None:
        super().__init__()
        self.weights: dict[str, float] = {}
        self.spectral: AsymmetricSpectralLoss | None = None
        self.vad: VADBCELoss | None = None

        for c in components:
            name = c["name"]
            self.weights[name] = float(c["weight"])
            if name == "asymmetric_spectral":
                self.spectral = AsymmetricSpectralLoss(alpha=c.get("alpha", 4.0))
            elif name == "vad_bce":
                self.vad = VADBCELoss(
                    frame_length=audio_cfg["win_length"],
                    hop_length=audio_cfg["hop_length"],
                )

    def forward(
        self,
        out: ModelOutput,
        clean: torch.Tensor,
        clean_spec: torch.Tensor,
        aec_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logs: dict[str, torch.Tensor] = {}
        total = torch.zeros((), device=clean.device)

        if "si_sdr" in self.weights:
            l = si_sdr_loss(out.clean_wav, clean)
            logs["si_sdr"] = l.detach()
            total = total + self.weights["si_sdr"] * l

        if self.spectral is not None and "asymmetric_spectral" in self.weights:
            l = self.spectral(out.clean_spec, clean_spec)
            logs["asymmetric_spectral"] = l.detach()
            total = total + self.weights["asymmetric_spectral"] * l

        if self.vad is not None and "vad_bce" in self.weights:
            l = self.vad(out.vad_logits, clean)
            logs["vad_bce"] = l.detach()
            total = total + self.weights["vad_bce"] * l

        if (
            "aec_si_sdr" in self.weights
            and out.aec_residual_wav is not None
            and aec_mask is not None
        ):
            # Only count AEC loss on examples that actually contain echo.
            mask = aec_mask.bool()
            if mask.any():
                l = si_sdr_loss(out.aec_residual_wav[mask], clean[mask])
                logs["aec_si_sdr"] = l.detach()
                total = total + self.weights["aec_si_sdr"] * l

        logs["total"] = total.detach()
        return total, logs


def build_loss(loss_cfg: Mapping, audio_cfg: Mapping) -> CombinedLoss:
    return CombinedLoss(components=loss_cfg["components"], audio_cfg=audio_cfg)
