"""ONNX export.

Exports the model as a fixed-batch, dynamic-time graph. The streaming RNN
state is left out of the public ONNX interface for simplicity — clients that
need streaming should export `streaming_step` separately once the model API
stabilises.
"""
from __future__ import annotations

from pathlib import Path

import torch

from ..models.audio_model import AudioEnhancementModel
from ..utils.logging import get_logger

log = get_logger(__name__)


def export_onnx(
    model: AudioEnhancementModel,
    output_path: str | Path,
    sample_rate: int,
    sample_length_s: float = 1.0,
    opset: int = 17,
    dynamic_axes: bool = True,
) -> None:
    model = model.cpu().eval()
    T = int(round(sample_rate * sample_length_s))
    mic = torch.zeros(1, T)
    far = torch.zeros(1, T)

    class _Wrap(torch.nn.Module):
        def __init__(self, inner: AudioEnhancementModel) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, mic_in: torch.Tensor, far_in: torch.Tensor) -> torch.Tensor:
            return self.inner(mic_in, far_end=far_in).clean_wav

    axes = {"mic_in": {1: "time"}, "far_in": {1: "time"}, "clean_out": {1: "time"}} if dynamic_axes else None
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        _Wrap(model),
        (mic, far),
        str(output_path),
        input_names=["mic_in", "far_in"],
        output_names=["clean_out"],
        opset_version=opset,
        dynamic_axes=axes,
        do_constant_folding=True,
    )
    log.info("Exported ONNX -> %s", output_path)
