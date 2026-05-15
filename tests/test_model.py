"""End-to-end shape / forward-pass smoke test for the top-level model."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.models.audio_model import build_model
from src.utils.config import load_config


def test_forward_pass():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "training.yaml")
    model = build_model(cfg).eval()
    sr = cfg["audio"]["sample_rate"]
    T = sr  # 1 second
    mic = torch.randn(1, T) * 0.1
    far = torch.zeros(1, T)
    with torch.no_grad():
        out = model(mic, far_end=far)
    assert out.clean_wav.shape == (1, T)
    assert out.clean_spec.dtype.is_complex
    assert out.vad_logits.dim() == 2
