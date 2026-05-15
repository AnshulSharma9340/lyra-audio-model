"""Shape + round-trip tests for the signal-processing layer."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.signal.erb import ERBFilterBank
from src.signal.nlms import NLMS
from src.signal.stft import ISTFT, STFT


def test_stft_istft_roundtrip():
    sr = 48000
    x = torch.randn(2, sr)  # 1 second of noise, batch=2
    stft = STFT(n_fft=960, hop_length=480, win_length=960)
    istft = ISTFT(n_fft=960, hop_length=480, win_length=960)
    X = stft(x)
    assert X.dtype.is_complex
    y = istft(X, length=sr)
    assert y.shape == x.shape
    # Roundtrip should reconstruct closely (Hann + COLA condition is satisfied).
    assert torch.allclose(y, x, atol=1.0e-4)


def test_erb_forward_inverse_shapes():
    sr = 48000
    erb = ERBFilterBank(n_fft=960, sample_rate=sr, n_bands=32)
    mag = torch.randn(2, 481, 100).abs()
    erb_mag = erb.to_erb(mag)
    assert erb_mag.shape == (2, 32, 100)
    recon = erb.from_erb(erb_mag)
    assert recon.shape == mag.shape


def test_nlms_residual_smaller_than_input():
    torch.manual_seed(0)
    far = torch.randn(1, 2000) * 0.5
    # Echo is a 3-tap convolution of far-end with a known impulse response.
    h = torch.tensor([0.8, -0.3, 0.1])
    echo = torch.nn.functional.conv1d(
        far.unsqueeze(0), h.flip(0).view(1, 1, -1), padding=2
    ).squeeze(0)[:, :2000]
    near = 0.01 * torch.randn_like(far)  # near-end "speech" — quiet noise
    mic = echo + near
    nlms = NLMS(filter_length=64, step_size=0.5)
    residual, _ = nlms(mic, far)
    # After convergence, residual energy should be a fraction of the mic energy.
    assert residual.pow(2).mean() < 0.5 * mic.pow(2).mean()
