"""Generate a tiny synthetic dataset that matches the layout produced by
download_data.py + prepare_data.py — purely for smoke-testing the pipeline.

Output layout:
    <root>/clean/synth/clean_XX.wav     (sine sweeps + envelope)
    <root>/noise/synth/noise_XX.wav     (white / pink / band noise)
    <root>/rirs/synth/rir_XX.wav        (decaying exponential)

Real speech datasets (VCTK, DNS) take tens of GB and an hour to download.
This generator takes <1 second and produces a few MB. The model won't *learn*
anything meaningful from sine waves, but every code path runs end-to-end.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf


def _save(path: Path, data: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Always write float32 mono so soundfile.info() is happy.
    sf.write(str(path), data.astype(np.float32), sr, subtype="FLOAT")


def _sine_sweep(duration_s: float, sr: int, f0: float, f1: float, rng: np.random.Generator) -> np.ndarray:
    n = int(round(duration_s * sr))
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    # Linear chirp + gentle AM envelope, plus a touch of harmonic to make it
    # not trivially periodic.
    inst_freq = f0 + (f1 - f0) * (t / duration_s)
    phase = 2.0 * math.pi * np.cumsum(inst_freq) / sr
    sig = 0.6 * np.sin(phase) + 0.2 * np.sin(2.0 * phase)
    env = 0.5 + 0.5 * np.sin(2.0 * math.pi * 1.5 * t)  # 1.5 Hz AM
    sig = sig * env
    sig += 0.005 * rng.standard_normal(n).astype(np.float32)  # tiny dither
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig


def _noise_clip(duration_s: float, sr: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    n = int(round(duration_s * sr))
    x = rng.standard_normal(n).astype(np.float32)
    if kind == "pink":
        # Cheap pink-ish noise via 1/f IIR.
        b = np.array([0.04957526213, -0.06305581334, 0.01483220245], dtype=np.float32)
        a = np.array([1.0, -1.80116083982, 0.80257737639], dtype=np.float32)
        y = np.zeros_like(x)
        for i in range(n):
            y[i] = b[0] * x[i]
            if i >= 1: y[i] += b[1] * x[i - 1] - a[1] * y[i - 1]
            if i >= 2: y[i] += b[2] * x[i - 2] - a[2] * y[i - 2]
        x = y
    elif kind == "band":
        # Narrow-band by mixing one tone into white noise.
        t = np.arange(n) / sr
        x = 0.3 * x + np.sin(2.0 * math.pi * 200.0 * t).astype(np.float32)
    x = x / (np.max(np.abs(x)) + 1e-8) * 0.5
    return x


def _rir(sr: int, rt60_ms: float, rng: np.random.Generator) -> np.ndarray:
    # Exponentially-decaying noise burst — a passable stand-in for a real RIR.
    duration_s = max(0.1, rt60_ms / 1000.0)
    n = int(round(duration_s * sr))
    decay = np.exp(-np.arange(n) / (sr * (rt60_ms / 1000.0) / 6.91))  # ~T60
    burst = rng.standard_normal(n).astype(np.float32) * decay.astype(np.float32)
    burst[0] = 1.0
    burst = burst / (np.max(np.abs(burst)) + 1e-8)
    return burst


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic smoke-test audio data.")
    p.add_argument("--output", type=Path, required=True, help="Root for clean/ noise/ rirs/")
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--n-clean", type=int, default=12)
    p.add_argument("--n-noise", type=int, default=6)
    p.add_argument("--n-rir", type=int, default=4)
    p.add_argument("--clean-duration-s", type=float, default=2.0)
    p.add_argument("--noise-duration-s", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    sr = args.sample_rate
    root = args.output

    for i in range(args.n_clean):
        f0 = float(rng.uniform(120.0, 350.0))
        f1 = float(rng.uniform(800.0, 3000.0))
        wav = _sine_sweep(args.clean_duration_s, sr, f0, f1, rng)
        _save(root / "clean" / "synth" / f"clean_{i:03d}.wav", wav, sr)

    for i in range(args.n_noise):
        kind = ["white", "pink", "band"][i % 3]
        wav = _noise_clip(args.noise_duration_s, sr, kind, rng)
        _save(root / "noise" / "synth" / f"noise_{kind}_{i:03d}.wav", wav, sr)

    for i in range(args.n_rir):
        rt60 = float(rng.uniform(150.0, 600.0))
        wav = _rir(sr, rt60, rng)
        _save(root / "rirs" / "synth" / f"rir_{i:03d}.wav", wav, sr)

    print(
        f"Generated {args.n_clean} clean, {args.n_noise} noise, {args.n_rir} rir "
        f"clips at {sr} Hz under {root}"
    )


if __name__ == "__main__":
    main()
