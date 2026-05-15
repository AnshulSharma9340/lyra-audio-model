"""Mix a clean wav and a noise wav at a known SNR to produce a 'noisy' test
input for inference. Also writes the matching clean reference next to it so
downstream tools can compute SNR/SI-SDR before/after.

Usage:
    python scripts/make_noisy_test.py --clean clean.wav --noise noise.wav \
        --snr-db 5 --output noisy.wav
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf


def _rms(x: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.sqrt(np.mean(x ** 2) + eps))


def _scale_to_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    sig_rms = _rms(signal)
    noi_rms = _rms(noise)
    target = sig_rms / (10.0 ** (snr_db / 20.0))
    return noise * (target / (noi_rms + 1e-8))


def _read_mono(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    return data[:, 0], sr


def main() -> None:
    p = argparse.ArgumentParser(description="Mix clean + noise at a target SNR.")
    p.add_argument("--clean", type=Path, required=True)
    p.add_argument("--noise", type=Path, required=True)
    p.add_argument("--snr-db", type=float, default=5.0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clean-out", type=Path, default=None,
                   help="Optional: write the trimmed clean reference here")
    args = p.parse_args()

    clean, sr_c = _read_mono(args.clean)
    noise, sr_n = _read_mono(args.noise)
    if sr_c != sr_n:
        raise SystemExit(f"sample-rate mismatch: clean={sr_c} noise={sr_n}")

    # Match lengths by trim/loop.
    if noise.shape[0] < clean.shape[0]:
        reps = math.ceil(clean.shape[0] / noise.shape[0])
        noise = np.tile(noise, reps)
    noise = noise[: clean.shape[0]]

    noise_scaled = _scale_to_snr(clean, noise, args.snr_db)
    noisy = clean + noise_scaled
    peak = float(np.max(np.abs(noisy))) + 1e-8
    if peak > 0.99:
        noisy = noisy * (0.99 / peak)
        clean = clean * (0.99 / peak)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), noisy.astype(np.float32), sr_c, subtype="FLOAT")
    print(
        f"Wrote {args.output} | sr={sr_c} samples={noisy.shape[0]} "
        f"target_snr={args.snr_db:.1f} dB | clean_rms={_rms(clean):.4f} "
        f"noise_rms={_rms(noise_scaled):.4f}"
    )

    if args.clean_out is not None:
        args.clean_out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(args.clean_out), clean.astype(np.float32), sr_c, subtype="FLOAT")
        print(f"Wrote {args.clean_out} (matched clean reference)")


if __name__ == "__main__":
    main()
