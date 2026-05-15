"""Benchmark a trained checkpoint on a grid of (clean, noise, SNR) mixes.

Picks N held-out LibriSpeech utterances and N ESC-50 noise clips, mixes them
at multiple SNR levels, runs inference, and reports SI-SDR / SDR /
noise-reduction (NR) statistics. Prints a per-SNR table and an overall summary.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.batch import enhance_tensor  # noqa: E402
from src.models.audio_model import build_model  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def _read_mono(path: Path, target_sr: int) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != target_sr:
        x = AF.resample(torch.from_numpy(x), sr, target_sr).numpy()
    return x


def _scale_to_snr(sig: np.ndarray, noi: np.ndarray, snr_db: float) -> np.ndarray:
    s_rms = float(np.sqrt(np.mean(sig ** 2) + 1e-10))
    n_rms = float(np.sqrt(np.mean(noi ** 2) + 1e-10))
    target = s_rms / (10.0 ** (snr_db / 20.0))
    return noi * (target / (n_rms + 1e-10))


def _match_len(clean: np.ndarray, noise: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if noise.shape[0] < clean.shape[0]:
        reps = math.ceil(clean.shape[0] / noise.shape[0])
        noise = np.tile(noise, reps)
    return clean, noise[: clean.shape[0]]


def si_sdr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-10) -> float:
    ref = ref - ref.mean(); est = est - est.mean()
    n = min(ref.size, est.size); ref, est = ref[:n], est[:n]
    s_target = (np.dot(est, ref) / (np.dot(ref, ref) + eps)) * ref
    e_noise = est - s_target
    return float(10.0 * np.log10((np.sum(s_target ** 2) + eps) /
                                 (np.sum(e_noise ** 2) + eps)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config",     type=Path, default=Path("configs/rtx2050.yaml"))
    p.add_argument("--checkpoint", type=Path, default=Path("runs_real/rtx2050/best.pt"))
    p.add_argument("--clean-glob", type=str,  default="data_real/clean/librispeech_devclean/**/*.flac")
    p.add_argument("--noise-glob", type=str,  default="data_real/noise/esc50/*.wav")
    p.add_argument("--n-pairs",    type=int,  default=10)
    p.add_argument("--snrs",       type=str,  default="0,5,10")
    p.add_argument("--max-seconds",type=float,default=4.0,
                   help="Trim each clean clip to this length to keep eval fast.")
    p.add_argument("--device",     type=str,  default="cuda")
    p.add_argument("--seed",       type=int,  default=2026)
    args = p.parse_args()

    rng = random.Random(args.seed)
    sr_target = load_config(args.config)["audio"]["sample_rate"]

    cleans = sorted(Path(".").glob(args.clean_glob))
    noises = sorted(Path(".").glob(args.noise_glob))
    if not cleans or not noises:
        raise SystemExit(f"no files: clean={len(cleans)} noise={len(noises)}")
    rng.shuffle(cleans); rng.shuffle(noises)
    cleans = cleans[: args.n_pairs]
    noises = noises[: args.n_pairs]
    snrs = [float(x) for x in args.snrs.split(",")]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, map_location=str(device))
    model.to(device).eval()

    print(f"\nBenchmarking {args.checkpoint} on {len(cleans)} pairs × {len(snrs)} SNR levels")
    print(f"clean source: {args.clean_glob}")
    print(f"noise source: {args.noise_glob}")
    print(f"sample rate : {sr_target} Hz | max segment: {args.max_seconds:.1f} s\n")

    results: list[dict] = []
    for i, (cpath, npath) in enumerate(zip(cleans, noises)):
        clean = _read_mono(cpath, sr_target)
        noise = _read_mono(npath, sr_target)
        max_n = int(args.max_seconds * sr_target)
        if clean.shape[0] > max_n:
            clean = clean[:max_n]
        clean, noise = _match_len(clean, noise)

        for snr in snrs:
            noisy = clean + _scale_to_snr(clean, noise, snr)
            peak = float(np.max(np.abs(noisy))) + 1e-8
            if peak > 0.99:
                noisy = noisy * (0.99 / peak)
                clean_eq = clean * (0.99 / peak)
            else:
                clean_eq = clean

            with torch.no_grad():
                t = torch.from_numpy(noisy).float()
                enh = enhance_tensor(model, t, far_end=None, device=device).cpu().numpy()

            s_in  = si_sdr(noisy, clean_eq)
            s_out = si_sdr(enh,   clean_eq)
            nr    = 20.0 * math.log10(
                (float(np.sqrt((noisy ** 2).mean())) + 1e-10) /
                (float(np.sqrt(((noisy - enh) ** 2).mean())) + 1e-10))
            results.append(dict(idx=i, snr_in=snr, si_in=s_in, si_out=s_out,
                                delta=s_out - s_in, nr=nr,
                                noise_name=npath.stem, clean_name=cpath.stem))
            print(f"  [{i:02d}] {npath.stem[:32]:<32} @ {snr:>4.1f} dB | "
                  f"in {s_in:>+6.2f}  out {s_out:>+6.2f}  delta {s_out-s_in:>+6.2f} dB")

    print("\n" + "=" * 70)
    print(f"{'SNR (dB)':>10} {'count':>7} {'in (mean)':>11} {'out (mean)':>12} "
          f"{'mean d':>8} {'med d':>10}")
    print("-" * 70)
    for snr in snrs:
        sub = [r for r in results if abs(r["snr_in"] - snr) < 1e-6]
        ins  = np.array([r["si_in"]  for r in sub])
        outs = np.array([r["si_out"] for r in sub])
        d    = outs - ins
        print(f"{snr:>10.1f} {len(sub):>7d} {ins.mean():>+10.2f}  {outs.mean():>+11.2f}  "
              f"{d.mean():>+7.2f}  {np.median(d):>+9.2f}")
    print("-" * 70)
    all_d = np.array([r["delta"] for r in results])
    n_helped = int((all_d > 0).sum())
    print(f"{'OVERALL':>10} {len(results):>7d}  win-rate {n_helped}/{len(results)} "
          f"({100*n_helped/len(results):.0f}%)  mean d {all_d.mean():+.2f} dB  "
          f"median {np.median(all_d):+.2f} dB")


if __name__ == "__main__":
    main()
