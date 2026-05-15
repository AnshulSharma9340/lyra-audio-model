"""Run the model over a held-out evaluation set and aggregate metrics."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import torch
from tqdm import tqdm

from ..inference.batch import enhance_tensor
from ..models.audio_model import AudioEnhancementModel
from ..utils.logging import get_logger
from .metrics import erle_score, pesq_score, si_sdr_score, spectral_l1, stoi_score

log = get_logger(__name__)


def benchmark_dataset(
    model: AudioEnhancementModel,
    examples: Iterable[dict],
    sample_rate: int,
    device: str | torch.device = "cpu",
    include_pesq: bool = True,
    include_stoi: bool = True,
) -> dict[str, float]:
    """`examples` yields dicts with keys: noisy [T], clean [T], optional far_end [T]."""
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)

    for ex in tqdm(examples, desc="eval"):
        noisy = ex["noisy"]
        clean = ex["clean"]
        far = ex.get("far_end")
        est = enhance_tensor(model, noisy, far_end=far, device=device)

        sums["si_sdr"] += si_sdr_score(est, clean); counts["si_sdr"] += 1
        sums["spec_l1"] += spectral_l1(est, clean); counts["spec_l1"] += 1

        if include_pesq:
            try:
                sums["pesq"] += pesq_score(est, clean, sample_rate); counts["pesq"] += 1
            except Exception as exc:
                log.warning("PESQ skipped: %s", exc)
        if include_stoi:
            try:
                sums["stoi"] += stoi_score(est, clean, sample_rate); counts["stoi"] += 1
            except Exception as exc:
                log.warning("STOI skipped: %s", exc)
        if far is not None and far.abs().sum() > 0:
            sums["erle"] += erle_score(noisy, est); counts["erle"] += 1

    return {k: sums[k] / max(1, counts[k]) for k in sums}
