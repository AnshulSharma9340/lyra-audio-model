"""CLI: run the benchmark suite against a held-out manifest pair."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dynamic_mixer import DynamicMixer  # noqa: E402
from src.data.manifests import read_manifest  # noqa: E402
from src.evaluation.benchmark import benchmark_dataset  # noqa: E402
from src.models.audio_model import build_model  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.device import auto_device  # noqa: E402
from src.utils.logging import configure_logging, get_logger  # noqa: E402

log = get_logger(__name__)


def _eval_iter(mixer: DynamicMixer, n: int):
    for _ in range(n):
        s = mixer.sample()
        yield {"noisy": s.noisy, "clean": s.clean, "far_end": s.far_end}


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a trained model.")
    p.add_argument("--config", type=Path, default=Path("configs/inference.yaml"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--clean-manifest", type=Path, required=True)
    p.add_argument("--noise-manifest", type=Path, required=True)
    p.add_argument("--rir-manifest", type=Path, default=None)
    p.add_argument("--num-examples", type=int, default=200)
    p.add_argument("--output", type=Path, default=Path("eval_results.json"))
    p.add_argument("--device", default=None)
    p.add_argument("--no-pesq", action="store_true")
    p.add_argument("--no-stoi", action="store_true")
    args = p.parse_args()

    configure_logging()
    cfg = load_config(args.config)
    device = auto_device(args.device)

    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, map_location=str(device))
    model.to(device)

    mixer = DynamicMixer(
        clean=read_manifest(args.clean_manifest),
        noise=read_manifest(args.noise_manifest),
        rirs=read_manifest(args.rir_manifest) if args.rir_manifest else None,
        sample_rate=cfg["audio"]["sample_rate"],
        segment_length_s=4.0,
        snr_range_db=(0.0, 20.0),
        rir_prob=0.5,
        far_end_prob=0.0,
        seed=2026,
    )

    results = benchmark_dataset(
        model=model,
        examples=_eval_iter(mixer, args.num_examples),
        sample_rate=cfg["audio"]["sample_rate"],
        device=device,
        include_pesq=not args.no_pesq,
        include_stoi=not args.no_stoi,
    )

    log.info("Eval results: %s", results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
