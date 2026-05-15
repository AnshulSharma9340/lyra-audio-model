"""CLI: enhance a single noisy wav file."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.batch import enhance_file  # noqa: E402
from src.models.audio_model import build_model  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.device import auto_device  # noqa: E402
from src.utils.logging import configure_logging  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Enhance a noisy wav.")
    p.add_argument("--config", type=Path, default=Path("configs/inference.yaml"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--far-end", type=Path, default=None, help="Optional far-end reference wav for AEC")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    configure_logging()
    cfg = load_config(args.config)
    device = auto_device(args.device)

    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, map_location=str(device))
    model.to(device)

    enhance_file(
        model=model,
        input_path=args.input,
        output_path=args.output,
        far_path=args.far_end,
        sample_rate=cfg["audio"]["sample_rate"],
        device=device,
    )


if __name__ == "__main__":
    main()
