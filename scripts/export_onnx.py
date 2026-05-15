"""CLI: export a trained checkpoint to ONNX."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.export import export_onnx  # noqa: E402
from src.models.audio_model import build_model  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import configure_logging  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Export model to ONNX.")
    p.add_argument("--config", type=Path, default=Path("configs/inference.yaml"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sample-length-s", type=float, default=1.0)
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()

    configure_logging()
    cfg = load_config(args.config)

    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, map_location="cpu")
    export_onnx(
        model=model,
        output_path=args.output,
        sample_rate=cfg["audio"]["sample_rate"],
        sample_length_s=args.sample_length_s,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()
