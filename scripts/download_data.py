"""CLI: download the starter training-data bundle."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.download import fetch_bundle  # noqa: E402
from src.utils.logging import configure_logging  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Download audio-llm training data.")
    p.add_argument("--bundle", default="starter")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    configure_logging()
    fetch_bundle(args.bundle, args.output)


if __name__ == "__main__":
    main()
