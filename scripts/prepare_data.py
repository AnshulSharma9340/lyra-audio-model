"""CLI: scan the downloaded data root and emit JSONL manifests.

Expects the layout produced by `download_data.py`:

    <data_root>/clean/<corpus>/...wav
    <data_root>/noise/<corpus>/...wav
    <data_root>/rirs/<corpus>/...wav
    <data_root>/aec/...wav         (optional, far-end recordings)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.manifests import scan_directory, write_manifest  # noqa: E402
from src.utils.logging import configure_logging, get_logger  # noqa: E402

log = get_logger(__name__)

GROUPS: dict[str, str] = {
    "clean": "clean",
    "noise": "noise",
    "rir": "rirs",
    "aec_far": "aec",
}


def main() -> None:
    p = argparse.ArgumentParser(description="Build training manifests.")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("./manifests"))
    p.add_argument("--min-duration", type=float, default=0.5)
    p.add_argument("--max-duration", type=float, default=120.0)
    args = p.parse_args()

    configure_logging()
    args.output.mkdir(parents=True, exist_ok=True)

    for name, subdir in GROUPS.items():
        root = args.data_root / subdir
        out = args.output / f"{name}.jsonl"
        records = list(
            scan_directory(
                root,
                tag=name,
                min_duration_s=args.min_duration,
                max_duration_s=args.max_duration,
            )
        )
        if not records:
            log.warning("No audio files under %s — manifest will be empty", root)
        write_manifest(records, out)


if __name__ == "__main__":
    main()
