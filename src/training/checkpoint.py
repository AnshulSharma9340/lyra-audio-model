"""Checkpoint save/load — keeps the last N + a `best.pt` symlink."""
from __future__ import annotations

import os
import shutil
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from ..branding import NAME, VERSION
from ..utils.logging import get_logger

log = get_logger(__name__)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    step: int = 0,
    epoch: int = 0,
    extra: Mapping | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "step": step,
        "epoch": epoch,
        "produced_by": NAME,
        "version": VERSION,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler"] = scheduler.state_dict()
    if extra:
        payload["extra"] = dict(extra) if not is_dataclass(extra) else asdict(extra)
    torch.save(payload, path)
    log.info("Saved checkpoint -> %s (step=%d, epoch=%d)", path, step, epoch)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    map_location: str = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location)
    model.load_state_dict(payload["model"], strict=strict)
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and "scheduler" in payload and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(payload["scheduler"])
    produced = payload.get("produced_by", "?")
    ver = payload.get("version", "?")
    log.info("Loaded checkpoint <- %s (produced by %s v%s)", path, produced, ver)
    return payload


def find_latest_checkpoint(directory: str | Path) -> Path | None:
    d = Path(directory)
    if not d.exists():
        return None
    candidates = sorted(d.glob("step_*.pt"))
    return candidates[-1] if candidates else None


def rotate_checkpoints(directory: str | Path, keep_last: int) -> None:
    d = Path(directory)
    files = sorted(d.glob("step_*.pt"))
    for old in files[:-keep_last]:
        try:
            old.unlink()
        except OSError as exc:
            log.warning("Could not delete %s: %s", old, exc)


def link_best(directory: str | Path, src_name: str) -> None:
    d = Path(directory)
    best = d / "best.pt"
    if best.exists() or best.is_symlink():
        best.unlink()
    src = d / src_name
    try:
        os.symlink(src.name, best)
    except OSError:
        # Fall back to copy on platforms without symlink privileges.
        shutil.copy2(src, best)
