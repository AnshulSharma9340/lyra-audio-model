"""CLI: train the audio enhancement model."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataloader import build_dataloaders  # noqa: E402
from src.losses.combined import build_loss  # noqa: E402
from src.models.audio_model import build_model  # noqa: E402
from src.training.checkpoint import find_latest_checkpoint, load_checkpoint  # noqa: E402
from src.training.optimizer import build_optimizer  # noqa: E402
from src.training.scheduler import build_scheduler  # noqa: E402
from src.training.trainer import Trainer  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.device import auto_device  # noqa: E402
from src.utils.logging import configure_logging, get_logger  # noqa: E402

log = get_logger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description="Train audio-llm.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--device", default=None, help="cuda | cpu | mps")
    p.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in run_dir")
    args = p.parse_args()

    configure_logging()
    cfg = load_config(args.config)

    torch.manual_seed(cfg["training"]["seed"])
    device = auto_device(args.device)

    model = build_model(cfg)
    loss_fn = build_loss(cfg["loss"], cfg["audio"])
    optimizer = build_optimizer(model, cfg["optimizer"])
    scheduler = build_scheduler(optimizer, cfg["scheduler"])
    train_loader, val_loader = build_dataloaders(
        audio_cfg=cfg["audio"],
        data_cfg=cfg["data"],
        training_cfg=cfg["training"],
    )

    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
    )

    resume_path = cfg["checkpoint"].get("resume_from")
    if args.resume and resume_path is None:
        resume_path = find_latest_checkpoint(trainer.run_dir)
    if resume_path:
        ckpt = load_checkpoint(resume_path, model, optimizer, scheduler, map_location=str(device))
        trainer.global_step = int(ckpt.get("step", 0))
        trainer.epoch = int(ckpt.get("epoch", 0))

    trainer.fit(epochs=cfg["training"]["epochs"])


if __name__ == "__main__":
    main()
