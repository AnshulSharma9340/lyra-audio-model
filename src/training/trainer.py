"""Trainer — owns the training loop and the validation pass.

Responsibilities kept inside this file:
- mixed-precision context
- gradient accumulation + clipping
- per-step logging and per-epoch checkpointing
- early-best tracking

Out-of-scope (kept in their own modules):
- the optimizer / scheduler / loss factories
- the model itself
- the data pipeline
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Mapping

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from ..branding import NAME, VERSION, print_banner
from ..losses.combined import CombinedLoss
from ..models.audio_model import AudioEnhancementModel
from ..signal.stft import STFT
from ..utils.device import count_parameters, move_to_device
from ..utils.logging import get_logger
from .checkpoint import link_best, rotate_checkpoints, save_checkpoint
from .metrics import MetricTracker

log = get_logger(__name__)


def _precision_dtype(name: str) -> torch.dtype:
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]


class Trainer:
    def __init__(
        self,
        model: AudioEnhancementModel,
        loss_fn: CombinedLoss,
        optimizer: torch.optim.Optimizer,
        scheduler,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: Mapping,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.loss_fn = loss_fn.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device

        # CUDA performance knobs — controlled by training.cuda_perf in cfg.
        cuda_perf = cfg["training"].get("cuda_perf", {})
        if device.type == "cuda" and cuda_perf:
            if cuda_perf.get("tf32", True):
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            if cuda_perf.get("cudnn_benchmark", True):
                torch.backends.cudnn.benchmark = True

        self.precision = cfg["training"]["precision"]
        self.dtype = _precision_dtype(self.precision)
        self.use_amp = self.precision in ("fp16", "bf16") and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.precision == "fp16")

        self.grad_clip = float(cfg["training"]["grad_clip_norm"])
        self.grad_accum = int(cfg["training"]["grad_accum_steps"])
        self.log_every = int(cfg["training"]["log_every"])
        self.ckpt_every = int(cfg["training"]["ckpt_every_steps"])

        # Used to recompute clean STFT once per step for the spectral loss.
        self.target_stft = STFT(
            n_fft=cfg["audio"]["n_fft"],
            hop_length=cfg["audio"]["hop_length"],
            win_length=cfg["audio"]["win_length"],
            window=cfg["audio"]["window"],
        ).to(device)

        run_dir = Path(cfg["checkpoint"]["dir"]) / cfg["training"]["run_name"]
        run_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = run_dir
        self.tb = SummaryWriter(run_dir / "tb")

        self.global_step = 0
        self.epoch = 0
        self.best_val = math.inf

        n_params = count_parameters(model) / 1e6
        run = cfg["training"].get("run_name", "default")
        print_banner(
            f"run={run} | params={n_params:.2f}M | precision={self.precision} | device={device}"
        )
        log.info(
            "%s v%s | Trainer ready | run=%s | params=%.2fM | precision=%s | device=%s",
            NAME, VERSION, run, n_params, self.precision, device,
        )

    # ----- inner ops ---------------------------------------------------------

    def _forward_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        noisy = batch["noisy"]
        clean = batch["clean"]
        far = batch["far_end"]
        aec_mask = batch.get("aec_mask")
        ctx = (
            torch.autocast(device_type=self.device.type, dtype=self.dtype)
            if self.use_amp
            else torch.autocast(device_type=self.device.type, enabled=False)
        )
        with ctx:
            out = self.model(noisy, far_end=far)
            with torch.no_grad():
                clean_spec = self.target_stft(clean)
            loss, logs = self.loss_fn(out, clean=clean, clean_spec=clean_spec, aec_mask=aec_mask)
        return loss, logs

    def _train_step(self, batch: dict) -> dict:
        self.model.train()
        loss, logs = self._forward_loss(batch)
        loss = loss / self.grad_accum
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        if (self.global_step + 1) % self.grad_accum == 0:
            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            if self.scaler.is_enabled():
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()
        return {k: float(v) for k, v in logs.items()}

    @torch.no_grad()
    def _validate(self) -> dict[str, float]:
        self.model.eval()
        tracker = MetricTracker()
        for batch in self.val_loader:
            batch = move_to_device(batch, self.device)
            _, logs = self._forward_loss(batch)
            tracker.update({k: float(v) for k, v in logs.items()}, n=batch["noisy"].shape[0])
        return tracker.mean()

    # ----- public ------------------------------------------------------------

    def fit(self, epochs: int) -> None:
        for epoch in range(self.epoch, epochs):
            self.epoch = epoch
            t0 = time.time()
            tracker = MetricTracker()
            for batch in self.train_loader:
                batch = move_to_device(batch, self.device)
                logs = self._train_step(batch)
                tracker.update(logs, n=batch["noisy"].shape[0])
                self.global_step += 1

                if self.global_step % self.log_every == 0:
                    means = tracker.mean()
                    for k, v in means.items():
                        self.tb.add_scalar(f"train/{k}", v, self.global_step)
                    self.tb.add_scalar("train/lr", self.scheduler.get_last_lr()[0], self.global_step)
                    log.info(
                        "step %d | epoch %d | %s",
                        self.global_step,
                        epoch,
                        " ".join(f"{k}={v:.4f}" for k, v in means.items()),
                    )
                    tracker.reset()

                if self.global_step % self.ckpt_every == 0:
                    name = f"step_{self.global_step:08d}.pt"
                    save_checkpoint(
                        self.run_dir / name,
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        step=self.global_step,
                        epoch=epoch,
                    )
                    rotate_checkpoints(self.run_dir, keep_last=self.cfg["checkpoint"]["keep_last"])

            val = self._validate()
            for k, v in val.items():
                self.tb.add_scalar(f"val/{k}", v, self.global_step)
            log.info(
                "EPOCH %d done in %.1fs | val: %s",
                epoch,
                time.time() - t0,
                " ".join(f"{k}={v:.4f}" for k, v in val.items()),
            )

            if val.get("total", math.inf) < self.best_val:
                self.best_val = val["total"]
                name = f"step_{self.global_step:08d}.pt"
                save_checkpoint(
                    self.run_dir / name,
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    step=self.global_step,
                    epoch=epoch,
                    extra={"val": val},
                )
                link_best(self.run_dir, name)

        self.tb.close()
