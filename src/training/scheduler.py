"""LR schedulers.

Cosine-with-warmup is the default — linear ramp from 0 to base LR for
`warmup_steps` then cosine decay down to `min_lr_ratio * base_lr`.
"""
from __future__ import annotations

import math
from typing import Mapping

import torch
from torch.optim.lr_scheduler import LambdaLR


def cosine_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cos

    return LambdaLR(optimizer, lr_lambda)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Mapping) -> LambdaLR:
    name = cfg["name"].lower()
    if name == "cosine_warmup":
        return cosine_warmup(
            optimizer,
            warmup_steps=cfg["warmup_steps"],
            total_steps=cfg["total_steps"],
            min_lr_ratio=cfg.get("min_lr_ratio", 0.05),
        )
    raise ValueError(f"Unknown scheduler: {name}")
