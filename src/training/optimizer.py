"""Optimizer factory.

By default we drop weight-decay for biases and norm parameters — the standard
trick to stop normalisation layers from collapsing.
"""
from __future__ import annotations

from typing import Iterable, Mapping

import torch
import torch.nn as nn


def _param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "bn" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_optimizer(model: nn.Module, cfg: Mapping) -> torch.optim.Optimizer:
    name = cfg["name"].lower()
    groups = _param_groups(model, cfg.get("weight_decay", 0.0))
    if name == "adamw":
        return torch.optim.AdamW(
            groups,
            lr=cfg["lr"],
            betas=tuple(cfg.get("betas", (0.9, 0.999))),
            eps=cfg.get("eps", 1.0e-8),
        )
    if name == "adam":
        return torch.optim.Adam(groups, lr=cfg["lr"], betas=tuple(cfg.get("betas", (0.9, 0.999))))
    if name == "sgd":
        return torch.optim.SGD(groups, lr=cfg["lr"], momentum=cfg.get("momentum", 0.9))
    raise ValueError(f"Unknown optimizer: {name}")
