"""Lightweight metric tracker."""
from __future__ import annotations

from collections import defaultdict
from typing import Mapping


class MetricTracker:
    def __init__(self) -> None:
        self._sum: dict[str, float] = defaultdict(float)
        self._count: dict[str, int] = defaultdict(int)

    def update(self, values: Mapping, n: int = 1) -> None:
        for k, v in values.items():
            self._sum[k] += float(v) * n
            self._count[k] += n

    def mean(self) -> dict[str, float]:
        return {k: self._sum[k] / max(1, self._count[k]) for k in self._sum}

    def reset(self) -> None:
        self._sum.clear()
        self._count.clear()
