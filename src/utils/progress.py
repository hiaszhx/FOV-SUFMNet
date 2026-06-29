"""Simple experiment progress counter.

Logs lines like::

    实验进度: 第 2/3 场 | seed=43
"""
from __future__ import annotations

import time

from .logging import get_logger

logger = get_logger()


class Progress:
    def __init__(self, total: int, title: str = "实验"):
        self.total = int(total)
        self.title = title
        self.current = 0
        self._start = time.time()
        logger.info("%s总数: 共需 %d 场实验", title, self.total)

    def step(self, desc: str = "") -> None:
        """Advance the counter and log the current position."""
        self.current += 1
        elapsed = time.time() - self._start
        suffix = f" | {desc}" if desc else ""
        logger.info(
            "%s进度: 第 %d/%d 场 (已用时 %.1fs)%s",
            self.title,
            self.current,
            self.total,
            elapsed,
            suffix,
        )

    def done(self) -> None:
        elapsed = time.time() - self._start
        logger.info("%s全部完成: %d 场, 总用时 %.1fs", self.title, self.total, elapsed)
