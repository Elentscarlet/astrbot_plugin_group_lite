from __future__ import annotations

import asyncio
import time


class RateLimiter:
    """轻量并发控制与单用户冷却限流器（保护本地 Tailscale GPU 节点）。"""

    def __init__(self, max_concurrency: int = 1, user_cooldown_sec: int = 20) -> None:
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._cooldown = max(0, user_cooldown_sec)
        self._last_used: dict[str, float] = {}

    def check_cooldown(self, key: str) -> float:
        """返回剩余冷却秒数；0 表示允许调用。"""
        if self._cooldown <= 0:
            return 0.0
        now = time.monotonic()
        last = self._last_used.get(key)
        if last is None:
            return 0.0
        remain = self._cooldown - (now - last)
        return max(0.0, remain)

    def mark_used(self, key: str) -> None:
        self._last_used[key] = time.monotonic()
        # 定期清理过旧记录，防止内存无限增长
        if len(self._last_used) > 2000:
            cutoff = time.monotonic() - max(self._cooldown * 4, 300)
            self._last_used = {k: v for k, v in self._last_used.items() if v >= cutoff}

    @property
    def semaphore(self) -> asyncio.Semaphore:
        return self._semaphore
