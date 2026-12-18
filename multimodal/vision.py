from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path
from typing import Any

from ..memory.db import MemoryDB

logger = logging.getLogger("astrbot_plugin_group_lite.vision")


class VisionService:
    """复用 AstrBot 现有视觉模型的轻量识图服务，内置图片 SHA-256 本地去重缓存。"""

    def __init__(
        self,
        db: MemoryDB,
        prompt: str = "请用简明中文描述这张图片的关键内容、文字或表情包含义，不超过80字。",
        cache_max_items: int = 2000,
        timeout: float = 20.0,
    ) -> None:
        self.db = db
        self.prompt = prompt
        self.cache_max_items = max(100, cache_max_items)
        self.timeout = max(3.0, timeout)
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    async def _compute_image_hash(self, image_ref: str) -> str:
        """优先对图片真实字节做 SHA-256 哈希（识别群内转发的同一张图/表情包），失败则回退 URL 哈希。"""
        ref = (image_ref or "").strip()
        if not ref:
            return ""
        path = Path(ref)
        if not ref.startswith(("http://", "https://")) and path.exists() and path.is_file():
            try:
                data = await asyncio.to_thread(path.read_bytes)
                return hashlib.sha256(data).hexdigest()
            except OSError:
                pass

        if ref.startswith(("http://", "https://")):
            try:
                import aiohttp

                timeout = aiohttp.ClientTimeout(total=6.0)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(ref) as resp:
                        if resp.status == 200:
                            data = await resp.read()
                            if data:
                                return hashlib.sha256(data).hexdigest()
            except Exception:
                pass

        return hashlib.sha256(ref.encode("utf-8", errors="ignore")).hexdigest()

    async def describe_image(
        self, image_ref: str, provider: Any, prompt_override: str | None = None
    ) -> str | None:
        """识别单张图片：先查本地哈希缓存，未命中再调用 AstrBot 图片转述 Provider。"""
        if not image_ref or provider is None:
            return None

        img_hash = await self._compute_image_hash(image_ref)
        if img_hash:
            cached = self.db.get_image_cache(img_hash)
            if cached:
                self.cache_hits += 1
                return cached

        self.cache_misses += 1
        actual_prompt = (prompt_override or self.prompt).strip()
        try:
            resp = await asyncio.wait_for(
                provider.text_chat(
                    prompt=actual_prompt,
                    image_urls=[image_ref],
                    system_prompt="你是简洁的图片描述助手，只输出简短客观的中文描述。",
                ),
                timeout=self.timeout,
            )
            desc = (getattr(resp, "completion_text", "") or "").strip()
            if desc:
                desc = desc.replace("\n", " ")[:180]
                if img_hash:
                    self.db.set_image_cache(img_hash, desc, max_items=self.cache_max_items)
                return desc
        except (asyncio.TimeoutError, Exception) as exc:
            logger.warning("Vision describe failed for %s: %s", image_ref[:60], exc)
        return None

    async def describe_many(
        self,
        image_refs: list[str],
        provider: Any,
        max_images: int = 3,
        prompt_override: str | None = None,
    ) -> list[str]:
        if not image_refs or provider is None:
            return []
        tasks = [
            self.describe_image(ref, provider, prompt_override=prompt_override)
            for ref in image_refs[:max_images]
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        notes: list[str] = []
        for item in results:
            if isinstance(item, str) and item.strip():
                notes.append(item.strip())
        return notes

    def get_stats(self) -> dict[str, int | float]:
        total = self.cache_hits + self.cache_misses
        rate = round(self.cache_hits / total * 100, 1) if total > 0 else 0.0
        return {
            "vision_cache_hits": self.cache_hits,
            "vision_cache_misses": self.cache_misses,
            "vision_cache_hit_rate_pct": rate,
        }
