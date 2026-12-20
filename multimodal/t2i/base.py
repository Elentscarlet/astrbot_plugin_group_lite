from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class ServiceOfflineError(RuntimeError):
    """本地 Tailscale 节点不可达或超时时抛出，供上层优雅降级提示。"""


@dataclass
class T2IResult:
    image_bytes: bytes
    ext: str = "png"
    revised_prompt: str = ""


class BaseT2IAdapter(ABC):
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        loras: str = "",
    ) -> T2IResult:
        """异步生成图片并返回二进制内容。"""
