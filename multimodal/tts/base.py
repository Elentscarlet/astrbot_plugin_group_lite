from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class TTSResult:
    audio_bytes: bytes
    ext: str = "mp3"


class BaseTTSAdapter(ABC):
    """可插拔 TTS 抽象基类：后续对接任意本地 TTS（GPT-SoVITS / Fish-Speech / CosyVoice 等）只需继承实现此方法。"""

    @abstractmethod
    async def synthesize(self, text: str, voice: str | None = None) -> TTSResult:
        """将文本合成为音频二进制数据。"""
