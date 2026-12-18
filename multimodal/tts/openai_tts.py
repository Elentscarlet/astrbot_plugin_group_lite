from __future__ import annotations

from ..t2i.base import ServiceOfflineError
from .base import BaseTTSAdapter, TTSResult


class OpenAITTSAdapter(BaseTTSAdapter):
    """OpenAI 兼容 `/v1/audio/speech` TTS 适配器（兼容 Fish-Speech / 部分本地代理 / OpenAI）。"""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "tts-1",
        default_voice: str = "alloy",
        response_format: str = "mp3",
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.default_voice = default_voice
        self.response_format = response_format or "mp3"
        self.timeout = max(5.0, timeout)

    async def synthesize(self, text: str, voice: str | None = None) -> TTSResult:
        url = f"{self.base_url}/audio/speech"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "input": text,
            "voice": voice or self.default_voice,
            "response_format": self.response_format,
        }
        import aiohttp

        client_timeout = aiohttp.ClientTimeout(connect=4.0, total=self.timeout)
        try:
            async with aiohttp.ClientSession(timeout=client_timeout) as session:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        err = await resp.text()
                        raise RuntimeError(f"TTS 合成失败 HTTP {resp.status}: {err[:200]}")
                    audio = await resp.read()
                    if not audio:
                        raise RuntimeError("TTS 返回了空音频")
                    return TTSResult(audio_bytes=audio, ext=self.response_format)
        except (aiohttp.ClientConnectorError, aiohttp.ServerTimeoutError) as exc:
            raise ServiceOfflineError(f"无法连接到本地 TTS 服务 ({self.base_url}): {exc}") from exc
