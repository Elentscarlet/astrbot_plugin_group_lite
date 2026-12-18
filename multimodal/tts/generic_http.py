from __future__ import annotations

import base64
import json
from typing import Any

from ..t2i.base import ServiceOfflineError
from .base import BaseTTSAdapter, TTSResult


class GenericHTTPTTSAdapter(BaseTTSAdapter):
    """通用 HTTP JSON 模板 TTS 适配器（方便零代码对接 GPT-SoVITS / CosyVoice / F5-TTS 等本地服务）。"""

    def __init__(
        self,
        endpoint: str,
        body_template: str = '{"text": "{{text}}", "voice": "{{voice}}"}',
        api_key: str = "",
        default_voice: str = "default",
        default_ext: str = "wav",
        timeout: float = 30.0,
    ) -> None:
        self.endpoint = endpoint.strip()
        self.body_template = body_template
        self.api_key = api_key
        self.default_voice = default_voice
        self.default_ext = default_ext or "wav"
        self.timeout = max(5.0, timeout)

    def _build_body(self, text: str, voice: str) -> dict[str, Any]:
        # 先解析 JSON 模板再递归替换，避免文本中包含引号/换行导致 JSON 语法破坏
        raw = json.loads(self.body_template)

        def _walk(node: Any) -> Any:
            if isinstance(node, dict):
                return {k: _walk(v) for k, v in node.items()}
            if isinstance(node, list):
                return [_walk(v) for v in node]
            if isinstance(node, str):
                return node.replace("{{text}}", text).replace("{{voice}}", voice)
            return node

        return _walk(raw)

    async def synthesize(self, text: str, voice: str | None = None) -> TTSResult:
        if not self.endpoint:
            raise RuntimeError("未配置 generic_http 模式的 TTS 请求地址 (generic_endpoint)")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        import aiohttp

        payload = self._build_body(text, voice or self.default_voice)
        client_timeout = aiohttp.ClientTimeout(connect=4.0, total=self.timeout)
        try:
            async with aiohttp.ClientSession(timeout=client_timeout) as session:
                async with session.post(self.endpoint, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        err = await resp.text()
                        raise RuntimeError(f"Generic TTS 失败 HTTP {resp.status}: {err[:200]}")

                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if "application/json" in ctype:
                        data = await resp.json()
                        if data.get("audio_base64"):
                            return TTSResult(
                                audio_bytes=base64.b64decode(data["audio_base64"]),
                                ext=str(data.get("format") or self.default_ext),
                            )
                        audio_url = data.get("audio_url") or data.get("url")
                        if audio_url:
                            async with session.get(audio_url) as a_resp:
                                return TTSResult(
                                    audio_bytes=await a_resp.read(),
                                    ext=str(data.get("format") or self.default_ext),
                                )
                        raise RuntimeError("Generic TTS JSON 响应未包含 audio_base64 或 url 字段")

                    audio = await resp.read()
                    if not audio:
                        raise RuntimeError("Generic TTS 返回空音频")
                    ext = self.default_ext
                    if "mpeg" in ctype or "mp3" in ctype:
                        ext = "mp3"
                    elif "wav" in ctype:
                        ext = "wav"
                    elif "ogg" in ctype or "opus" in ctype:
                        ext = "ogg"
                    return TTSResult(audio_bytes=audio, ext=ext)
        except (aiohttp.ClientConnectorError, aiohttp.ServerTimeoutError) as exc:
            raise ServiceOfflineError(f"无法连接到本地 TTS 服务 ({self.endpoint}): {exc}") from exc
