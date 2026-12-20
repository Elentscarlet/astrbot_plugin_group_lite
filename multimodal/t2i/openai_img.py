from __future__ import annotations

import base64

from .base import BaseT2IAdapter, ServiceOfflineError, T2IResult


class OpenAIImageAdapter(BaseT2IAdapter):
    """OpenAI 兼容生图适配器（支持 GPT Image / DALL-E / 本地代理）。"""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "gpt-image-1",
        default_size: str = "1024x1024",
        connect_timeout: float = 4.0,
        total_timeout: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.default_size = default_size
        self.connect_timeout = max(1.0, connect_timeout)
        self.total_timeout = max(10.0, total_timeout)

    async def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        loras: str = "",
    ) -> T2IResult:
        url = f"{self.base_url}/images/generations"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        full_prompt = prompt if not negative_prompt else f"{prompt}\nAvoid: {negative_prompt}"
        size = f"{width}x{height}" if (width and height) else self.default_size
        payload = {
            "model": self.model,
            "prompt": full_prompt,
            "n": 1,
            "size": size,
        }

        import aiohttp

        timeout = aiohttp.ClientTimeout(connect=self.connect_timeout, total=self.total_timeout)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        text = await resp.text()
                        raise RuntimeError(f"OpenAI 生图失败 HTTP {resp.status}: {text[:240]}")
                    data = await resp.json()
                    items = data.get("data") or []
                    if not items:
                        raise RuntimeError("OpenAI 生图未返回图片数据")
                    first = items[0]
                    revised = str(first.get("revised_prompt", "") or "")
                    if first.get("b64_json"):
                        return T2IResult(
                            image_bytes=base64.b64decode(first["b64_json"]),
                            ext="png",
                            revised_prompt=revised,
                        )
                    if first.get("url"):
                        async with session.get(first["url"]) as img_resp:
                            if img_resp.status != 200:
                                raise RuntimeError(f"下载生图结果失败 HTTP {img_resp.status}")
                            return T2IResult(
                                image_bytes=await img_resp.read(),
                                ext="png",
                                revised_prompt=revised,
                            )
                    raise RuntimeError("生图响应既无 b64_json 也无 url")
        except (aiohttp.ClientConnectorError, aiohttp.ServerTimeoutError) as exc:
            raise ServiceOfflineError(f"无法连接到生图服务 ({self.base_url}): {exc}") from exc
