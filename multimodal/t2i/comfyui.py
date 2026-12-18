from __future__ import annotations

import asyncio
import json
import random
import uuid
from pathlib import Path
from typing import Any

from .base import BaseT2IAdapter, ServiceOfflineError, T2IResult


class ComfyUIAdapter(BaseT2IAdapter):
    """通过 Tailscale 连接本地 ComfyUI 的轻量适配器（支持自定义 API Workflow JSON 模板）。"""

    def __init__(
        self,
        base_url: str,
        workflow_path: Path | str,
        default_negative: str = "",
        connect_timeout: float = 4.0,
        poll_timeout: float = 120.0,
        poll_interval: float = 1.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.workflow_path = Path(workflow_path)
        self.default_negative = default_negative
        self.connect_timeout = max(1.0, connect_timeout)
        self.poll_timeout = max(10.0, poll_timeout)
        self.poll_interval = max(0.3, poll_interval)

    def _load_workflow(
        self,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        seed: int,
    ) -> dict[str, Any]:
        raw = self.workflow_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        replacements: dict[str, Any] = {
            "{{prompt}}": prompt,
            "{{negative_prompt}}": negative_prompt or self.default_negative,
            "{{width}}": int(width),
            "{{height}}": int(height),
            "{{seed}}": int(seed),
        }

        def _walk(node: Any) -> Any:
            if isinstance(node, dict):
                return {k: _walk(v) for k, v in node.items()}
            if isinstance(node, list):
                return [_walk(v) for v in node]
            if isinstance(node, str):
                if node in replacements:
                    return replacements[node]
                out = node
                for placeholder, val in replacements.items():
                    if placeholder in out:
                        out = out.replace(placeholder, str(val))
                return out
            return node

        return _walk(data)

    async def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
    ) -> T2IResult:
        if not self.workflow_path.exists():
            raise FileNotFoundError(f"ComfyUI workflow 模板不存在: {self.workflow_path}")

        actual_seed = seed if seed is not None else random.randint(1, 2**31 - 1)
        workflow = self._load_workflow(prompt, negative_prompt, width, height, actual_seed)
        client_id = uuid.uuid4().hex

        import aiohttp

        conn_timeout = aiohttp.ClientTimeout(connect=self.connect_timeout, total=self.connect_timeout + 10.0)
        try:
            async with aiohttp.ClientSession(timeout=conn_timeout) as session:
                # 1. 提交任务
                async with session.post(
                    f"{self.base_url}/prompt",
                    json={"prompt": workflow, "client_id": client_id},
                ) as resp:
                    if resp.status != 200:
                        text = await resp.text()
                        raise RuntimeError(f"ComfyUI 提交失败 HTTP {resp.status}: {text[:200]}")
                    submit_data = await resp.json()
                    prompt_id = submit_data.get("prompt_id")
                    if not prompt_id:
                        raise RuntimeError("ComfyUI 未返回 prompt_id")

                # 2. 异步轮询生成结果
                loop = asyncio.get_running_loop()
                deadline = loop.time() + self.poll_timeout
                image_info: dict[str, Any] | None = None

                while loop.time() < deadline:
                    await asyncio.sleep(self.poll_interval)
                    async with session.get(f"{self.base_url}/history/{prompt_id}") as h_resp:
                        if h_resp.status != 200:
                            continue
                        history = await h_resp.json()
                        record = history.get(prompt_id)
                        if not record:
                            continue
                        outputs = record.get("outputs") or {}
                        for _node_id, node_out in outputs.items():
                            images = node_out.get("images") or []
                            if images:
                                image_info = images[0]
                                break
                        if image_info:
                            break

                if not image_info:
                    raise asyncio.TimeoutError(f"ComfyUI 生成超时（>{self.poll_timeout:.0f}s）")

                # 3. 拉取生成图片二进制
                params = {
                    "filename": image_info["filename"],
                    "subfolder": image_info.get("subfolder", ""),
                    "type": image_info.get("type", "output"),
                }
                async with session.get(f"{self.base_url}/view", params=params) as v_resp:
                    if v_resp.status != 200:
                        raise RuntimeError(f"ComfyUI 下载图片失败 HTTP {v_resp.status}")
                    img_bytes = await v_resp.read()
                    ext = Path(image_info["filename"]).suffix.lstrip(".") or "png"
                    return T2IResult(image_bytes=img_bytes, ext=ext)

        except (aiohttp.ClientConnectorError, aiohttp.ServerTimeoutError) as exc:
            raise ServiceOfflineError(f"无法连接到本地 ComfyUI ({self.base_url}): {exc}") from exc
