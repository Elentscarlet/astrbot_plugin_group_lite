from __future__ import annotations

import asyncio
import json
import random
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .base import BaseT2IAdapter, ServiceOfflineError, T2IResult

_LORA_TAG_RE = re.compile(r"<lora:([^:>]+)(?::([^>]*))?>", re.IGNORECASE)
_WEIGHT_NUM_RE = re.compile(r"^\d+(?:\.\d+)?(?::\d+(?:\.\d+)?)?$")


@dataclass(frozen=True)
class DynamicLoRAEntry:
    name: str
    weight: str = "1.0"
    description: str = ""

    def to_tag(self, weight_override: str | None = None) -> str:
        w = (weight_override or self.weight or "1.0").strip()
        return f"<lora:{self.name}:{w}>"


def parse_dynamic_lora_catalog(entries: Sequence[str] | None) -> list[DynamicLoRAEntry]:
    """解析配置中的动态 LoRA 列表，支持以下写法：
    - `LoRA名 | 权重 | 说明`
    - `LoRA名 | 说明`
    - `<lora:LoRA名:权重> | 说明`
    - `LoRA名:权重 | 说明`
    - `LoRA名`
    """
    catalog: list[DynamicLoRAEntry] = []
    if not entries:
        return catalog
    for raw_item in entries:
        line = str(raw_item or "").strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("|")]
        head = parts[0]
        weight = "1.0"
        desc = ""

        tag_match = _LORA_TAG_RE.fullmatch(head)
        if tag_match:
            name = tag_match.group(1).strip()
            if tag_match.group(2) and tag_match.group(2).strip():
                weight = tag_match.group(2).strip()
        elif ":" in head:
            maybe_name, maybe_weight = head.rsplit(":", 1)
            if _WEIGHT_NUM_RE.match(maybe_weight.strip()):
                name = maybe_name.strip()
                weight = maybe_weight.strip()
            else:
                name = head
        else:
            name = head

        if not name:
            continue

        if len(parts) >= 3:
            if _WEIGHT_NUM_RE.match(parts[1]):
                weight = parts[1]
                desc = " | ".join(p for p in parts[2:] if p)
            else:
                desc = " | ".join(p for p in parts[1:] if p)
        elif len(parts) == 2:
            if _WEIGHT_NUM_RE.match(parts[1]):
                weight = parts[1]
            else:
                desc = parts[1]

        catalog.append(DynamicLoRAEntry(name=name, weight=weight, description=desc))
    return catalog


def build_dynamic_lora_prompt(
    catalog: Sequence[DynamicLoRAEntry],
    default_loras: str = "",
) -> str:
    """构建静态可缓存的 LoRA 使用说明提示词，供 LLM 在调用生图工具时按需选用。"""
    if not catalog:
        return ""
    lines = [
        "[可用动态 LoRA 列表]",
        "调用 generate_group_image 生图时，可根据画面需求在 loras 参数中按需选用以下 LoRA（可多选，逗号分隔，直接写名称或 `<lora:名称:权重>`；不需要额外风格时留空即可）：",
    ]
    if default_loras.strip():
        lines.append(f"默认已自动启用：{default_loras.strip()}")
    for item in catalog:
        if item.description:
            lines.append(f"- `{item.name}`（默认权重 {item.weight}）：{item.description}")
        else:
            lines.append(f"- `{item.name}`（默认权重 {item.weight}）")
    return "\n".join(lines)


def resolve_lora_input(
    raw_loras: str,
    catalog: Sequence[DynamicLoRAEntry] | None = None,
) -> str:
    """将 LLM 或用户传入的 LoRA 名称/语法统一规范为 `<lora:name:weight>` 列表。"""
    text = (raw_loras or "").strip()
    if not text:
        return ""
    lookup = {item.name.lower(): item for item in (catalog or [])}
    tokens = [t.strip() for t in re.split(r"[,;\n]+", text) if t.strip()]
    resolved: list[str] = []
    for tok in tokens:
        m = _LORA_TAG_RE.fullmatch(tok)
        if m:
            name = m.group(1).strip()
            entry = lookup.get(name.lower())
            canonical_name = entry.name if entry else name
            w = (m.group(2) or "").strip() or (entry.weight if entry else "1.0")
            resolved.append(f"<lora:{canonical_name}:{w}>")
            continue

        weight_override: str | None = None
        name_part = tok
        if ":" in tok:
            maybe_name, maybe_weight = tok.rsplit(":", 1)
            if _WEIGHT_NUM_RE.match(maybe_weight.strip()):
                name_part = maybe_name.strip()
                weight_override = maybe_weight.strip()

        entry = lookup.get(name_part.lower())
        if entry:
            resolved.append(entry.to_tag(weight_override))
        elif name_part:
            resolved.append(f"<lora:{name_part}:{weight_override or '1.0'}>")
    return ",\n".join(resolved)


def extract_lora_tags(text: str) -> tuple[str, str]:
    """从提示词中剥离 `<lora:...>` 标签，返回 (净化后的提示词, 逗号换行分隔的 LoRA 字符串)。"""
    raw = text or ""
    matches = [m.group(0).strip() for m in _LORA_TAG_RE.finditer(raw)]
    if not matches:
        return raw.strip(), ""
    cleaned = _LORA_TAG_RE.sub("", raw)
    cleaned = re.sub(r"\s*,\s*(?:,\s*)+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,\n\r\t")
    return cleaned, ",\n".join(matches)


def merge_lora_syntax(default_loras: str, extra_loras: str = "", mode: str = "append") -> str:
    """合并默认 LoRA 与本次请求的额外 LoRA（支持 append 同名覆盖 与 override 替换）。"""
    extra_raw = (extra_loras or "").strip()
    default_raw = (default_loras or "").strip()

    extra_matches = list(_LORA_TAG_RE.finditer(extra_raw))
    default_matches = list(_LORA_TAG_RE.finditer(default_raw))

    if not extra_raw:
        if default_matches:
            return ",\n".join(m.group(0).strip() for m in default_matches)
        return default_raw

    if str(mode).lower() == "override":
        if extra_matches:
            return ",\n".join(m.group(0).strip() for m in extra_matches)
        return extra_raw

    # append 模式：保留顺序，同名 LoRA 以新权重覆盖
    merged: dict[str, str] = {}
    for m in default_matches:
        key = m.group(1).strip().lower()
        merged[key] = m.group(0).strip()
    for m in extra_matches:
        key = m.group(1).strip().lower()
        merged[key] = m.group(0).strip()

    if merged:
        return ",\n".join(merged.values())
    return ",\n".join(part for part in (default_raw, extra_raw) if part)


class ComfyUIAdapter(BaseT2IAdapter):
    """通过 Tailscale 连接本地 ComfyUI 的轻量适配器（支持自定义 API Workflow JSON 模板）。"""

    def __init__(
        self,
        base_url: str,
        workflow_path: Path | str,
        default_negative: str = "",
        default_loras: str = "",
        lora_merge_mode: str = "append",
        connect_timeout: float = 4.0,
        poll_timeout: float = 120.0,
        poll_interval: float = 1.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.workflow_path = Path(workflow_path)
        self.default_negative = default_negative
        self.default_loras = default_loras
        self.lora_merge_mode = lora_merge_mode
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
        loras: str = "",
    ) -> dict[str, Any]:
        raw = self.workflow_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        effective_loras = merge_lora_syntax(
            self.default_loras,
            loras,
            mode=self.lora_merge_mode,
        )
        replacements: dict[str, Any] = {
            "{{prompt}}": prompt,
            "{{negative_prompt}}": negative_prompt or self.default_negative,
            "{{width}}": int(width),
            "{{height}}": int(height),
            "{{seed}}": int(seed),
            "{{loras}}": effective_loras,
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
        loras: str = "",
    ) -> T2IResult:
        if not self.workflow_path.exists():
            raise FileNotFoundError(f"ComfyUI workflow 模板不存在: {self.workflow_path}")

        actual_seed = seed if seed is not None else random.randint(1, 2**31 - 1)
        workflow = self._load_workflow(
            prompt,
            negative_prompt,
            width,
            height,
            actual_seed,
            loras=loras,
        )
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
