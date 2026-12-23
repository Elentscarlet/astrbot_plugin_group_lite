from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvictionResult:
    """一次上下文块状截断的结果。"""

    evicted: bool = False
    evicted_messages: list[dict[str, str]] = field(default_factory=list)
    kept_count: int = 0
    evicted_turns: int = 0


class ChunkContextManager:
    """块状上下文淘汰管理器（Chunk Eviction）。

    核心目标：提升 LLM Prefix Caching 命中率。
    - 传统滑动窗口每次超限时丢弃最旧 1 条，导致每轮请求前缀全部变化、KV Cache 命中率归零。
    - 块状淘汰在对话轮数 < max_turns 时完全不改写 contexts（前缀字节级稳定）；
      达到 max_turns 时一次性将最旧的 evict_chunk 轮整体移出并交由后台归档为持久化记忆，
      让剩余前缀在接下来的 evict_chunk 轮内重新保持完全稳定。
    """

    def __init__(self, max_turns: int = 30, evict_chunk: int = 10) -> None:
        self.max_turns = max(4, max_turns)
        self.evict_chunk = max(1, min(evict_chunk, self.max_turns - 2))
        self.total_requests: int = 0
        self.stable_prefix_requests: int = 0
        self.total_evictions: int = 0
        self._windows: dict[str, tuple[int, bytes]] = {}

    @staticmethod
    def _get_role(msg: Any) -> str:
        if isinstance(msg, dict):
            return str(msg.get("role", "")).lower()
        return str(getattr(msg, "role", "")).lower()

    @staticmethod
    def _extract_text(msg: Any) -> str:
        content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text" and item.get("text"):
                        texts.append(str(item["text"]))
                    elif item.get("type") in ("image", "image_url"):
                        texts.append("[图片]")
                else:
                    text = getattr(item, "text", None)
                    if text:
                        texts.append(str(text))
            return " ".join(texts)
        return str(content or "")

    def _find_turn_boundaries(self, contexts: list[Any]) -> list[int]:
        """找到每轮对话的起始索引（以非 system 的 user 消息作为一轮的起点）。"""
        boundaries: list[int] = []
        for idx, msg in enumerate(contexts):
            if self._get_role(msg) == "user":
                boundaries.append(idx)
        return boundaries

    def process_contexts(self, contexts: list[Any], scope: str | None = None) -> EvictionResult:
        """原地检查并按需执行块状截断。

        保证：
        1. 保留开头的 system 消息（如果有）。
        2. 绝不在 tool_calls / tool 响应中间腰斩，始终在合法的 user 边界切割。
        """
        self.total_requests += 1
        if not contexts:
            if scope is not None:
                self._windows.pop(scope, None)
            self.stable_prefix_requests += 1
            return EvictionResult(evicted=False, kept_count=0)

        boundaries = self._find_turn_boundaries(contexts)
        turn_count = len(boundaries)

        # 核心可能保留完整历史，也可能滑动窗口。用保留区前两轮定位上次边界。
        def anchor(start: int) -> bytes:
            end = boundaries[start + 2] if start + 2 < turn_count else len(contexts)
            messages = contexts[boundaries[start]:end]
            data = [(self._get_role(m), self._extract_text(m)) for m in messages]
            return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).digest()

        previous = 0
        if scope is not None and scope in self._windows:
            offset, fingerprint = self._windows.pop(scope)
            for idx in range(min(offset, turn_count - 2), -1, -1):
                if anchor(idx) == fingerprint:
                    previous = idx
                    self._windows[scope] = (idx, fingerprint)
                    break

        remaining = turn_count - previous
        if remaining < self.max_turns and not previous:
            self.stable_prefix_requests += 1
            return EvictionResult(evicted=False, kept_count=len(contexts))

        chunks = max(0, (remaining - self.max_turns) // self.evict_chunk + 1)
        target_drop_turns = chunks * self.evict_chunk
        start = previous + target_drop_turns
        cut_index = boundaries[start]
        if scope is not None and target_drop_turns:
            self._windows[scope] = (start, anchor(start))

        # 保留任何位于首条 user 之前的 system 消息
        first_user_idx = boundaries[0]
        leading_system = [
            m for m in contexts[:first_user_idx] if self._get_role(m) == "system"
        ]

        raw_evicted = contexts[boundaries[previous]:cut_index]
        kept_tail = contexts[cut_index:]

        # 原地更新 contexts，确保 AstrBot 后续序列化直接生效
        contexts[:] = leading_system + kept_tail
        if not target_drop_turns:
            self.stable_prefix_requests += 1
            return EvictionResult(kept_count=len(contexts))

        evicted_dicts: list[dict[str, str]] = []
        for m in raw_evicted:
            role = self._get_role(m)
            if role in ("user", "assistant"):
                text = self._extract_text(m).strip()
                if text:
                    evicted_dicts.append({"role": role, "content": text})

        self.total_evictions += 1
        return EvictionResult(
            evicted=True,
            evicted_messages=evicted_dicts,
            kept_count=len(contexts),
            evicted_turns=target_drop_turns,
        )

    def get_stats(self) -> dict[str, Any]:
        ratio = (
            round(self.stable_prefix_requests / self.total_requests * 100, 1)
            if self.total_requests > 0
            else 100.0
        )
        return {
            "total_requests": self.total_requests,
            "stable_prefix_requests": self.stable_prefix_requests,
            "stable_prefix_ratio_pct": ratio,
            "total_evictions": self.total_evictions,
            "max_turns": self.max_turns,
            "evict_chunk": self.evict_chunk,
        }


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _to_int(val: Any) -> int:
    try:
        return max(0, int(val)) if val is not None else 0
    except (TypeError, ValueError):
        return 0


def extract_llm_usage(resp: Any) -> tuple[int, int, int] | None:
    """从 AstrBot LLMResponse 及其 raw_completion 提取 (input_tokens, cached_tokens, output_tokens)。

    兼容：
    - AstrBot 标准化 resp.usage (input_cached / input_other / output)
    - OpenAI / DeepSeek / 火山等兼容接口 (prompt_tokens, prompt_tokens_details.cached_tokens, prompt_cache_hit_tokens)
    - Anthropic (input_tokens, cache_read_input_tokens, cache_creation_input_tokens, output_tokens)
    - Gemini (usage_metadata.prompt_token_count, cached_content_token_count, candidates_token_count)
    """
    std_input = 0
    std_cached = 0
    std_output = 0

    usage = _get_field(resp, "usage")
    if usage is not None:
        u_cached = _to_int(_get_field(usage, "input_cached"))
        u_other = _to_int(_get_field(usage, "input_other"))
        u_out = _to_int(_get_field(usage, "output"))
        if (u_cached + u_other) > 0 or u_out > 0:
            std_cached = u_cached
            std_input = u_cached + u_other
            std_output = u_out

    raw_input = 0
    raw_cached = 0
    raw_output = 0

    raw = _get_field(resp, "raw_completion")
    if raw is not None:
        r_usage = _get_field(raw, "usage")
        if r_usage is not None:
            # 1) OpenAI Chat Completions / Responses API / DeepSeek 风格
            prompt_tokens = _to_int(_get_field(r_usage, "prompt_tokens"))
            completion_tokens = _to_int(_get_field(r_usage, "completion_tokens"))
            details = _get_field(r_usage, "prompt_tokens_details")
            cached_from_details = _to_int(_get_field(details, "cached_tokens"))
            ds_hit = _to_int(_get_field(r_usage, "prompt_cache_hit_tokens"))
            ds_miss = _to_int(_get_field(r_usage, "prompt_cache_miss_tokens"))

            # Responses API: input_tokens + input_tokens_details.cached_tokens + output_tokens
            input_details = _get_field(r_usage, "input_tokens_details")
            cached_from_input_details = _to_int(_get_field(input_details, "cached_tokens"))

            # 2) Anthropic 风格
            anth_input = _to_int(_get_field(r_usage, "input_tokens"))
            anth_cache_read = _to_int(_get_field(r_usage, "cache_read_input_tokens"))
            anth_cache_create = _to_int(_get_field(r_usage, "cache_creation_input_tokens"))
            anth_out = _to_int(_get_field(r_usage, "output_tokens"))

            if prompt_tokens > 0 or ds_hit > 0 or ds_miss > 0:
                raw_cached = max(cached_from_details, ds_hit)
                raw_input = prompt_tokens if prompt_tokens > 0 else (ds_hit + ds_miss)
                raw_output = completion_tokens
            elif input_details is not None and (anth_input > 0 or cached_from_input_details > 0):
                raw_cached = cached_from_input_details
                raw_input = anth_input
                raw_output = anth_out
            elif anth_input > 0 or anth_cache_read > 0 or anth_cache_create > 0:
                raw_cached = anth_cache_read
                raw_input = anth_input + anth_cache_read + anth_cache_create
                raw_output = anth_out

        # 3) Gemini 风格
        if raw_input == 0:
            g_meta = _get_field(raw, "usage_metadata") or _get_field(raw, "usageMetadata")
            if g_meta is not None:
                raw_input = _to_int(
                    _get_field(g_meta, "prompt_token_count")
                    or _get_field(g_meta, "promptTokenCount")
                )
                raw_cached = _to_int(
                    _get_field(g_meta, "cached_content_token_count")
                    or _get_field(g_meta, "cachedContentTokenCount")
                )
                raw_output = _to_int(
                    _get_field(g_meta, "candidates_token_count")
                    or _get_field(g_meta, "candidatesTokenCount")
                )

    # 优先使用有缓存明细的结果；两者均有数据时以较完整的为准
    if std_input > 0:
        final_input = std_input
        final_cached = std_cached
        final_output = std_output
        if final_cached == 0 and raw_cached > 0:
            final_cached = raw_cached
            if raw_input >= raw_cached:
                final_input = raw_input
        return (final_input, min(final_cached, final_input), final_output)

    if raw_input > 0 or raw_output > 0:
        return (raw_input, min(raw_cached, raw_input), raw_output)

    return None


class _CacheCounter:
    """单个维度（全局或单个会话）的 Prompt Cache 统计计数器。"""

    __slots__ = (
        "responses_with_usage",
        "responses_without_usage",
        "total_input_tokens",
        "total_cached_tokens",
        "total_output_tokens",
        "last_input_tokens",
        "last_cached_tokens",
        "last_output_tokens",
    )

    def __init__(self) -> None:
        self.responses_with_usage: int = 0
        self.responses_without_usage: int = 0
        self.total_input_tokens: int = 0
        self.total_cached_tokens: int = 0
        self.total_output_tokens: int = 0
        self.last_input_tokens: int = 0
        self.last_cached_tokens: int = 0
        self.last_output_tokens: int = 0

    def add_usage(self, inp: int, cached: int, out: int) -> None:
        self.responses_with_usage += 1
        self.total_input_tokens += inp
        self.total_cached_tokens += cached
        self.total_output_tokens += out
        self.last_input_tokens = inp
        self.last_cached_tokens = cached
        self.last_output_tokens = out

    def add_missing(self) -> None:
        self.responses_without_usage += 1

    def to_dict(self) -> dict[str, Any]:
        total_rate = (
            round(self.total_cached_tokens / self.total_input_tokens * 100, 1)
            if self.total_input_tokens > 0
            else 0.0
        )
        last_rate = (
            round(self.last_cached_tokens / self.last_input_tokens * 100, 1)
            if self.last_input_tokens > 0
            else 0.0
        )
        return {
            "responses_with_usage": self.responses_with_usage,
            "responses_without_usage": self.responses_without_usage,
            "total_input_tokens": self.total_input_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_hit_rate_pct": total_rate,
            "last_input_tokens": self.last_input_tokens,
            "last_cached_tokens": self.last_cached_tokens,
            "last_output_tokens": self.last_output_tokens,
            "last_hit_rate_pct": last_rate,
        }


class LLMCacheTracker:
    """累计统计大模型服务端真实返回的 Prompt Cache 命中 Token（支持全局与按会话拆分）。"""

    def __init__(self) -> None:
        self._global = _CacheCounter()
        self._scopes: dict[str, _CacheCounter] = {}

    @property
    def responses_with_usage(self) -> int:
        return self._global.responses_with_usage

    @property
    def responses_without_usage(self) -> int:
        return self._global.responses_without_usage

    @property
    def total_input_tokens(self) -> int:
        return self._global.total_input_tokens

    @property
    def total_cached_tokens(self) -> int:
        return self._global.total_cached_tokens

    @property
    def total_output_tokens(self) -> int:
        return self._global.total_output_tokens

    @property
    def last_input_tokens(self) -> int:
        return self._global.last_input_tokens

    @property
    def last_cached_tokens(self) -> int:
        return self._global.last_cached_tokens

    @property
    def last_output_tokens(self) -> int:
        return self._global.last_output_tokens

    def record(self, resp: Any, scope_key: str | None = None) -> tuple[int, int, int] | None:
        parsed = extract_llm_usage(resp)
        scope_counter: _CacheCounter | None = None
        if scope_key:
            scope_counter = self._scopes.get(scope_key)
            if scope_counter is None:
                scope_counter = _CacheCounter()
                self._scopes[scope_key] = scope_counter

        if parsed is None:
            self._global.add_missing()
            if scope_counter is not None:
                scope_counter.add_missing()
            return None

        inp, cached, out = parsed
        self._global.add_usage(inp, cached, out)
        if scope_counter is not None:
            scope_counter.add_usage(inp, cached, out)
        return parsed

    def get_stats(self, scope_key: str | None = None) -> dict[str, Any]:
        if scope_key:
            counter = self._scopes.get(scope_key)
            return counter.to_dict() if counter is not None else _CacheCounter().to_dict()
        return self._global.to_dict()
