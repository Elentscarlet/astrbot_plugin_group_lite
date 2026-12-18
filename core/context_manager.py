from __future__ import annotations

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

    def process_contexts(self, contexts: list[Any]) -> EvictionResult:
        """原地检查并按需执行块状截断。

        保证：
        1. 保留开头的 system 消息（如果有）。
        2. 绝不在 tool_calls / tool 响应中间腰斩，始终在合法的 user 边界切割。
        """
        self.total_requests += 1
        if not contexts:
            self.stable_prefix_requests += 1
            return EvictionResult(evicted=False, kept_count=0)

        boundaries = self._find_turn_boundaries(contexts)
        turn_count = len(boundaries)

        if turn_count < self.max_turns:
            self.stable_prefix_requests += 1
            return EvictionResult(evicted=False, kept_count=len(contexts))

        # 计算要保留的新起点索引：一次性淘汰最旧 evict_chunk 轮
        target_drop_turns = min(self.evict_chunk, max(1, turn_count - 2))
        cut_index = boundaries[target_drop_turns]

        # 保留任何位于首条 user 之前的 system 消息
        first_user_idx = boundaries[0]
        leading_system = [
            m for m in contexts[:first_user_idx] if self._get_role(m) == "system"
        ]

        raw_evicted = contexts[first_user_idx:cut_index]
        kept_tail = contexts[cut_index:]

        # 原地更新 contexts，确保 AstrBot 后续序列化直接生效
        contexts[:] = leading_system + kept_tail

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
