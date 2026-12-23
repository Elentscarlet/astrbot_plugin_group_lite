from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class BufferedMessage:
    """群聊内存旁听消息条目。"""

    user_id: str
    nickname: str
    content: str
    timestamp: float = field(default_factory=time.time)
    image_notes: list[str] = field(default_factory=list)
    summarized: bool = False
    seq: int = 0

    def format_line(self) -> str:
        t_str = time.strftime("%H:%M", time.localtime(self.timestamp))
        parts: list[str] = []
        if self.content.strip():
            parts.append(self.content.strip())
        for note in self.image_notes:
            if note.strip():
                parts.append(f"[图:{note.strip()}]")
        body = " ".join(parts) if parts else "[空消息]"
        return f"[{t_str}] {self.nickname}({self.user_id}): {body}"


class GroupMessageBuffer:
    """按群隔离的内存环形旁听队列，不落盘以保证极速和轻量。"""

    def __init__(self, max_size: int = 20) -> None:
        self._max_size = max(4, max_size)
        self._buffers: dict[str, deque[BufferedMessage]] = {}
        self._unsummarized_counts: dict[str, int] = {}
        self._seq_counters: dict[str, int] = {}
        self._last_injected_seq: dict[str, int] = {}

    def resize(self, max_size: int) -> None:
        self._max_size = max(4, max_size)
        for gid, dq in list(self._buffers.items()):
            self._buffers[gid] = deque(dq, maxlen=self._max_size)

    def push(
        self,
        group_id: str,
        user_id: str,
        nickname: str,
        content: str,
        image_notes: list[str] | None = None,
    ) -> BufferedMessage:
        dq = self._buffers.get(group_id)
        if dq is None:
            dq = deque(maxlen=self._max_size)
            self._buffers[group_id] = dq
        next_seq = self._seq_counters.get(group_id, 0) + 1
        self._seq_counters[group_id] = next_seq
        msg = BufferedMessage(
            user_id=user_id,
            nickname=nickname or user_id,
            content=content,
            image_notes=list(image_notes or []),
            seq=next_seq,
        )
        dq.append(msg)
        self._unsummarized_counts[group_id] = self._unsummarized_counts.get(group_id, 0) + 1
        return msg

    def get_recent(self, group_id: str, limit: int = 8) -> list[BufferedMessage]:
        dq = self._buffers.get(group_id)
        if not dq or limit <= 0:
            return []
        return list(dq)[-limit:]

    def pop_new_for_injection(
        self,
        group_id: str,
        limit: int = 8,
        *,
        exclude_user_id: str = "",
        exclude_content: str = "",
    ) -> list[BufferedMessage]:
        """增量获取自上次注入以来的新旁听消息，并排除当前触发本轮对话的同一条消息。"""
        dq = self._buffers.get(group_id)
        if not dq or limit <= 0:
            return []

        last_seq = self._last_injected_seq.get(group_id, 0)
        new_msgs = [m for m in dq if m.seq > last_seq]
        # 无论是否排除了当前触发消息，都将游标推进到当前队列最新序号，避免下轮重复注入
        self._last_injected_seq[group_id] = dq[-1].seq

        if not new_msgs:
            return []

        # 排除刚刚触发本轮 LLM 请求的同一条消息（避免与 req.prompt 重复）
        if exclude_user_id or exclude_content:
            norm_excl = exclude_content.strip()
            last_msg = new_msgs[-1]
            same_user = (not exclude_user_id) or (last_msg.user_id == exclude_user_id)
            msg_text = last_msg.content.strip()
            same_text = bool(norm_excl) and (
                msg_text == norm_excl or norm_excl.endswith(msg_text) or msg_text.endswith(norm_excl)
            )
            if same_user and same_text and (time.time() - last_msg.timestamp) <= 15.0:
                new_msgs = new_msgs[:-1]

        return new_msgs[-limit:]

    def get_unsummarized_count(self, group_id: str) -> int:
        return self._unsummarized_counts.get(group_id, 0)

    def pop_unsummarized_batch(self, group_id: str) -> list[BufferedMessage]:
        dq = self._buffers.get(group_id)
        if not dq:
            return []
        batch = [m for m in dq if not m.summarized]
        for m in batch:
            m.summarized = True
        self._unsummarized_counts[group_id] = 0
        return batch

    def clear_group(self, group_id: str) -> None:
        self._buffers.pop(group_id, None)
        self._unsummarized_counts.pop(group_id, None)
        self._seq_counters.pop(group_id, None)
        self._last_injected_seq.pop(group_id, None)
