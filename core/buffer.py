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
        msg = BufferedMessage(
            user_id=user_id,
            nickname=nickname or user_id,
            content=content,
            image_notes=list(image_notes or []),
        )
        dq.append(msg)
        self._unsummarized_counts[group_id] = self._unsummarized_counts.get(group_id, 0) + 1
        return msg

    def get_recent(self, group_id: str, limit: int = 8) -> list[BufferedMessage]:
        dq = self._buffers.get(group_id)
        if not dq or limit <= 0:
            return []
        return list(dq)[-limit:]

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
