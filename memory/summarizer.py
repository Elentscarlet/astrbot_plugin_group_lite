from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Callable

from .db import MemoryDB
from .retriever import EmbeddingClient

logger = logging.getLogger("astrbot_plugin_group_lite.summarizer")

_SUMMARY_SYSTEM_PROMPT = (
    "你是一个群聊记忆提炼助手。请从群聊记录中提炼值得长期记住的信息，严格只输出合法 JSON，不要输出 markdown 代码块或额外解释。\n"
    "JSON 格式如下：\n"
    "{\n"
    '  "memories": [{"content": "简短客观的群事件/约定/群梗(<=60字)", "tags": "关键词1 关键词2", "importance": 3}],\n'
    '  "profiles": [{"user_id": "用户ID", "nickname": "昵称", "profile": "该群友的稳定偏好或特征(<=80字)"}]\n'
    "}\n"
    "规则：\n"
    "1. 无意义的寒暄、刷屏、表情包水聊不要入库，若无有价值信息返回空数组。\n"
    "2. memories 最多输出 3 条，importance 取值 1~5。\n"
    "3. profiles 仅在明确出现新的长期特征/偏好时输出。"
)


class MemorySummarizer:
    """后台异步记忆提炼器：把被块状淘汰的对话或旁听批次提炼进 SQLite。"""

    def __init__(
        self,
        db: MemoryDB,
        embedding_client: EmbeddingClient | None = None,
    ) -> None:
        self.db = db
        self.embedding_client = embedding_client
        self._group_locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, group_id: str) -> asyncio.Lock:
        lock = self._group_locks.get(group_id)
        if lock is None:
            lock = asyncio.Lock()
            self._group_locks[group_id] = lock
        return lock

    @staticmethod
    def _parse_json_payload(raw_text: str) -> dict[str, Any]:
        text = (raw_text or "").strip()
        # 兼容模型偶尔包裹 ```json ... ```
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
        if fence:
            text = fence.group(1)
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                text = text[start : end + 1]
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}

    async def summarize_lines(
        self,
        group_id: str,
        lines: list[str],
        provider: Any,
    ) -> tuple[int, int]:
        """异步提炼并入库，返回 (新增群记忆条数, 更新画像人数)。"""
        if not lines or provider is None:
            return (0, 0)

        lock = self._get_lock(group_id)
        if lock.locked():
            return (0, 0)

        async with lock:
            transcript = "\n".join(lines)[-4000:]
            prompt = f"以下是群聊记录，请按要求提炼 JSON：\n\n{transcript}"
            try:
                resp = await provider.text_chat(
                    prompt=prompt,
                    system_prompt=_SUMMARY_SYSTEM_PROMPT,
                )
                raw_text = getattr(resp, "completion_text", "") or ""
            except Exception as exc:
                logger.warning("Group %s memory summarize failed: %s", group_id, exc)
                return (0, 0)

            data = self._parse_json_payload(raw_text)
            added_mems = 0
            updated_profiles = 0

            for item in data.get("memories") or []:
                if not isinstance(item, dict):
                    continue
                content = str(item.get("content", "")).strip()
                if not content:
                    continue
                tags = str(item.get("tags", "")).strip()
                try:
                    importance = int(item.get("importance", 3))
                except (TypeError, ValueError):
                    importance = 3
                emb = None
                if self.embedding_client and self.embedding_client.enabled:
                    emb = await self.embedding_client.embed(content)
                mem_id = self.db.add_memory(
                    group_id=group_id,
                    content=content,
                    tags=tags,
                    importance=importance,
                    embedding=emb,
                )
                if mem_id > 0:
                    added_mems += 1

            for prof in data.get("profiles") or []:
                if not isinstance(prof, dict):
                    continue
                uid = str(prof.get("user_id", "")).strip()
                ptext = str(prof.get("profile", "")).strip()
                nick = str(prof.get("nickname", "")).strip()
                if not uid or not ptext:
                    continue
                existing = self.db.get_member_profile(group_id, uid)
                if existing and existing.profile_text:
                    # 轻量合并旧画像，避免信息丢失并控长
                    if ptext not in existing.profile_text:
                        merged = f"{existing.profile_text}；{ptext}"
                        if len(merged) > 160:
                            merged = merged[-160:]
                    else:
                        merged = existing.profile_text
                else:
                    merged = ptext
                self.db.upsert_member_profile(group_id, uid, nick, merged)
                updated_profiles += 1

            return (added_mems, updated_profiles)
