from __future__ import annotations

import asyncio
import logging

from .db import MemoryDB, MemoryRecord

logger = logging.getLogger("astrbot_plugin_group_lite.retriever")


class EmbeddingClient:
    """轻量 OpenAI 兼容 Embedding 客户端（支持 Tailscale 本地或远程服务，严格超时）。"""

    def __init__(
        self,
        api_base: str,
        api_key: str = "",
        model: str = "bge-m3",
        timeout: float = 1.5,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = max(0.3, timeout)

    @property
    def enabled(self) -> bool:
        return bool(self.api_base and self.model)

    async def embed(self, text: str) -> list[float] | None:
        if not self.enabled or not text.strip():
            return None
        import aiohttp

        url = f"{self.api_base}/embeddings"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "input": text.strip()[:2000]}
        client_timeout = aiohttp.ClientTimeout(total=self.timeout)
        try:
            async with aiohttp.ClientSession(timeout=client_timeout) as session:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        return None
                    data = await resp.json()
                    items = data.get("data") or []
                    if items and isinstance(items[0].get("embedding"), list):
                        return [float(x) for x in items[0]["embedding"]]
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            logger.debug("Embedding request degraded to FTS5: %s", exc)
        return None


class MemoryRetriever:
    """缓存友好的群聊记忆召回器：默认纯 SQLite FTS5 + 画像 + 近期摘要，可选 RRF 混合向量检索。"""

    def __init__(
        self,
        db: MemoryDB,
        embedding_client: EmbeddingClient | None = None,
        top_k: int = 5,
        max_chars: int = 600,
    ) -> None:
        self.db = db
        self.embedding_client = embedding_client
        self.top_k = max(1, top_k)
        self.max_chars = max(120, max_chars)

    async def recall_records(self, group_id: str, query: str, limit: int | None = None) -> list[MemoryRecord]:
        k = limit or self.top_k
        fts_hits = self.db.search_fts(group_id, query, limit=k * 2)

        vec_hits: list[tuple[MemoryRecord, float]] = []
        if self.embedding_client and self.embedding_client.enabled and query.strip():
            q_vec = await self.embedding_client.embed(query)
            if q_vec:
                vec_hits = self.db.search_vector(group_id, q_vec, limit=k * 2)

        # 若未开启或向量超时降级，直接返回 FTS + 近期补充
        if not vec_hits:
            merged = self._merge_with_recent(group_id, fts_hits, k)
            self.db.increment_hit_counts([m.id for m in merged])
            return merged

        # Reciprocal Rank Fusion (RRF) 融合 FTS5 与向量检索
        rrf_scores: dict[int, float] = {}
        record_map: dict[int, MemoryRecord] = {}
        for rank, rec in enumerate(fts_hits, start=1):
            rrf_scores[rec.id] = rrf_scores.get(rec.id, 0.0) + 1.0 / (60 + rank)
            record_map[rec.id] = rec
        for rank, (rec, _sim) in enumerate(vec_hits, start=1):
            rrf_scores[rec.id] = rrf_scores.get(rec.id, 0.0) + 1.0 / (60 + rank)
            record_map[rec.id] = rec

        ranked_ids = sorted(rrf_scores.keys(), key=lambda mid: rrf_scores[mid], reverse=True)
        fused = [record_map[mid] for mid in ranked_ids[:k]]
        merged = self._merge_with_recent(group_id, fused, k)
        self.db.increment_hit_counts([m.id for m in merged])
        return merged

    def _merge_with_recent(
        self, group_id: str, hits: list[MemoryRecord], target_k: int
    ) -> list[MemoryRecord]:
        seen = {m.id for m in hits}
        result = list(hits[:target_k])
        # 确保至少带入最近 1 条群记忆作为近期语境锚点
        recent = self.db.list_recent_memories(group_id, limit=2)
        for r in recent:
            if r.id not in seen and len(result) < target_k:
                result.append(r)
                seen.add(r.id)
        return result[:target_k]

    async def build_injection_block(
        self,
        group_id: str,
        user_id: str,
        query: str,
        recent_buffer_lines: list[str] | None = None,
        image_notes: list[str] | None = None,
        current_time_str: str | None = None,
    ) -> str:
        """构建后置注入到 extra_user_content_parts 的轻量动态上下文块（绝不写入 system_prompt）。"""
        sections: list[str] = []

        if current_time_str:
            sections.append(f"当前时间: {current_time_str}")

        if image_notes:
            img_lines = "\n".join(f"- {n}" for n in image_notes if n.strip())
            if img_lines:
                sections.append(f"本轮图片识别:\n{img_lines}")

        # 发言人画像
        profile = self.db.get_member_profile(group_id, user_id)
        if profile and profile.profile_text:
            sections.append(f"当前发言人画像({profile.nickname or user_id}): {profile.profile_text}")

        # 群持久化记忆
        records = await self.recall_records(group_id, query)
        if records:
            mem_lines = [f"- {r.content}" for r in records]
            sections.append("相关群记忆:\n" + "\n".join(mem_lines))

        # 近期旁听消息
        if recent_buffer_lines:
            sections.append("近期群聊旁听:\n" + "\n".join(recent_buffer_lines))

        if not sections:
            return ""

        body = "\n\n".join(sections)
        if len(body) > self.max_chars:
            body = body[: self.max_chars - 3] + "..."
        return f"<group_dynamic_context>\n{body}\n</group_dynamic_context>"
