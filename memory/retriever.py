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
        dedup_turns: int = 3,
    ) -> None:
        self.db = db
        self.embedding_client = embedding_client
        self.top_k = max(1, top_k)
        self.max_chars = max(120, max_chars)
        self.dedup_turns = max(0, dedup_turns)
        # 按群记录注入轮次计数、近期已注入的记忆 ID 轮次、以及发言人画像 (text, turn)
        self._turn_seq: dict[str, int] = {}
        self._recent_mem_turns: dict[str, dict[int, int]] = {}
        self._recent_profile_turns: dict[str, dict[str, tuple[str, int]]] = {}

    def reset_injection_cache(self, group_id: str) -> None:
        """在上下文发生块状截断后重置本群去重缓存，允许必要记忆重新注入。"""
        self._recent_mem_turns.pop(group_id, None)
        self._recent_profile_turns.pop(group_id, None)

    @staticmethod
    def _truncate_lines_to_budget(header: str, lines: list[str], budget: int) -> str:
        """按行裁剪段落，确保在预算内尽量保留完整条目而非拦腰截断。"""
        if budget <= len(header) + 4 or not lines:
            return ""
        kept: list[str] = []
        used = len(header) + 1  # header + "\n"
        for line in lines:
            cost = len(line) + (1 if kept else 0)
            if used + cost <= budget:
                kept.append(line)
                used += cost
            elif not kept:
                avail = budget - used - 3
                if avail > 8:
                    kept.append(line[:avail] + "...")
                break
            else:
                break
        if not kept:
            return ""
        return f"{header}\n" + "\n".join(kept)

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
        """构建后置注入到 extra_user_content_parts 的轻量动态上下文块（绝不写入 system_prompt）。

        优化点：
        1. 近期去重：同一群在 dedup_turns 轮内已注入过的相同发言人画像与群记忆 ID 不再重复粘贴，
           避免被框架持久化进历史 contexts 导致每轮 Token 滚雪球膨胀。
        2. 分项预算：先保留高优先级的时间与本轮识图，再在剩余预算内为画像/群记忆/近期旁听
           分配独立配额并按行裁剪，避免整块硬截断导致末尾旁听消息被腰斩。
        """
        turn = self._turn_seq.get(group_id, 0) + 1
        self._turn_seq[group_id] = turn

        mem_history = self._recent_mem_turns.setdefault(group_id, {})
        prof_history = self._recent_profile_turns.setdefault(group_id, {})

        # 清理过期去重记录
        if self.dedup_turns > 0:
            expire_before = turn - self.dedup_turns
            for mid in [k for k, t in mem_history.items() if t <= expire_before]:
                mem_history.pop(mid, None)
            for uid in [k for k, (_txt, t) in prof_history.items() if t <= expire_before]:
                prof_history.pop(uid, None)

        fixed_sections: list[str] = []
        if current_time_str:
            fixed_sections.append(f"当前时间: {current_time_str}")

        if image_notes:
            img_lines = "\n".join(f"- {n}" for n in image_notes if n.strip())
            if img_lines:
                fixed_sections.append(f"本轮图片识别:\n{img_lines}")

        # 准备可裁剪段落的候选内容
        profile_text = ""
        profile = self.db.get_member_profile(group_id, user_id)
        if profile and profile.profile_text:
            prev_prof = prof_history.get(user_id)
            if self.dedup_turns == 0 or prev_prof is None or prev_prof[0] != profile.profile_text:
                profile_text = f"当前发言人画像({profile.nickname or user_id}): {profile.profile_text}"

        records = await self.recall_records(group_id, query)
        fresh_records = [
            r for r in records if self.dedup_turns == 0 or r.id not in mem_history
        ]
        mem_lines = [f"- {r.content}" for r in fresh_records]

        buf_lines = [line for line in (recent_buffer_lines or []) if line.strip()]

        # 计算固定段占用后的剩余字符预算
        fixed_used = sum(len(s) for s in fixed_sections) + max(0, len(fixed_sections) - 1) * 2
        remaining = max(0, self.max_chars - fixed_used)

        # 动态分配配额（仅在对应段落非空时分配，避免浪费预算）
        dynamic_sections: list[str] = []
        sep_cost = 2 if fixed_sections else 0

        # 1) 发言人画像（最多占剩余预算的 28%，且至少预留 80 字给后续段落）
        if profile_text and remaining > sep_cost + 20:
            has_more = bool(mem_lines or buf_lines)
            prof_budget = int((remaining - sep_cost) * (0.28 if has_more else 1.0))
            prof_budget = max(prof_budget, min(len(profile_text), 120)) if has_more else (remaining - sep_cost)
            if len(profile_text) > prof_budget:
                clipped_prof = profile_text[: max(12, prof_budget - 3)] + "..."
            else:
                clipped_prof = profile_text
            dynamic_sections.append(clipped_prof)
            remaining = max(0, remaining - sep_cost - len(clipped_prof))
            sep_cost = 2
            if self.dedup_turns > 0 and profile is not None:
                prof_history[user_id] = (profile.profile_text, turn)

        # 2) 近期旁听消息优先保证（如果同时有群记忆，各分约 50%；旁听按最新优先保留）
        buf_section = ""
        mem_section = ""
        if mem_lines and buf_lines and remaining > sep_cost + 30:
            avail = remaining - sep_cost - 2  # 两段之间 "\n\n"
            buf_budget = max(120, int(avail * 0.5))
            mem_budget = max(80, avail - buf_budget)
            # 旁听消息优先保留最新几条
            buf_section = self._truncate_lines_to_budget(
                "近期群聊旁听:", list(reversed(buf_lines)), buf_budget
            )
            if buf_section:
                hdr, *rev_kept = buf_section.split("\n")
                buf_section = hdr + "\n" + "\n".join(reversed(rev_kept))
                # 旁听未用完的预算回收给群记忆
                mem_budget = max(mem_budget, avail - len(buf_section))
            mem_section = self._truncate_lines_to_budget("相关群记忆:", mem_lines, mem_budget)
        elif mem_lines and remaining > sep_cost + 20:
            mem_section = self._truncate_lines_to_budget("相关群记忆:", mem_lines, remaining - sep_cost)
        elif buf_lines and remaining > sep_cost + 20:
            buf_section = self._truncate_lines_to_budget(
                "近期群聊旁听:", list(reversed(buf_lines)), remaining - sep_cost
            )
            if buf_section:
                hdr, *rev_kept = buf_section.split("\n")
                buf_section = hdr + "\n" + "\n".join(reversed(rev_kept))

        if mem_section:
            dynamic_sections.append(mem_section)
            if self.dedup_turns > 0:
                for r in fresh_records:
                    if r.content in mem_section:
                        mem_history[r.id] = turn

        if buf_section:
            dynamic_sections.append(buf_section)

        sections = fixed_sections + dynamic_sections
        if not sections:
            return ""

        body = "\n\n".join(sections)
        if len(body) > self.max_chars:
            body = body[: self.max_chars - 3] + "..."
        return f"<group_dynamic_context>\n{body}\n</group_dynamic_context>"
