from __future__ import annotations

import array
import math
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MemoryRecord:
    id: int
    group_id: str
    content: str
    tags: str
    importance: int
    created_at: float
    hit_count: int = 0


@dataclass
class MemberProfile:
    group_id: str
    user_id: str
    nickname: str
    profile_text: str
    updated_at: float


def pack_vector(vec: list[float]) -> bytes:
    arr = array.array("f", vec)
    return arr.tobytes()


def unpack_vector(blob: bytes) -> array.array:
    arr = array.array("f")
    arr.frombytes(blob)
    return arr


def cosine_similarity(a: list[float] | array.array, b: list[float] | array.array) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    return (dot / denom) if denom > 1e-12 else 0.0


class MemoryDB:
    """单文件轻量 SQLite 存储层：群记忆 + FTS5 全文检索 + 可选向量 BLOB + 成员画像 + 识图缓存。"""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._fts_mode: str = "none"  # trigram | unicode61 | none
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS group_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    group_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '',
                    importance INTEGER NOT NULL DEFAULT 3,
                    embedding BLOB,
                    created_at REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_group_memories_gid_time "
                "ON group_memories(group_id, created_at DESC);"
            )

            # 尝试创建 FTS5 索引（优先 trigram 适配中文，不支持则降级 unicode61）
            self._init_fts(cur)

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS member_profiles (
                    group_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    nickname TEXT NOT NULL DEFAULT '',
                    profile_text TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (group_id, user_id)
                );
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS image_cache (
                    img_hash TEXT PRIMARY KEY,
                    description TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    last_used_at REAL NOT NULL
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_image_cache_lru ON image_cache(last_used_at ASC);"
            )
            self._conn.commit()

    def _init_fts(self, cur: sqlite3.Cursor) -> None:
        # 检查是否已存在
        row = cur.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='group_memories_fts'"
        ).fetchone()
        if row:
            sql_text = (row["sql"] or "").lower()
            self._fts_mode = "trigram" if "trigram" in sql_text else "unicode61"
            return

        for mode, tokenizer in (("trigram", "trigram"), ("unicode61", "unicode61")):
            try:
                cur.execute(
                    f"""
                    CREATE VIRTUAL TABLE group_memories_fts USING fts5(
                        content,
                        tags,
                        content='group_memories',
                        content_rowid='id',
                        tokenize='{tokenizer}'
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS group_memories_ai AFTER INSERT ON group_memories BEGIN
                        INSERT INTO group_memories_fts(rowid, content, tags)
                        VALUES (new.id, new.content, new.tags);
                    END;
                    """
                )
                cur.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS group_memories_ad AFTER DELETE ON group_memories BEGIN
                        INSERT INTO group_memories_fts(group_memories_fts, rowid, content, tags)
                        VALUES ('delete', old.id, old.content, old.tags);
                    END;
                    """
                )
                cur.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS group_memories_au AFTER UPDATE OF content, tags ON group_memories BEGIN
                        INSERT INTO group_memories_fts(group_memories_fts, rowid, content, tags)
                        VALUES ('delete', old.id, old.content, old.tags);
                        INSERT INTO group_memories_fts(rowid, content, tags)
                        VALUES (new.id, new.content, new.tags);
                    END;
                    """
                )
                self._fts_mode = mode
                return
            except sqlite3.OperationalError:
                continue
        self._fts_mode = "none"

    @property
    def fts_mode(self) -> str:
        return self._fts_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -------------------- 群记忆 CRUD & 检索 --------------------

    def add_memory(
        self,
        group_id: str,
        content: str,
        tags: str = "",
        importance: int = 3,
        embedding: list[float] | None = None,
    ) -> int:
        content = content.strip()
        if not content:
            return -1
        now = time.time()
        blob = pack_vector(embedding) if embedding else None
        with self._lock:
            # 简单精确去重：同群完全相同内容则仅更新时间与权重
            existing = self._conn.execute(
                "SELECT id FROM group_memories WHERE group_id = ? AND content = ? LIMIT 1",
                (group_id, content),
            ).fetchone()
            if existing:
                mem_id = int(existing["id"])
                self._conn.execute(
                    "UPDATE group_memories SET importance = MAX(importance, ?), created_at = ?, "
                    "embedding = COALESCE(?, embedding) WHERE id = ?",
                    (importance, now, blob, mem_id),
                )
                self._conn.commit()
                return mem_id

            cur = self._conn.execute(
                "INSERT INTO group_memories (group_id, content, tags, importance, embedding, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (group_id, content, tags.strip(), max(1, min(5, importance)), blob, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def delete_memory(self, group_id: str, memory_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM group_memories WHERE group_id = ? AND id = ?",
                (group_id, memory_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def list_recent_memories(self, group_id: str, limit: int = 10) -> list[MemoryRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, group_id, content, tags, importance, created_at, hit_count "
                "FROM group_memories WHERE group_id = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (group_id, max(1, limit)),
            ).fetchall()
            return [MemoryRecord(**dict(r)) for r in rows]

    def search_fts(self, group_id: str, query: str, limit: int = 8) -> list[MemoryRecord]:
        q = query.strip()
        if not q:
            return []
        with self._lock:
            rows = []
            # FTS5 trigram 需要至少 3 个字符，否则回退 LIKE
            if self._fts_mode == "trigram" and len(q) >= 3:
                safe_q = q.replace('"', '""')
                try:
                    rows = self._conn.execute(
                        """
                        SELECT m.id, m.group_id, m.content, m.tags, m.importance, m.created_at, m.hit_count
                        FROM group_memories_fts f
                        JOIN group_memories m ON m.id = f.rowid
                        WHERE m.group_id = ? AND group_memories_fts MATCH ?
                        ORDER BY bm25(group_memories_fts), m.importance DESC, m.created_at DESC
                        LIMIT ?
                        """,
                        (group_id, f'"{safe_q}"', limit),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            elif self._fts_mode == "unicode61":
                tokens = [t.replace('"', "") for t in q.split() if len(t) >= 2][:6]
                if tokens:
                    match_expr = " OR ".join(f'"{t}"' for t in tokens)
                    try:
                        rows = self._conn.execute(
                            """
                            SELECT m.id, m.group_id, m.content, m.tags, m.importance, m.created_at, m.hit_count
                            FROM group_memories_fts f
                            JOIN group_memories m ON m.id = f.rowid
                            WHERE m.group_id = ? AND group_memories_fts MATCH ?
                            ORDER BY bm25(group_memories_fts), m.importance DESC
                            LIMIT ?
                            """,
                            (group_id, match_expr, limit),
                        ).fetchall()
                    except sqlite3.OperationalError:
                        rows = []

            if not rows:
                # 轻量关键词 LIKE 兜底（提取 2~4 字片段或空格分词，适配中文短句）
                keywords = self._extract_fallback_keywords(q)
                if keywords:
                    clauses = " OR ".join(["(content LIKE ? OR tags LIKE ?)"] * len(keywords))
                    params: list[object] = [group_id]
                    for kw in keywords:
                        like_pat = f"%{kw}%"
                        params.extend([like_pat, like_pat])
                    params.append(limit)
                    rows = self._conn.execute(
                        f"""
                        SELECT id, group_id, content, tags, importance, created_at, hit_count
                        FROM group_memories
                        WHERE group_id = ? AND ({clauses})
                        ORDER BY importance DESC, created_at DESC
                        LIMIT ?
                        """,
                        params,
                    ).fetchall()

            return [MemoryRecord(**dict(r)) for r in rows]

    @staticmethod
    def _extract_fallback_keywords(query: str) -> list[str]:
        cleaned = "".join(ch if ch.isalnum() or "\u4e00" <= ch <= "\u9fff" else " " for ch in query)
        parts = [p for p in cleaned.split() if len(p) >= 2]
        keywords: list[str] = []
        seen: set[str] = set()

        def _add(tok: str) -> None:
            if tok and tok not in seen and len(keywords) < 8:
                seen.add(tok)
                keywords.append(tok)

        for p in parts:
            if len(p) <= 3:
                _add(p)
            else:
                # 既保留原词，也切出 2-gram 以覆盖中文复合短语（如“周六火锅” -> “周六”、“火锅”）
                _add(p)
                step = 1 if len(p) <= 6 else max(2, len(p) // 4)
                for i in range(0, len(p) - 1, step):
                    seg = p[i : i + 2]
                    if len(seg) == 2:
                        _add(seg)
            if len(keywords) >= 8:
                break
        return keywords

    def search_vector(
        self,
        group_id: str,
        query_vec: list[float],
        limit: int = 8,
        min_score: float = 0.25,
    ) -> list[tuple[MemoryRecord, float]]:
        if not query_vec:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, group_id, content, tags, importance, embedding, created_at, hit_count "
                "FROM group_memories WHERE group_id = ? AND embedding IS NOT NULL "
                "ORDER BY created_at DESC LIMIT 1500",
                (group_id,),
            ).fetchall()

        scored: list[tuple[MemoryRecord, float]] = []
        for r in rows:
            blob = r["embedding"]
            if not blob:
                continue
            vec = unpack_vector(blob)
            score = cosine_similarity(query_vec, vec)
            if score >= min_score:
                rec = MemoryRecord(
                    id=r["id"],
                    group_id=r["group_id"],
                    content=r["content"],
                    tags=r["tags"],
                    importance=r["importance"],
                    created_at=r["created_at"],
                    hit_count=r["hit_count"],
                )
                scored.append((rec, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def increment_hit_counts(self, memory_ids: list[int]) -> None:
        if not memory_ids:
            return
        with self._lock:
            placeholders = ",".join("?" for _ in memory_ids)
            self._conn.execute(
                f"UPDATE group_memories SET hit_count = hit_count + 1 WHERE id IN ({placeholders})",
                memory_ids,
            )
            self._conn.commit()

    # -------------------- 成员画像 --------------------

    def upsert_member_profile(
        self, group_id: str, user_id: str, nickname: str, profile_text: str, max_chars: int = 160
    ) -> None:
        profile_text = profile_text.strip()[:max_chars]
        if not profile_text:
            return
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO member_profiles (group_id, user_id, nickname, profile_text, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(group_id, user_id) DO UPDATE SET
                    nickname = CASE WHEN excluded.nickname != '' THEN excluded.nickname ELSE member_profiles.nickname END,
                    profile_text = excluded.profile_text,
                    updated_at = excluded.updated_at
                """,
                (group_id, user_id, nickname or "", profile_text, now),
            )
            self._conn.commit()

    def get_member_profile(self, group_id: str, user_id: str) -> MemberProfile | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT group_id, user_id, nickname, profile_text, updated_at "
                "FROM member_profiles WHERE group_id = ? AND user_id = ?",
                (group_id, user_id),
            ).fetchone()
            return MemberProfile(**dict(row)) if row else None

    def list_member_profiles(self, group_id: str, limit: int = 30) -> list[MemberProfile]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT group_id, user_id, nickname, profile_text, updated_at "
                "FROM member_profiles WHERE group_id = ? ORDER BY updated_at DESC LIMIT ?",
                (group_id, limit),
            ).fetchall()
            return [MemberProfile(**dict(r)) for r in rows]

    # -------------------- 识图哈希去重缓存 --------------------

    def get_image_cache(self, img_hash: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT description FROM image_cache WHERE img_hash = ?",
                (img_hash,),
            ).fetchone()
            if not row:
                return None
            self._conn.execute(
                "UPDATE image_cache SET last_used_at = ? WHERE img_hash = ?",
                (time.time(), img_hash),
            )
            self._conn.commit()
            return str(row["description"])

    def set_image_cache(self, img_hash: str, description: str, max_items: int = 2000) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO image_cache (img_hash, description, created_at, last_used_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(img_hash) DO UPDATE SET
                    description = excluded.description,
                    last_used_at = excluded.last_used_at
                """,
                (img_hash, description.strip(), now, now),
            )
            # LRU 淘汰超限旧缓存
            count = self._conn.execute("SELECT COUNT(*) AS c FROM image_cache").fetchone()["c"]
            if count > max_items:
                overflow = count - max_items
                self._conn.execute(
                    "DELETE FROM image_cache WHERE img_hash IN "
                    "(SELECT img_hash FROM image_cache ORDER BY last_used_at ASC LIMIT ?)",
                    (overflow,),
                )
            self._conn.commit()

    def get_stats(self, group_id: str | None = None) -> dict[str, int | str]:
        with self._lock:
            if group_id:
                mem_cnt = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM group_memories WHERE group_id = ?", (group_id,)
                ).fetchone()["c"]
                prof_cnt = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM member_profiles WHERE group_id = ?", (group_id,)
                ).fetchone()["c"]
            else:
                mem_cnt = self._conn.execute("SELECT COUNT(*) AS c FROM group_memories").fetchone()["c"]
                prof_cnt = self._conn.execute("SELECT COUNT(*) AS c FROM member_profiles").fetchone()["c"]
            img_cnt = self._conn.execute("SELECT COUNT(*) AS c FROM image_cache").fetchone()["c"]
        return {
            "memories": int(mem_cnt),
            "profiles": int(prof_cnt),
            "image_cache": int(img_cnt),
            "fts_mode": self._fts_mode,
        }
