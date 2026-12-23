from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Image, Plain, Record
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star, StarTools, register

try:
    from astrbot.core.agent.message import TextPart
except ImportError:  # 兼容旧版 AstrBot
    TextPart = None

from .core import ChunkContextManager, GroupMessageBuffer, LLMCacheTracker, RateLimiter
from .memory import EmbeddingClient, MemoryDB, MemoryRetriever, MemorySummarizer
from .multimodal import VisionService
from .multimodal.t2i import (
    BaseT2IAdapter,
    ComfyUIAdapter,
    OpenAIImageAdapter,
    ServiceOfflineError,
)
from .multimodal.tts import BaseTTSAdapter, GenericHTTPTTSAdapter, OpenAITTSAdapter

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")

_T2I_PROMPT_TRANSLATE_SYS = (
    "You are an expert prompt engineer for anime/illustration image generation models (Anima / SDXL / Danbooru-tag models). "
    "Convert the user's description into concise, concrete English comma-separated Danbooru-style tags and visual descriptors.\n"
    "Rules:\n"
    "1. Output ONLY the English prompt text. No explanations, no quotes, no markdown, no Chinese characters.\n"
    "2. Do NOT add generic quality boilerplate like 'masterpiece, best quality, score_9' (the workflow already prepends them).\n"
    "3. Focus on visual details: subject (e.g. 1girl, 1boy), appearance, clothing, expression, pose, background, lighting, camera angle."
)

_T2I_NEG_TRANSLATE_SYS = (
    "Translate the user's negative image prompt into concise English comma-separated tags. "
    "Output ONLY the English tags, no explanations, no quotes, no Chinese characters."
)


@register(
    "astrbot_plugin_group_lite",
    "Custom",
    "群聊轻量高缓存命中率插件：块状截断 + SQLite群记忆 + 识图/生图(ComfyUI&OpenAI)/生语音(可插拔)",
    "0.1.0",
)
class GroupLitePlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig | None = None) -> None:
        super().__init__(context)
        self.config: dict[str, Any] = dict(config) if config else {}
        self.plugin_dir = Path(__file__).resolve().parent
        self.data_dir = Path(StarTools.get_data_dir("astrbot_plugin_group_lite"))
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_media_dir = self.data_dir / "tmp_media"
        self.tmp_media_dir.mkdir(parents=True, exist_ok=True)

        # 读取各子配置节
        self._scope_cfg = self.config.get("group_scope") or {}
        self._cache_cfg = self.config.get("cache_control") or {}
        self._mem_cfg = self.config.get("memory") or {}
        self._vis_cfg = self.config.get("vision") or {}
        self._t2i_cfg = self.config.get("t2i") or {}
        self._tts_cfg = self.config.get("tts") or {}

        # 初始化 SQLite 存储与核心模块
        self.db = MemoryDB(self.data_dir / "group_lite.db")
        self.ctx_manager = ChunkContextManager(
            max_turns=int(self._cache_cfg.get("max_turns", 30)),
            evict_chunk=int(self._cache_cfg.get("evict_chunk", 10)),
        )
        self.buffer = GroupMessageBuffer(
            max_size=int(self._mem_cfg.get("buffer_size", 20))
        )

        # 可选 Embedding 客户端（默认关闭，保持零额外网络依赖）
        self.embedding_client: EmbeddingClient | None = None
        if self._mem_cfg.get("enable_embedding", False):
            self.embedding_client = EmbeddingClient(
                api_base=str(self._mem_cfg.get("embedding_api_base", "")),
                api_key=str(self._mem_cfg.get("embedding_api_key", "")),
                model=str(self._mem_cfg.get("embedding_model", "bge-m3")),
                timeout=float(self._mem_cfg.get("embedding_timeout", 1.5)),
            )

        self.retriever = MemoryRetriever(
            db=self.db,
            embedding_client=self.embedding_client,
            top_k=int(self._mem_cfg.get("recall_top_k", 5)),
            max_chars=int(self._mem_cfg.get("max_memory_chars", 600)),
        )
        self.summarizer = MemorySummarizer(
            db=self.db,
            embedding_client=self.embedding_client,
        )

        # 识图服务（直接复用 AstrBot 全局配置的“图片转述模型”与提示词）
        self.vision_mode: str = str(self._vis_cfg.get("mode", "on_trigger"))
        self.vision = VisionService(
            db=self.db,
            prompt="请用简明中文描述这张图片的关键内容、文字或表情包含义，不超过80字。",
            cache_max_items=int(self._vis_cfg.get("cache_max_items", 2000)),
            timeout=float(self._vis_cfg.get("timeout", 20.0)),
        )

        # 生图与生语音限流器 + 适配器
        self.t2i_limiter = RateLimiter(
            max_concurrency=int(self._t2i_cfg.get("max_concurrency", 1)),
            user_cooldown_sec=int(self._t2i_cfg.get("user_cooldown_sec", 30)),
        )
        self.tts_limiter = RateLimiter(
            max_concurrency=int(self._tts_cfg.get("max_concurrency", 1)),
            user_cooldown_sec=int(self._tts_cfg.get("user_cooldown_sec", 15)),
        )
        self.t2i_adapter: BaseT2IAdapter = self._build_t2i_adapter()
        self.tts_adapter: BaseTTSAdapter = self._build_tts_adapter()

        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._t2i_calls: int = 0
        self._tts_calls: int = 0
        self.llm_cache_tracker = LLMCacheTracker()
        self._last_prefix_fp: dict[str, tuple[str, list[str], str]] = {}
        self._req_start_ts: dict[str, float] = {}
        self._last_req_ts: dict[str, float] = {}

    # -------------------- 初始化辅助 --------------------

    def _build_t2i_adapter(self) -> BaseT2IAdapter:
        backend = str(self._t2i_cfg.get("backend", "comfyui")).lower()
        connect_timeout = float(self._t2i_cfg.get("connect_timeout", 4.0))
        if backend == "openai":
            return OpenAIImageAdapter(
                base_url=str(self._t2i_cfg.get("openai_base_url", "https://api.openai.com/v1")),
                api_key=str(self._t2i_cfg.get("openai_api_key", "")),
                model=str(self._t2i_cfg.get("openai_model", "gpt-image-1")),
                default_size=str(self._t2i_cfg.get("openai_size", "1024x1024")),
                connect_timeout=connect_timeout,
            )

        wf_custom = str(self._t2i_cfg.get("comfyui_workflow_path", "")).strip()
        wf_path = Path(wf_custom) if wf_custom else (self.plugin_dir / "templates" / "comfyui_default.json")
        return ComfyUIAdapter(
            base_url=str(self._t2i_cfg.get("comfyui_base_url", "http://127.0.0.1:8188")),
            workflow_path=wf_path,
            default_negative=str(self._t2i_cfg.get("comfyui_default_negative", "")),
            connect_timeout=connect_timeout,
            poll_timeout=float(self._t2i_cfg.get("comfyui_poll_timeout", 120.0)),
        )

    def _build_tts_adapter(self) -> BaseTTSAdapter:
        backend = str(self._tts_cfg.get("backend", "openai")).lower()
        timeout = float(self._tts_cfg.get("timeout", 30.0))
        if backend == "generic_http":
            return GenericHTTPTTSAdapter(
                endpoint=str(self._tts_cfg.get("generic_endpoint", "")),
                body_template=str(
                    self._tts_cfg.get(
                        "generic_body_template",
                        '{"text": "{{text}}", "voice": "{{voice}}"}',
                    )
                ),
                api_key=str(self._tts_cfg.get("api_key", "")),
                default_voice=str(self._tts_cfg.get("voice", "default")),
                default_ext=str(self._tts_cfg.get("response_format", "wav")),
                timeout=timeout,
            )

        return OpenAITTSAdapter(
            base_url=str(self._tts_cfg.get("base_url", "http://127.0.0.1:8080/v1")),
            api_key=str(self._tts_cfg.get("api_key", "")),
            model=str(self._tts_cfg.get("model", "tts-1")),
            default_voice=str(self._tts_cfg.get("voice", "alloy")),
            response_format=str(self._tts_cfg.get("response_format", "mp3")),
            timeout=timeout,
        )

    def _spawn_bg(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    # -------------------- 群聊信息与 Provider 获取 --------------------

    def _get_group_id(self, event: AstrMessageEvent) -> str:
        gid = ""
        if hasattr(event, "get_group_id"):
            gid = str(event.get_group_id() or "")
        return gid.strip()

    def _is_group_enabled(self, group_id: str) -> bool:
        if not group_id:
            return False
        disabled = {str(g) for g in (self._scope_cfg.get("disabled_groups") or [])}
        if group_id in disabled:
            return False
        enabled = {str(g) for g in (self._scope_cfg.get("enabled_groups") or [])}
        if enabled and group_id not in enabled:
            return False
        return True

    def _get_provider(self, provider_id: str, event: AstrMessageEvent | None = None) -> Any:
        pid = (provider_id or "").strip()
        if pid and hasattr(self.context, "get_provider_by_id"):
            prov = self.context.get_provider_by_id(pid)
            if prov is not None:
                return prov
        if event is not None and hasattr(self.context, "get_using_provider"):
            try:
                return self.context.get_using_provider(event.unified_msg_origin)
            except TypeError:
                return self.context.get_using_provider()
        return None

    def _get_astrbot_config(self, event: AstrMessageEvent | None = None) -> dict[str, Any]:
        """读取 AstrBot 全局/当前会话配置（兼容不同版本 get_config 签名）。"""
        get_cfg = getattr(self.context, "get_config", None)
        if not callable(get_cfg):
            return {}
        try:
            if event is not None and hasattr(event, "unified_msg_origin"):
                cfg = get_cfg(umo=event.unified_msg_origin)
            else:
                cfg = get_cfg()
            return dict(cfg) if cfg else {}
        except TypeError:
            try:
                cfg = get_cfg()
                return dict(cfg) if cfg else {}
            except Exception:
                return {}
        except Exception:
            return {}

    def _resolve_image_caption_provider(self, event: AstrMessageEvent | None = None) -> tuple[Any, str | None]:
        """直接复用 AstrBot「配置文件 -> 高级 -> 通用设置 -> 图片转述模型」配置。"""
        cfg = self._get_astrbot_config(event)
        prov_settings = cfg.get("provider_settings") or {}
        ltm_settings = cfg.get("provider_ltm_settings") or {}

        caption_pid = str(
            prov_settings.get("default_image_caption_provider_id")
            or ltm_settings.get("image_caption_provider_id")
            or cfg.get("image_caption_provider_id")
            or ""
        ).strip()

        caption_prompt = str(
            prov_settings.get("image_caption_prompt")
            or ltm_settings.get("image_caption_prompt")
            or ""
        ).strip() or None

        if not caption_pid:
            return (None, caption_prompt)

        provider = (
            self.context.get_provider_by_id(caption_pid)
            if hasattr(self.context, "get_provider_by_id")
            else None
        )
        return (provider, caption_prompt)

    @staticmethod
    def _extract_image_refs(event: AstrMessageEvent) -> list[str]:
        refs: list[str] = []
        messages = event.get_messages() if hasattr(event, "get_messages") else []
        for comp in messages:
            if isinstance(comp, Image):
                ref = getattr(comp, "url", None) or getattr(comp, "file", None)
                if ref:
                    refs.append(str(ref))
        return refs

    @staticmethod
    def _extract_plain_text(event: AstrMessageEvent) -> str:
        if hasattr(event, "message_str") and event.message_str:
            return str(event.message_str).strip()
        parts: list[str] = []
        messages = event.get_messages() if hasattr(event, "get_messages") else []
        for comp in messages:
            if isinstance(comp, Plain) and getattr(comp, "text", None):
                parts.append(str(comp.text))
        return " ".join(parts).strip()

    def _save_tmp_media(self, data: bytes, prefix: str, ext: str) -> Path:
        # 清理过多的旧临时文件（保留最近 60 个）
        existing = sorted(self.tmp_media_dir.glob("*"), key=lambda p: p.stat().st_mtime)
        if len(existing) > 60:
            for old in existing[:-60]:
                old.unlink(missing_ok=True)
        path = self.tmp_media_dir / f"{prefix}_{uuid.uuid4().hex[:12]}.{ext.lstrip('.')}"
        path.write_bytes(data)
        return path

    # -------------------- 群消息旁听监听 --------------------

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def on_group_message(self, event: AstrMessageEvent) -> None:
        """静默旁听群消息：写入内存环形队列；silent_all 模式下后台识图；达阈值时后台提炼记忆。"""
        group_id = self._get_group_id(event)
        if not self._is_group_enabled(group_id):
            return

        text = self._extract_plain_text(event)
        image_refs = self._extract_image_refs(event)
        if not text and not image_refs:
            return

        user_id = str(event.get_sender_id() if hasattr(event, "get_sender_id") else "")
        nickname = str(event.get_sender_name() if hasattr(event, "get_sender_name") else user_id)

        if self._mem_cfg.get("enabled", True):
            buf_msg = self.buffer.push(
                group_id=group_id,
                user_id=user_id,
                nickname=nickname,
                content=text,
            )

            # 全量静默识图模式：异步识图后回填到旁听消息条目中，绝不阻塞消息流
            if (
                image_refs
                and self._vis_cfg.get("enabled", True)
                and self.vision_mode == "silent_all"
            ):
                vision_provider, caption_prompt = self._resolve_image_caption_provider(event)
                if vision_provider is not None:
                    async def _fill_vision_notes() -> None:
                        notes = await self.vision.describe_many(
                            image_refs, vision_provider, prompt_override=caption_prompt
                        )
                        if notes:
                            buf_msg.image_notes.extend(notes)

                    self._spawn_bg(_fill_vision_notes())

            # 旁听累计达阈值，后台异步提炼记忆
            threshold = int(self._mem_cfg.get("auto_summarize_threshold", 40))
            if threshold > 0 and self.buffer.get_unsummarized_count(group_id) >= threshold:
                batch = self.buffer.pop_unsummarized_batch(group_id)
                lines = [m.format_line() for m in batch]
                sum_provider = self._get_provider(
                    str(self._mem_cfg.get("summary_provider_id", "")), event
                )
                if lines and sum_provider is not None:
                    self._spawn_bg(self.summarizer.summarize_lines(group_id, lines, sum_provider))

    # -------------------- 核心 LLM 请求钩子（缓存优先） --------------------

    @filter.on_llm_request()
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        """接管块状上下文截断 + 后置注入动态记忆/旁听/识图，严格保护 system_prompt 静态前缀。"""
        group_id = self._get_group_id(event)
        scope_key = group_id or str(getattr(event, "unified_msg_origin", "global"))
        now = time.monotonic()
        prev_ts = self._last_req_ts.get(scope_key)
        gap_sec = (now - prev_ts) if prev_ts is not None else None
        self._req_start_ts[scope_key] = now
        self._last_req_ts[scope_key] = now

        is_group_enabled = self._is_group_enabled(group_id)
        is_private_evict_enabled = (
            not group_id and bool(self._cache_cfg.get("enable_private_chunk_eviction", True))
        )

        # 1. 块状上下文淘汰（群聊与可选私聊均支持，核心提缓存与控长手段）
        if (
            (is_group_enabled or is_private_evict_enabled)
            and self._cache_cfg.get("enable_chunk_eviction", True)
            and isinstance(req.contexts, list)
        ):
            evict_res = self.ctx_manager.process_contexts(req.contexts)
            if evict_res.evicted:
                logger.info(
                    "[Chunk Evict] scope=%s | 淘汰最旧 %d 轮，保留 %d 条消息",
                    scope_key,
                    evict_res.evicted_turns,
                    evict_res.kept_count,
                )
                # 同步尽力回写 AstrBot 会话存储，保证后续轮次前缀保持稳定
                self._spawn_bg(self._sync_conversation_history(event, list(req.contexts)))
                # 仅群聊场景将淘汰的旧对话块后台异步提炼为群记忆，并重置近期注入去重缓存
                if is_group_enabled:
                    self.retriever.reset_injection_cache(group_id)
                    if self._mem_cfg.get("enabled", True) and evict_res.evicted_messages:
                        lines = [f"{m['role']}: {m['content']}" for m in evict_res.evicted_messages]
                        sum_provider = self._get_provider(
                            str(self._mem_cfg.get("summary_provider_id", "")), event
                        )
                        if sum_provider is not None:
                            self._spawn_bg(
                                self.summarizer.summarize_lines(group_id, lines, sum_provider)
                            )

        if not is_group_enabled:
            self._log_llm_request_snapshot(scope_key, req, dyn_chars=0, gap_sec=gap_sec)
            return

        # 2. 按需识图（复用 AstrBot 图片转述模型，原图不长期污染主历史）
        image_notes: list[str] = []
        if self._vis_cfg.get("enabled", True):
            image_refs = self._extract_image_refs(event)
            if image_refs:
                vision_provider, caption_prompt = self._resolve_image_caption_provider(event)
                if vision_provider is not None:
                    image_notes = await self.vision.describe_many(
                        image_refs, vision_provider, prompt_override=caption_prompt
                    )

        # 3. 组装动态尾块（当前时间 + 识图文本 + 发言人画像 + 群记忆 + 增量旁听）
        current_time_str = (
            time.strftime("%Y-%m-%d %H:%M (%a)", time.localtime())
            if self._cache_cfg.get("inject_current_time", True)
            else None
        )

        dynamic_block = ""
        if self._mem_cfg.get("enabled", True):
            user_id = str(event.get_sender_id() if hasattr(event, "get_sender_id") else "")
            query = self._extract_plain_text(event)
            inject_buf_cnt = int(self._mem_cfg.get("inject_buffer_count", 8))
            recent_lines = [
                m.format_line()
                for m in self.buffer.pop_new_for_injection(
                    group_id,
                    inject_buf_cnt,
                    exclude_user_id=user_id,
                    exclude_content=query,
                )
            ]
            dynamic_block = await self.retriever.build_injection_block(
                group_id=group_id,
                user_id=user_id,
                query=query,
                recent_buffer_lines=recent_lines,
                image_notes=image_notes,
                current_time_str=current_time_str,
            )
        elif image_notes or current_time_str:
            parts = []
            if current_time_str:
                parts.append(f"当前时间: {current_time_str}")
            if image_notes:
                parts.append("本轮图片识别:\n" + "\n".join(f"- {n}" for n in image_notes))
            dynamic_block = "<group_dynamic_context>\n" + "\n\n".join(parts) + "\n</group_dynamic_context>"

        # 4. 严格后置注入到 extra_user_content_parts（绝不污染 system_prompt 和历史 contexts）
        if dynamic_block:
            if hasattr(req, "extra_user_content_parts") and isinstance(req.extra_user_content_parts, list):
                if TextPart is not None:
                    req.extra_user_content_parts.append(TextPart(text=dynamic_block))
                else:
                    req.extra_user_content_parts.append({"type": "text", "text": dynamic_block})
            elif hasattr(req, "prompt") and isinstance(req.prompt, str):
                req.prompt = f"{req.prompt}\n\n{dynamic_block}"

        self._log_llm_request_snapshot(scope_key, req, dyn_chars=len(dynamic_block), gap_sec=gap_sec)

    @staticmethod
    def _summarize_extra_parts(req: ProviderRequest) -> tuple[int, int]:
        """统计 req.extra_user_content_parts 的总条目数与总字符数（包含其他插件注入的内容）。"""
        parts = getattr(req, "extra_user_content_parts", None)
        if not isinstance(parts, list) or not parts:
            return (0, 0)
        total_chars = 0
        for p in parts:
            if isinstance(p, dict):
                txt = p.get("text")
                total_chars += len(str(txt)) if txt is not None else len(str(p))
            else:
                txt = getattr(p, "text", None)
                total_chars += len(str(txt)) if txt is not None else len(str(p))
        return (len(parts), total_chars)

    @staticmethod
    def _summarize_tools(req: ProviderRequest) -> tuple[int, str]:
        """统计 req.func_tool 中的工具数量与签名哈希，便于排查工具定义抖动或过大。"""
        ft = getattr(req, "func_tool", None)
        if ft is None:
            return (0, "none")
        tools_list: list[Any] = []
        if isinstance(ft, list):
            tools_list = ft
        else:
            for attr in ("tools", "func_list", "functions"):
                cand = getattr(ft, attr, None)
                if isinstance(cand, list):
                    tools_list = cand
                    break
            if not tools_list and hasattr(ft, "get_func_desc_openai_style"):
                try:
                    cand = ft.get_func_desc_openai_style()
                    if isinstance(cand, list):
                        tools_list = cand
                except Exception:
                    pass
        if not tools_list:
            return (0, "empty")
        sig = json.dumps(
            [
                getattr(t, "name", None) or (t.get("function", {}).get("name") if isinstance(t, dict) else str(t))
                for t in tools_list
            ],
            ensure_ascii=False,
            default=str,
        )
        return (len(tools_list), hashlib.sha256(sig.encode("utf-8")).hexdigest()[:8])

    def _log_llm_request_snapshot(
        self,
        scope_key: str,
        req: ProviderRequest,
        *,
        dyn_chars: int = 0,
        gap_sec: float | None = None,
    ) -> None:
        """打印每轮输入摘要及 system_prompt / 历史头部 / extra_parts / tools 哈希，便于定位缓存未命中原因。"""
        try:
            sys_prompt = str(getattr(req, "system_prompt", "") or "")
            sys_hash = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()[:8]

            contexts = req.contexts if isinstance(getattr(req, "contexts", None), list) else []
            ctx_hashes = [
                hashlib.sha256(json.dumps(m, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:8]
                for m in contexts
            ]
            ctx_head_hash = ctx_hashes[0] if ctx_hashes else "empty"

            user_prompt = str(getattr(req, "prompt", "") or "").replace("\n", " ").strip()
            user_preview = user_prompt[:120] + ("..." if len(user_prompt) > 120 else "")

            extra_cnt, extra_chars = self._summarize_extra_parts(req)
            tool_cnt, tool_hash = self._summarize_tools(req)
            gap_str = "首次" if gap_sec is None else f"{gap_sec:.1f}s"

            prev = self._last_prefix_fp.get(scope_key)
            first_diff_idx: int | None = None
            if prev is None:
                sys_state = "首次"
                ctx_state = "首次"
            else:
                sys_state = "稳定" if sys_hash == prev[0] else "⚠已变化"
                old_hashes = prev[1]
                common_len = min(len(old_hashes), len(ctx_hashes))
                for idx in range(common_len):
                    if old_hashes[idx] != ctx_hashes[idx]:
                        first_diff_idx = idx
                        break
                if first_diff_idx is None:
                    ctx_state = f"前{common_len}条全稳定"
                else:
                    ctx_state = f"⚠第{first_diff_idx}条变化"

            logger.info(
                '[LLM Input] scope=%s | gap=%s | ctx_msgs=%d | sys=%s(%s,%d字) | ctx=%s(%s) | dyn=%d字 | extra=%d(%d字) | tools=%d(%s) | user="%s"',
                scope_key,
                gap_str,
                len(contexts),
                sys_hash,
                sys_state,
                len(sys_prompt),
                ctx_head_hash,
                ctx_state,
                dyn_chars,
                extra_cnt,
                extra_chars,
                tool_cnt,
                tool_hash,
                user_preview,
            )

            if prev is not None and sys_hash != prev[0]:
                old_sys = prev[2]
                diff_pos = 0
                limit = min(len(old_sys), len(sys_prompt))
                while diff_pos < limit and old_sys[diff_pos] == sys_prompt[diff_pos]:
                    diff_pos += 1
                start = max(0, diff_pos - 20)
                logger.warning(
                    "[LLM Input] system_prompt 发生变化(偏移 %d): 旧=%r -> 新=%r",
                    diff_pos,
                    old_sys[start : diff_pos + 60],
                    sys_prompt[start : diff_pos + 60],
                )

            if first_diff_idx is not None:
                logger.warning(
                    "[LLM Input] contexts 第 %d/%d 条发生变化: %s",
                    first_diff_idx,
                    len(contexts),
                    json.dumps(contexts[first_diff_idx], ensure_ascii=False, default=str)[:200],
                )

            self._last_prefix_fp[scope_key] = (sys_hash, ctx_hashes, sys_prompt)
        except Exception as exc:
            logger.debug("Log LLM input snapshot skipped: %s", exc)

    async def _sync_conversation_history(self, event: AstrMessageEvent, new_contexts: list[Any]) -> None:
        """尽力将块状截断后的上下文同步回 AstrBot 会话管理器，确保下一轮继续命中前缀缓存。"""
        conv_mgr = getattr(self.context, "conversation_manager", None)
        if conv_mgr is None:
            return
        try:
            umo = event.unified_msg_origin
            cid = await conv_mgr.get_curr_conversation_id(umo)
            if cid and hasattr(conv_mgr, "update_conversation"):
                await conv_mgr.update_conversation(umo, cid, history=new_contexts)
        except Exception as exc:
            logger.debug("Optional conversation history sync skipped: %s", exc)

    @filter.on_llm_response()
    async def on_llm_response(self, event: AstrMessageEvent, resp: LLMResponse) -> None:
        """记录大模型服务端真实返回的 Prompt Cache 命中 Token 统计与耗时。"""
        group_id = self._get_group_id(event)
        scope_key = group_id or str(getattr(event, "unified_msg_origin", "global"))
        start_ts = self._req_start_ts.pop(scope_key, None)
        elapsed_str = f"{time.monotonic() - start_ts:.1f}s" if start_ts is not None else "n/a"

        parsed = self.llm_cache_tracker.record(resp, scope_key=scope_key)
        if parsed is None:
            logger.debug("LLM response without usage metadata.")
            return
        inp, cached, out = parsed
        miss = max(0, inp - cached)
        cur_rate = (cached / inp * 100.0) if inp > 0 else 0.0
        scope_stats = self.llm_cache_tracker.get_stats(scope_key)
        total_stats = self.llm_cache_tracker.get_stats()
        extra = ""
        if cached == 0 and inp > 0:
            raw = getattr(resp, "raw_completion", None)
            raw_usage = (
                getattr(raw, "usage", None)
                or getattr(raw, "usage_metadata", None)
                or getattr(resp, "usage", None)
            )
            if raw_usage is not None:
                extra = f" | raw_usage={str(raw_usage)[:220]}"
        logger.info(
            "[LLM Cache] scope=%s | 命中 %d/%d (%.1f%%, 未命中 %d) | 输出 %d | 耗时 %s | 本会话 %.1f%% / 全局 %.1f%%%s",
            scope_key,
            cached,
            inp,
            cur_rate,
            miss,
            out,
            elapsed_str,
            scope_stats["total_hit_rate_pct"],
            total_stats["total_hit_rate_pct"],
            extra,
        )

    # -------------------- LLM Tools（精简固定集合，防缓存抖动） --------------------

    @filter.llm_tool(name="generate_group_image")
    async def tool_generate_image(
        self,
        event: AstrMessageEvent,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
    ) -> str:
        """根据描述生成一张图片并直接发送到当前群聊。当群友明确要求画图、生图、配图时调用。

        Args:
            prompt (string): 必须使用英文（禁止中文）。请转换为逗号分隔的英文画面标签/视觉描述（Danbooru 风格，如 "1girl, silver hair, blue eyes, school uniform, standing under cherry blossoms, soft sunlight"），不要重复添加 masterpiece/best quality 等通用画质前缀。
            negative_prompt (string): 可选，必须使用英文逗号分隔的负面提示词，描述不想出现的元素。
            width (number): 图片宽度像素，默认 1024。
            height (number): 图片高度像素，默认 1024。
        """
        if not self._t2i_cfg.get("enabled", True):
            return "生图功能未启用。"
        return await self._execute_t2i(event, prompt, negative_prompt, int(width), int(height))

    @filter.llm_tool(name="send_group_voice")
    async def tool_send_voice(
        self,
        event: AstrMessageEvent,
        text: str,
        voice: str = "",
    ) -> str:
        """将简短文本合成为语音条发送到当前群聊。仅在群友要求发语音、念出来或适合语音回复时调用。

        Args:
            text (string): 需要朗读的简短纯文本内容（不含表情符号和复杂排版）。
            voice (string): 可选音色名，留空使用默认音色。
        """
        if not self._tts_cfg.get("enabled", False):
            return "语音功能未启用，请改用文字回复。"
        return await self._execute_tts(event, text, voice or None)

    @filter.llm_tool(name="search_group_memory")
    async def tool_search_memory(self, event: AstrMessageEvent, query: str) -> str:
        """按关键词主动检索当前群聊的历史持久化记忆。当动态上下文中未包含某件久远群事时调用。

        Args:
            query (string): 需要回忆的关键词、人名或事件描述。
        """
        group_id = self._get_group_id(event)
        if not group_id or not self._mem_cfg.get("enabled", True):
            return "当前会话未启用群记忆。"
        records = await self.retriever.recall_records(group_id, query, limit=6)
        if not records:
            return "未检索到相关的群历史记忆。"
        return "\n".join(f"- [{r.id}] {r.content}" for r in records)

    # -------------------- 多模态核心执行（含队列与离线降级） --------------------

    async def _translate_t2i_text(
        self,
        event: AstrMessageEvent,
        text: str,
        *,
        is_negative: bool = False,
    ) -> str:
        """若提示词包含中日韩字符，自动调用轻量模型转写为英文视觉标签（纯英文时零开销直接返回）。"""
        raw = (text or "").strip()
        if not raw or not _CJK_RE.search(raw):
            return raw

        provider = self._get_provider(
            str(self._mem_cfg.get("summary_provider_id", "")),
            event,
        )
        if provider is None:
            return raw

        sys_prompt = _T2I_NEG_TRANSLATE_SYS if is_negative else _T2I_PROMPT_TRANSLATE_SYS
        try:
            resp = await asyncio.wait_for(
                provider.text_chat(prompt=raw, system_prompt=sys_prompt),
                timeout=15.0,
            )
            translated = str(getattr(resp, "completion_text", "") or "").strip()
            translated = translated.strip("`\"' \n\r")
            translated = re.sub(r"[\r\n]+", ", ", translated)
            if translated:
                logger.info(
                    "T2I %s translated: %s -> %s",
                    "negative_prompt" if is_negative else "prompt",
                    raw,
                    translated,
                )
                return translated
        except Exception as exc:
            logger.warning("T2I prompt translation failed, fallback to original: %s", exc)
        return raw

    async def _execute_t2i(
        self,
        event: AstrMessageEvent,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
    ) -> str:
        uid = str(event.get_sender_id() if hasattr(event, "get_sender_id") else "anon")
        remain = self.t2i_limiter.check_cooldown(uid)
        if remain > 0:
            return f"画图冷却中，请 {remain:.0f} 秒后再试。"

        self.t2i_limiter.mark_used(uid)
        async with self.t2i_limiter.semaphore:
            try:
                en_prompt = await self._translate_t2i_text(event, prompt, is_negative=False)
                en_negative = (
                    await self._translate_t2i_text(event, negative_prompt, is_negative=True)
                    if negative_prompt
                    else ""
                )
                res = await self.t2i_adapter.generate(
                    prompt=en_prompt,
                    negative_prompt=en_negative,
                    width=max(256, min(2048, width)),
                    height=max(256, min(2048, height)),
                )
                img_path = self._save_tmp_media(res.image_bytes, "t2i", res.ext)
                await event.send(event.chain_result([Image.fromFileSystem(str(img_path))]))
                self._t2i_calls += 1
                return "图片已成功生成并发送到群聊。"
            except ServiceOfflineError as exc:
                logger.warning("T2I offline: %s", exc)
                return "本地生图节点当前离线或 Tailscale 未连通，暂时无法画图。"
            except Exception as exc:
                logger.error("T2I failed: %s", exc)
                return f"生图失败：{exc}"

    async def _execute_tts(
        self,
        event: AstrMessageEvent,
        text: str,
        voice: str | None = None,
    ) -> str:
        clean = (text or "").strip()
        if not clean:
            return "语音内容为空。"
        max_len = int(self._tts_cfg.get("max_text_length", 200))
        if len(clean) > max_len:
            clean = clean[:max_len]

        uid = str(event.get_sender_id() if hasattr(event, "get_sender_id") else "anon")
        remain = self.tts_limiter.check_cooldown(uid)
        if remain > 0:
            return f"语音合成冷却中，请 {remain:.0f} 秒后再试。"

        self.tts_limiter.mark_used(uid)
        async with self.tts_limiter.semaphore:
            try:
                res = await self.tts_adapter.synthesize(clean, voice=voice)
                audio_path = self._save_tmp_media(res.audio_bytes, "tts", res.ext)
                await event.send(event.chain_result([Record.fromFileSystem(str(audio_path))]))
                self._tts_calls += 1
                return "语音已成功合成并发送到群聊。"
            except ServiceOfflineError as exc:
                logger.warning("TTS offline: %s", exc)
                return "本地语音节点当前离线或未连通，请改用文字回复。"
            except Exception as exc:
                logger.error("TTS failed: %s", exc)
                return f"语音合成失败：{exc}"

    # -------------------- 群聊与管理指令 --------------------

    @filter.command("draw")
    async def cmd_draw(self, event: AstrMessageEvent, prompt: str = "") -> Any:
        """直接调用本地/OpenAI生图：/draw <提示词>"""
        if not prompt.strip():
            yield event.plain_result("用法：/draw <画面描述>")
            return
        if not self._t2i_cfg.get("enabled", True):
            yield event.plain_result("生图功能未启用。")
            return
        msg = await self._execute_t2i(event, prompt.strip())
        if "成功" not in msg:
            yield event.plain_result(msg)

    @filter.command("say")
    async def cmd_say(self, event: AstrMessageEvent, text: str = "") -> Any:
        """直接调用本地TTS生语音：/say <文本>"""
        if not text.strip():
            yield event.plain_result("用法：/say <要朗读的文本>")
            return
        if not self._tts_cfg.get("enabled", False):
            yield event.plain_result("生语音功能未启用。")
            return
        msg = await self._execute_tts(event, text.strip())
        if "成功" not in msg:
            yield event.plain_result(msg)

    @filter.command("gl_stats")
    async def cmd_stats(self, event: AstrMessageEvent) -> Any:
        """查看缓存稳定率、识图去重命中率与群记忆统计"""
        gid = self._get_group_id(event)
        scope_key = gid or str(getattr(event, "unified_msg_origin", "global"))
        ctx_s = self.ctx_manager.get_stats()
        llm_s = self.llm_cache_tracker.get_stats()
        scope_llm_s = self.llm_cache_tracker.get_stats(scope_key)
        vis_s = self.vision.get_stats()
        db_s = self.db.get_stats(gid or None)

        if llm_s["responses_with_usage"] > 0:
            scope_line = (
                f"- 本会话缓存命中: {scope_llm_s['total_hit_rate_pct']}% "
                f"(命中 {scope_llm_s['total_cached_tokens']:,} / 输入 {scope_llm_s['total_input_tokens']:,} tokens，"
                f"{scope_llm_s['responses_with_usage']} 次)\n"
                if scope_llm_s["responses_with_usage"] > 0
                else ""
            )
            llm_cache_line = (
                f"{scope_line}"
                f"- 全局缓存命中: {llm_s['total_hit_rate_pct']}% "
                f"(累计命中 {llm_s['total_cached_tokens']:,} / 输入 {llm_s['total_input_tokens']:,} tokens，"
                f"输出 {llm_s['total_output_tokens']:,} tokens，统计 {llm_s['responses_with_usage']} 次)\n"
                f"- 最近一次调用: 命中 {llm_s['last_cached_tokens']:,} / {llm_s['last_input_tokens']:,} tokens "
                f"({llm_s['last_hit_rate_pct']}%)\n"
            )
        elif llm_s["responses_without_usage"] > 0:
            llm_cache_line = (
                f"- 大模型缓存命中: 暂无 usage 数据（已收到 {llm_s['responses_without_usage']} 次响应，"
                f"当前模型/中转未返回 usage 字段）\n"
            )
        else:
            llm_cache_line = "- 大模型缓存命中: 暂无数据（尚未产生 LLM 对话）\n"

        report = (
            "【GroupLite 运行统计】\n"
            f"{llm_cache_line}"
            f"- 前缀稳定请求率: {ctx_s['stable_prefix_ratio_pct']}% "
            f"({ctx_s['stable_prefix_requests']}/{ctx_s['total_requests']}，块淘汰 {ctx_s['total_evictions']} 次)\n"
            f"- 块状截断参数: max_turns={ctx_s['max_turns']}, evict_chunk={ctx_s['evict_chunk']}\n"
            f"- 识图模式: {self.vision_mode} | 哈希去重命中率: {vis_s['vision_cache_hit_rate_pct']}% "
            f"(命中 {vis_s['vision_cache_hits']} / 未命中 {vis_s['vision_cache_misses']})\n"
            f"- 本群记忆: {db_s['memories']} 条 | 成员画像: {db_s['profiles']} 人 | 图片缓存: {db_s['image_cache']} 条\n"
            f"- 检索索引: FTS5({db_s['fts_mode']}) + Embedding({'开' if self.embedding_client else '关'})\n"
            f"- 多模态调用: 生图 {self._t2i_calls} 次 | 生语音 {self._tts_calls} 次"
        )
        yield event.plain_result(report)

    @filter.command("gl_mem")
    async def cmd_mem(self, event: AstrMessageEvent, query: str = "") -> Any:
        """查看或搜索当前群持久化记忆：/gl_mem [关键词]"""
        gid = self._get_group_id(event)
        if not gid:
            yield event.plain_result("请在群聊中使用此指令。")
            return
        if query.strip():
            records = await self.retriever.recall_records(gid, query.strip(), limit=8)
        else:
            records = self.db.list_recent_memories(gid, limit=8)
        if not records:
            yield event.plain_result("当前群暂无持久化记忆。")
            return
        lines = [f"[{r.id}] (权重{r.importance}) {r.content}" for r in records]
        yield event.plain_result("【本群持久化记忆】\n" + "\n".join(lines))

    @filter.command("gl_mem_del")
    async def cmd_mem_del(self, event: AstrMessageEvent, memory_id: int = 0) -> Any:
        """删除本群指定 ID 的记忆：/gl_mem_del <id>"""
        gid = self._get_group_id(event)
        if not gid or memory_id <= 0:
            yield event.plain_result("用法：/gl_mem_del <记忆ID>")
            return
        ok = self.db.delete_memory(gid, memory_id)
        yield event.plain_result(f"记忆 #{memory_id} 已删除。" if ok else f"未找到记忆 #{memory_id}。")

    @filter.command("gl_profile")
    async def cmd_profile(self, event: AstrMessageEvent) -> Any:
        """查看本群已记录的成员画像"""
        gid = self._get_group_id(event)
        if not gid:
            yield event.plain_result("请在群聊中使用此指令。")
            return
        profiles = self.db.list_member_profiles(gid, limit=15)
        if not profiles:
            yield event.plain_result("当前群暂无成员画像。")
            return
        lines = [f"- {p.nickname or p.user_id}({p.user_id}): {p.profile_text}" for p in profiles]
        yield event.plain_result("【本群成员画像】\n" + "\n".join(lines))

    @filter.command("gl_summarize")
    async def cmd_summarize(self, event: AstrMessageEvent) -> Any:
        """手动触发一次本群旁听缓冲记忆提炼"""
        gid = self._get_group_id(event)
        if not gid:
            yield event.plain_result("请在群聊中使用此指令。")
            return
        batch = self.buffer.pop_unsummarized_batch(gid)
        if not batch:
            yield event.plain_result("当前没有待提炼的新群聊记录。")
            return
        provider = self._get_provider(str(self._mem_cfg.get("summary_provider_id", "")), event)
        if provider is None:
            yield event.plain_result("未找到可用的摘要模型 Provider。")
            return
        mems, profs = await self.summarizer.summarize_lines(
            gid, [m.format_line() for m in batch], provider
        )
        yield event.plain_result(f"提炼完成：新增群记忆 {mems} 条，更新成员画像 {profs} 人。")

    @filter.command("gl_vision_mode")
    async def cmd_vision_mode(self, event: AstrMessageEvent, mode: str = "") -> Any:
        """动态切换识图触发模式：/gl_vision_mode <on_trigger|silent_all>"""
        mode = mode.strip().lower()
        if mode not in ("on_trigger", "silent_all"):
            yield event.plain_result(
                f"当前识图模式：{self.vision_mode}\n可选切换：/gl_vision_mode on_trigger 或 /gl_vision_mode silent_all"
            )
            return
        self.vision_mode = mode
        yield event.plain_result(f"识图模式已切换为：{mode}")

    async def terminate(self) -> None:
        for task in list(self._bg_tasks):
            task.cancel()
        self.db.close()
