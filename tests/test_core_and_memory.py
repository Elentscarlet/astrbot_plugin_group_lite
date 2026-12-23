from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

# 确保可以以包名导入 astrbot_plugin_group_lite
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from astrbot_plugin_group_lite.core.buffer import GroupMessageBuffer
from astrbot_plugin_group_lite.core.context_manager import (
    ChunkContextManager,
    LLMCacheTracker,
    extract_llm_usage,
)
from astrbot_plugin_group_lite.core.limiter import RateLimiter
from astrbot_plugin_group_lite.memory.db import MemoryDB
from astrbot_plugin_group_lite.memory.retriever import MemoryRetriever
from astrbot_plugin_group_lite.memory.summarizer import MemorySummarizer
from astrbot_plugin_group_lite.multimodal.t2i.comfyui import (
    ComfyUIAdapter,
    build_dynamic_lora_prompt,
    extract_lora_tags,
    merge_lora_syntax,
    parse_dynamic_lora_catalog,
    resolve_lora_input,
)
from astrbot_plugin_group_lite.multimodal.tts.generic_http import GenericHTTPTTSAdapter


class TestChunkContextManager(unittest.TestCase):
    def test_request_window_with_core_owned_history(self) -> None:
        mgr = ChunkContextManager(max_turns=6, evict_chunk=2)
        history = [{"role": "user", "content": str(i)} for i in range(10)]
        for left, right, head, archived in [
            (0, 6, "2", ["0", "1"]),
            (0, 7, "2", []),
            (1, 8, "4", ["2", "3"]),
            (4, 9, "4", []),
            (4, 10, "6", ["4", "5"]),
        ]:
            request = history[left:right]
            result = mgr.process_contexts(request, "a")
            self.assertEqual(request[0]["content"], head)
            self.assertEqual([m["content"] for m in result.evicted_messages], archived)
            self.assertEqual(result.evicted, bool(archived))
        request = history[:]
        self.assertEqual(mgr.process_contexts(request, "b").evicted_turns, 6)
        self.assertEqual(len(request), 4)
        mgr.process_contexts([], "a")
        self.assertTrue(mgr.process_contexts(history[:], "a").evicted)

    def test_chunk_eviction_preserves_prefix_and_system(self) -> None:
        mgr = ChunkContextManager(max_turns=6, evict_chunk=2)
        contexts = [{"role": "system", "content": "static persona"}]
        for i in range(5):
            contexts.append({"role": "user", "content": f"u{i}"})
            contexts.append({"role": "assistant", "content": f"a{i}"})

        # 未满 6 轮：原地完全不变（锁定前缀缓存）
        res1 = mgr.process_contexts(contexts)
        self.assertFalse(res1.evicted)
        self.assertEqual(len(contexts), 11)

        # 第 6 轮进来（包含 tool 调用链）：一次性裁掉最旧 2 轮，保留 system 且新首条是 user
        contexts.append({"role": "user", "content": "u5"})
        contexts.append({"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]})
        contexts.append({"role": "tool", "content": "ok"})
        contexts.append({"role": "assistant", "content": "a5"})

        res2 = mgr.process_contexts(contexts)
        self.assertTrue(res2.evicted)
        self.assertEqual(res2.evicted_turns, 2)
        self.assertEqual(contexts[0]["role"], "system")
        self.assertEqual(contexts[1]["role"], "user")
        self.assertEqual(contexts[1]["content"], "u2")
        self.assertEqual(len(res2.evicted_messages), 4)  # u0, a0, u1, a1


class TestMemoryAndBuffer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = MemoryDB(Path(self._tmp.name) / "test.db")

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_memory_fts_vector_profile_and_image_cache(self) -> None:
        m1 = self.db.add_memory("g1", "群友约定周六晚上一起吃重辣火锅", tags="火锅 聚餐", importance=4, embedding=[1.0, 0.0, 0.0])
        m2 = self.db.add_memory("g1", "群主买了新的 RTX 5090 显卡跑本地 ComfyUI", tags="显卡 ComfyUI", importance=5, embedding=[0.0, 1.0, 0.0])
        self.db.add_memory("g2", "其他群的无关记忆", tags="隔离", importance=3)
        self.assertGreater(m1, 0)
        self.assertGreater(m2, 0)

        # 关键词搜索（隔离 g2）
        hits = self.db.search_fts("g1", "周六火锅")
        self.assertTrue(any("火锅" in h.content for h in hits))
        self.assertFalse(any(h.group_id == "g2" for h in hits))

        # 向量搜索（BLOB 余弦相似度）
        vec_hits = self.db.search_vector("g1", [0.05, 0.99, 0.0], limit=2)
        self.assertEqual(vec_hits[0][0].id, m2)

        # 画像与图片去重缓存
        self.db.upsert_member_profile("g1", "u1", "小明", "喜欢吃辣，经常打游戏")
        prof = self.db.get_member_profile("g1", "u1")
        self.assertIsNotNone(prof)
        self.assertIn("吃辣", prof.profile_text)

        self.db.set_image_cache("hash_abc", "一只戴墨镜的橘猫表情包")
        self.assertEqual(self.db.get_image_cache("hash_abc"), "一只戴墨镜的橘猫表情包")

        # 召回并格式化动态块
        retriever = MemoryRetriever(self.db, top_k=3, max_chars=500, dedup_turns=3)
        block = asyncio.run(
            retriever.build_injection_block(
                group_id="g1",
                user_id="u1",
                query="晚上吃火锅吗",
                recent_buffer_lines=["[16:00] 小明(u1): 饿了"],
                image_notes=["火锅照片"],
                current_time_str="2026-12-18 16:30",
            )
        )
        self.assertIn("<group_dynamic_context>", block)
        self.assertIn("小明", block)
        self.assertIn("火锅", block)
        self.assertIn("火锅照片", block)
        self.assertIn("饿了", block)

        # 紧接着第 2 轮重复查询：已注入过的画像与记忆应去重，不再重复占用 Token
        block2 = asyncio.run(
            retriever.build_injection_block(
                group_id="g1",
                user_id="u1",
                query="晚上吃火锅吗",
                recent_buffer_lines=["[16:01] 小红(u2): 我也去"],
                current_time_str="2026-12-18 16:31",
            )
        )
        self.assertNotIn("当前发言人画像", block2)
        self.assertNotIn("重辣火锅", block2)
        self.assertIn("我也去", block2)

        # 块状截断后重置去重缓存：画像与记忆应允许重新注入
        retriever.reset_injection_cache("g1")
        block3 = asyncio.run(
            retriever.build_injection_block(
                group_id="g1",
                user_id="u1",
                query="晚上吃火锅吗",
                current_time_str="2026-12-18 16:32",
            )
        )
        self.assertIn("当前发言人画像", block3)
        self.assertIn("重辣火锅", block3)

    def test_buffer_and_limiter(self) -> None:
        buf = GroupMessageBuffer(max_size=5)
        for i in range(7):
            buf.push("g1", f"u{i}", f"nick{i}", f"msg{i}")
        recent = buf.get_recent("g1", 3)
        self.assertEqual(len(recent), 3)
        self.assertIn("msg6", recent[-1].format_line())

        # 增量消费旁听消息：排除刚触发的 msg6，且下一轮不重复吐出旧消息
        inc1 = buf.pop_new_for_injection("g1", limit=8, exclude_user_id="u6", exclude_content="msg6")
        self.assertEqual([m.content for m in inc1], ["msg2", "msg3", "msg4", "msg5"])
        inc2 = buf.pop_new_for_injection("g1", limit=8)
        self.assertEqual(inc2, [])
        buf.push("g1", "u8", "nick8", "新旁听消息")
        inc3 = buf.pop_new_for_injection("g1", limit=8)
        self.assertEqual([m.content for m in inc3], ["新旁听消息"])

        batch = buf.pop_unsummarized_batch("g1")
        self.assertEqual(len(batch), 5)
        self.assertEqual(buf.get_unsummarized_count("g1"), 0)

        limiter = RateLimiter(max_concurrency=1, user_cooldown_sec=10)
        self.assertEqual(limiter.check_cooldown("u1"), 0.0)
        limiter.mark_used("u1")
        self.assertGreater(limiter.check_cooldown("u1"), 0.0)

    def test_summarizer_json_parse(self) -> None:
        raw = '```json\n{"memories": [{"content": "群里定好周五开黑", "tags": "开黑", "importance": 4}], "profiles": []}\n```'
        parsed = MemorySummarizer._parse_json_payload(raw)
        self.assertEqual(len(parsed["memories"]), 1)


class TestMultimodalTemplates(unittest.TestCase):
    def test_comfyui_template_replacement(self) -> None:
        wf_path = Path(__file__).resolve().parents[1] / "templates" / "comfyui_default.json"
        adapter = ComfyUIAdapter("http://100.64.0.1:8188", wf_path, default_negative="bad")
        wf = adapter._load_workflow("a cute cat", "", 768, 512, 42)
        self.assertEqual(wf["3"]["inputs"]["seed"], 42)
        self.assertEqual(wf["5"]["inputs"]["width"], 768)
        self.assertEqual(wf["5"]["inputs"]["height"], 512)
        self.assertEqual(wf["6"]["inputs"]["text"], "a cute cat")
        self.assertEqual(wf["7"]["inputs"]["text"], "bad")

    def test_comfyui_anima_lora_manager_template_and_merge(self) -> None:
        default_loras = "<lora:Anima_detailer_by_Volnovik_v2:1.0>,<lora:ANMRurudot_F4H_1530:1.0>"
        wf_path = Path(__file__).resolve().parents[1] / "templates" / "anima_for_bot.json"
        adapter = ComfyUIAdapter(
            "http://100.64.0.1:8188",
            wf_path,
            default_negative="lowres, bad hands",
            default_loras=default_loras,
            lora_merge_mode="append",
        )

        # 1. 无额外 LoRA 时使用默认 LoRA
        wf_default = adapter._load_workflow("1girl, silver hair", "", 800, 1024, 12345)
        self.assertEqual(wf_default["73"]["inputs"]["noise_seed"], 12345)
        self.assertEqual(wf_default["68"]["inputs"]["width"], 800)
        self.assertEqual(wf_default["68"]["inputs"]["height"], 1024)
        self.assertIn("1girl, silver hair", wf_default["67"]["inputs"]["text"])
        self.assertEqual(wf_default["71"]["inputs"]["text"], "lowres, bad hands")
        self.assertEqual(
            wf_default["138"]["inputs"]["value"],
            "<lora:Anima_detailer_by_Volnovik_v2:1.0>,\n<lora:ANMRurudot_F4H_1530:1.0>",
        )

        # 2. append 模式：追加新 LoRA 且同名 LoRA 自动覆盖权重
        wf_append = adapter._load_workflow(
            "1girl",
            "",
            800,
            1024,
            99,
            loras="<lora:Anima_detailer_by_Volnovik_v2:0.6>, <lora:aigrils(anima) V2:0.8>",
        )
        self.assertEqual(
            wf_append["138"]["inputs"]["value"],
            "<lora:Anima_detailer_by_Volnovik_v2:0.6>,\n<lora:ANMRurudot_F4H_1530:1.0>,\n<lora:aigrils(anima) V2:0.8>",
        )

        # 3. override 模式：完全替换默认 LoRA
        merged_override = merge_lora_syntax(
            default_loras,
            "<lora:aigrils(anima) V2:0.9>",
            mode="override",
        )
        self.assertEqual(merged_override, "<lora:aigrils(anima) V2:0.9>")

        # 4. 从中英文提示词中剥离 <lora:...> 避免翻译器破坏
        cleaned, extracted = extract_lora_tags("一个银发少女, <lora:aigrils(anima) V2:0.8>, 在樱花树下")
        self.assertEqual(cleaned, "一个银发少女, 在樱花树下")
        self.assertEqual(extracted, "<lora:aigrils(anima) V2:0.8>")

    def test_dynamic_lora_catalog_prompt_and_resolve(self) -> None:
        catalog = parse_dynamic_lora_catalog(
            [
                "aigrils(anima) V2 | 0.85 | 二次元美少女画风增强",
                "ink_style | 水墨古风插画",
                "<lora:pixel_art:0.7> | 像素风",
            ]
        )
        self.assertEqual(len(catalog), 3)
        self.assertEqual(catalog[0].name, "aigrils(anima) V2")
        self.assertEqual(catalog[0].weight, "0.85")
        self.assertEqual(catalog[1].weight, "1.0")
        self.assertEqual(catalog[2].name, "pixel_art")
        self.assertEqual(catalog[2].weight, "0.7")

        guide = build_dynamic_lora_prompt(
            catalog,
            default_loras="<lora:Anima_detailer_by_Volnovik_v2:1.0>,<lora:ANMRurudot_F4H_1530:1.0>",
        )
        self.assertIn("[可用动态 LoRA 列表]", guide)
        self.assertIn("aigrils(anima) V2", guide)
        self.assertIn("二次元美少女画风增强", guide)
        self.assertIn("Anima_detailer_by_Volnovik_v2", guide)

        # LLM 直接传名称 / 带权重名称 / 完整标签都能规范解析
        resolved = resolve_lora_input("aigrils(anima) V2, ink_style:0.6, <lora:pixel_art:0.9>", catalog)
        self.assertEqual(
            resolved,
            "<lora:aigrils(anima) V2:0.85>,\n<lora:ink_style:0.6>,\n<lora:pixel_art:0.9>",
        )

    def test_generic_tts_json_escaping(self) -> None:
        adapter = GenericHTTPTTSAdapter(
            endpoint="http://100.64.0.1:9880/tts",
            body_template='{"text": "{{text}}", "speaker": "{{voice}}"}',
        )
        body = adapter._build_body('她说："你好\n世界"', "girl_01")
        dumped = json.dumps(body, ensure_ascii=False)
        self.assertIn("girl_01", dumped)
        self.assertEqual(body["text"], '她说："你好\n世界"')


class TestLLMCacheTracker(unittest.TestCase):
    def test_extract_and_track_multiple_providers(self) -> None:
        from types import SimpleNamespace

        tracker = LLMCacheTracker()

        # 1. AstrBot 标准化 resp.usage
        r1 = SimpleNamespace(
            usage=SimpleNamespace(input_cached=2000, input_other=500, output=100),
            raw_completion=None,
        )
        self.assertEqual(tracker.record(r1, scope_key="group_a"), (2500, 2000, 100))

        # 2. OpenAI / DeepSeek raw_completion (prompt_tokens_details.cached_tokens)
        r2 = SimpleNamespace(
            usage=None,
            raw_completion=SimpleNamespace(
                usage=SimpleNamespace(
                    prompt_tokens=3000,
                    completion_tokens=200,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=2400),
                )
            ),
        )
        self.assertEqual(tracker.record(r2, scope_key="private_b"), (3000, 2400, 200))

        # 3. DeepSeek prompt_cache_hit_tokens 补充到未映射 cached 的 resp.usage
        r3 = SimpleNamespace(
            usage=SimpleNamespace(input_cached=0, input_other=1000, output=50),
            raw_completion={
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 50,
                    "prompt_cache_hit_tokens": 800,
                    "prompt_cache_miss_tokens": 200,
                }
            },
        )
        self.assertEqual(tracker.record(r3, scope_key="group_a"), (1000, 800, 50))

        # 4. Anthropic 风格
        r4 = SimpleNamespace(
            usage=None,
            raw_completion={
                "usage": {
                    "input_tokens": 200,
                    "cache_read_input_tokens": 1500,
                    "cache_creation_input_tokens": 300,
                    "output_tokens": 120,
                }
            },
        )
        self.assertEqual(extract_llm_usage(r4), (2000, 1500, 120))

        # 5. Gemini 风格
        r5 = SimpleNamespace(
            usage=None,
            raw_completion={
                "usage_metadata": {
                    "prompt_token_count": 4000,
                    "cached_content_token_count": 3000,
                    "candidates_token_count": 150,
                }
            },
        )
        self.assertEqual(extract_llm_usage(r5), (4000, 3000, 150))

        stats = tracker.get_stats()
        self.assertEqual(stats["responses_with_usage"], 3)
        self.assertEqual(stats["total_input_tokens"], 6500)
        self.assertEqual(stats["total_cached_tokens"], 5200)
        self.assertEqual(stats["total_hit_rate_pct"], 80.0)
        self.assertEqual(stats["last_hit_rate_pct"], 80.0)

        # 按会话拆分的统计应独立准确
        ga = tracker.get_stats("group_a")
        self.assertEqual(ga["responses_with_usage"], 2)
        self.assertEqual(ga["total_input_tokens"], 3500)
        self.assertEqual(ga["total_cached_tokens"], 2800)
        pb = tracker.get_stats("private_b")
        self.assertEqual(pb["responses_with_usage"], 1)
        self.assertEqual(pb["total_input_tokens"], 3000)


if __name__ == "__main__":
    unittest.main()
