# astrbot_plugin_group_lite

面向 **AstrBot 群聊场景** 的轻量级、高 Prompt Cache 命中率插件。

## 核心特性

1. **缓存命中率优先（块状淘汰 + 前缀净化）**
   - 接管上下文截断逻辑：以**块状淘汰（Chunk Eviction）**替代逐条滑动截断（默认满 30 轮一次性归档并移除最旧 10 轮），保持大多数请求的前缀字节级不变。
   - 动态内容（时间、群记忆、成员画像、近期旁听、识图描述）全部后置注入 `extra_user_content_parts`，**绝不污染 `system_prompt` 静态前缀**。
2. **轻量群聊持久化记忆（单文件 SQLite）**
   - 按 `group_id` 隔离：群公共记忆 + 成员画像 + 纯内存旁听环形缓冲。
   - 默认零额外依赖：`成员画像` + `近期摘要` + `SQLite FTS5 (trigram)`；可选开启 Embedding 向量混合检索（向量以 `BLOB` 存同库，超时自动降级回 FTS5）。
3. **多模态能力（适配本地 Tailscale 节点）**
   - **识图**：直接复用 AstrBot「配置文件 → 高级 → 通用设置 → 图片转述模型」（`default_image_caption_provider_id`）及提示词，无需重复配置；支持 `on_trigger`（按需）与 `silent_all`（全量静默）两种模式切换；内置 `SHA-256` 本地图片去重缓存。
   - **生图（T2I）**：支持 Tailscale 本地 **ComfyUI**（自定义 API Workflow JSON 模板）与 **OpenAI 兼容接口**；内置并发队列与离线优雅降级。
   - **生语音（TTS）**：可插拔 `BaseTTSAdapter`，预置 `OpenAITTSAdapter` 与 `GenericHTTPTTSAdapter`（JSON 模板），方便后续无缝接入 GPT-SoVITS / Fish-Speech / CosyVoice 等本地服务。

## 部署建议（最大化缓存命中率）

1. 将本目录复制到 AstrBot 的 `data/plugins/astrbot_plugin_group_lite` 下并重启/重载插件。
2. **重要**：在 AstrBot 主设置中，将原生上下文轮数上限调大（例如设为 `60`），把实际截断控制权交给本插件的 `cache_control.max_turns`（默认 `30`），避免 AstrBot 原生逐条滑动截断提前破坏前缀缓存。
3. 在 WebUI 中完成基础配置：
   - **识图模型**：直接在 AstrBot 主设置「配置文件 → 高级 → 通用设置 → 图片转述模型」中选择即可，本插件自动复用。
   - `memory.summary_provider_id`：在插件配置中下拉点选便宜快速的模型用于后台异步记忆提炼。
   - `t2i.comfyui_base_url`：填写你的 Tailscale 内网地址（如 `http://100.x.x.x:8188`），并按需替换 `templates/comfyui_default.json` 为你从 ComfyUI 导出的 API 格式工作流（用 `{{prompt}}`、`{{negative_prompt}}`、`{{seed}}`、`{{width}}`、`{{height}}` 作为占位符）。

## 常用指令

- `/gl_stats`：查看前缀稳定率、识图去重命中率、记忆库与多模态统计
- `/gl_mem [关键词]`：查看/搜索当前群记忆
- `/gl_mem_del <id>`：删除指定记忆
- `/gl_profile`：查看本群成员画像
- `/gl_summarize`：手动触发一次旁听记忆提炼
- `/gl_vision_mode <on_trigger|silent_all>`：运行时切换识图模式
- `/draw <提示词>`：直接生图
- `/say <文本>`：直接生语音
