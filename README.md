# memory-manage (`v2.0`)

> **面向 LLM Agent 的零运行时依赖结构化存储与确定性检索长期记忆引擎**
> Zero-runtime-dependency structured-storage & deterministic-retrieval long-term memory engine for LLM agents — built on Node.js 22+ native `node:sqlite` (FTS5) + physically partitioned Int8 vector slabs (`contentSlab` / `triggerSlab`) + Block-level dual-anchor Cross-Encoder Rerank + window-scoped `turnRecalls` KV-cache dedup + 5 unified read-only main-LLM tools.

完整架构契约见 [docs/CONTRACT-V2.md](./docs/CONTRACT-V2.md) 与 [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)。

## 核心设计理念（v2.0）

1. **极致收敛的 4 核心表 + 2 虚拟 FTS5 表（零 L1 画像、零流前图书管理员、零异步评判器）**：
   - 全局底色规则由宿主 System Prompt / Rules 托管，记忆引擎只专注跨会话与长程上下文的精确存储与召回；
   - `blocks`（8 列）：`Session → Block(Q↔A)` 唯一真相投影、活跃态、`supersededBy` 版本覆盖链与后台提取状态机 `indexed (0|1|2)`；
   - `memoryIndex`（8 列 + `memory_fts`）：三合一派生索引表（`kind = 'content' | 'trigger' | 'entity'`），单 BLOB 紧凑存 `[4B LE float32 scale | Int8[]]`；
   - `blockAttachments`（8 列 + `attachment_fts`）：外置冷附件（`tool_output | mcp_output | web_search | file | surface`）物理隔离落盘，不污染正文向量池；
   - `turnRecalls`（4 列）：每轮已注入记忆台账，以纯函数 `computeActiveWindowContext` 统一处理多轮去重、当前上下文防回声、切分支隔离、重生成复用、L0 压缩水位线重置与回滚清理，并**把增量信封附着在当轮 `user` 消息前以最大化前缀 KV 缓存命中**。
2. **两阶段写入 + 三路并行确定性召回（`<200ms`，热路径 0 次 LLM）**：
   - **写入阶段 1（同步写穿透）**：对话落盘即同步维护 `blocks`、`memoryIndex(content)`、`memory_fts` 与冷附件 `blockAttachments`；
   - **写入阶段 2（异步队列）**：纯寒暄零成本跳过（`indexed=2`），其余块单次轻量模型提取 `{ entities, triggers }`（面向未来提问场景的检索线索）；对 `triggerSlab` 余弦 `>= 0.72` 碰撞触发轻量三选一裁决（`supersede | coexist | duplicate`），并在删除/回滚新块时自动回滚旧块覆盖态；
   - **读取三路并行**：
     - `trigger` 路：`triggerSlab` Query-to-Query 纯 `max(score)`，**不经过 QA Reranker**，优先级最高；
     - `content` 路：BM25 + `contentSlab` → RRF → 块聚合 `s1 + 0.15*s2 + 0.02*s3` → Block 级双侧锚点精排；
     - `entity` 路：B-tree `idx_memoryIndex_entity` 精确扫描 + `>30%` 会话文档频率 IDF 熔断 + 单会话条数上限。
3. **严格 7 字段同构 JSON 注入 + 5 个统一只读工具**：
   - 注入格式固定为 `[MEMORY_CONTEXT]{"fetch":...,"blocks":[...]}[/MEMORY_CONTEXT]`，每块结构完全同构（`blockId, date, status, q, a, truncated, attachments`），按 `createdAt ASC` 排序，绝不泄露内部 `trigger` / 通道分数；
   - 主模型遇到 `truncated != false` 或需要展开 `attachments` / 主动检索时间线时，直接调用 5 个统一只读工具：`memory_search`、`memory_timeline`、`memory_read_block`（含 `part: all|user|assistant|reasoning`）、`memory_search_attachments`、`memory_read_attachment`。

## 快速上手（Quick Start）

### 安装与测试（Node 22.5+ / 推荐 Node 24）

```bash
npm install   # 仅开发依赖 typescript / @types/node，零运行时依赖
npm run build
npm test      # 运行全部 14 个离线回归测试（四表引擎、三路召回、版本覆盖回滚、turnRecalls、LME-V2 套件）
```

### 独立运行示例

```ts
import {
  openStandaloneMemory,
  computeActiveWindowContext,
  recallForTurn,
  saveTurnRecall,
  executeMemoryTool,
} from 'memory-manage';

const mem = openStandaloneMemory({
  dataDir: './data/memory',
  config: {
    apiKey: process.env.OPENAI_API_KEY,
    baseUrl: process.env.OPENAI_BASE_URL, // 兼容 OpenAI / DeepSeek / OpenRouter / Ollama
    fastModel: 'gpt-4o-mini',             // 阶段 2 结构化提取与 L0 压缩共用轻量模型
    embeddingBaseUrl: process.env.EMBEDDING_BASE_URL,
    embeddingApiKey: process.env.EMBEDDING_API_KEY,
    embeddingModel: process.env.EMBEDDING_MODEL,
    rerankBaseUrl: process.env.RERANK_BASE_URL,
    rerankModel: process.env.RERANK_MODEL,
  },
});

const s1 = mem.createSession({ title: '部署记录' });
const u1 = mem.appendMessage(s1.id, { role: 'user', content: '生产网关反向代理端口怎么配？' });
mem.appendMessage(s1.id, {
  parentId: u1.id,
  role: 'assistant',
  content: '宿主 nginx 443 转发至内网 127.0.0.1:3000，SSE 路由必须配置 proxy_buffering off。',
});

// 新会话确定性三路召回 + 增量去重台账
const cur = mem.createSession({ title: '故障排查' });
const cu1 = mem.appendMessage(cur.id, { role: 'user', content: '排查网关 SSE 断流问题' });
const win = computeActiveWindowContext(mem.getSession(cur.id), cu1.parentId, null);

const rec = await recallForTurn({
  query: cu1.content,
  excludeBlockIds: win.visibleBlockIds,
  excludeSessionId: win.entireSessionVisible ? cur.id : null,
});

if (rec.payload) {
  saveTurnRecall(cu1.id, cur.id, rec.payload);
  console.log(rec.promptBlock); // [MEMORY_CONTEXT]{...}[/MEMORY_CONTEXT]
}

// 主模型按需调用 5 个统一只读工具之一
const timelineJson = await executeMemoryTool('memory_timeline', { limit: 10 });
console.log(timelineJson);
mem.close();
```

## 目录结构

| 文件 | 职责 |
|---|---|
| `src/block-store.ts` | `blocks` / `blockAttachments` (`attachment_fts`) / `turnRecalls` 存储、`computeActiveWindowContext` 与无损读原文/附件 |
| `src/search-index.ts` | `memoryIndex` + `memory_fts` 写穿透索引、内存实体词典与单 BLOB 向量后台补全 |
| `src/vector-slab.ts` | 物理隔离的常驻 Int8 连续内存池（`contentSlab` 与 `triggerSlab`） |
| `src/struct-extractor.ts` | 阶段 2 异步 `{ entities, triggers }` 提取队列、寒暄门控与 `triggerSlab` 冲突裁决 |
| `src/search.ts` | 三路确定性检索（Trigger / Content `s1+0.15s2+0.02s3` + Block Rerank / Entity B-tree + IDF 熔断） |
| `src/recall.ts` | `<200ms` 统一召回编排、时间窗解析、截断策略与严格 7 字段同构 JSON 装配 |
| `src/memory-tools.ts` | 5 个统一只读工具 Schema 与执行器 |
| `src/memory.ts` & `src/memory-compactor.ts` | L0 分支安全工作记忆压缩与水位线检查点 |
| `src/standalone.ts` | 零配置独立 SQLite 运行时（`openStandaloneMemory`） |
