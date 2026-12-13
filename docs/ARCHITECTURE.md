# 架构设计规范 · `memory-manage (v2)`

> 本文档为 `packages/memory-manage` v2 的源码模块地图与运行概览；完整的数据表 Schema、写入规则、三路召回算法、窗口去重生命周期与 JSON 注入协议以 [CONTRACT-V2.md](./CONTRACT-V2.md) 为权威契约。

## 1. 源码模块地图（`src/` · 18 个模块）

| 模块 | 职责 |
| :--- | :--- |
| `src/index.ts` | 公共 API 统一出口 |
| `src/types.ts` | 零运行时代码的领域与协议类型（`BlockRecord`、`MemoryIndexRow`、`BlockAttachmentMeta`、`TurnRecallRecord`、`TurnMemoryContextPayload` 等） |
| `src/host.ts` | 宿主依赖反转契约 `configureMemoryHost(host)`、`MemoryDb`、`MemoryRuntimeConfig` |
| `src/standalone.ts` | 零依赖 Node 22+ `node:sqlite` 独立运行时 `openStandaloneMemory()`（4 张核心表建表与索引、嵌套事务毒药回滚、多实例隔离与 `close()` 清理） |
| `src/utils.ts` | 共享纯工具（`SAFE_ID_RE`、`normalizeAttachmentKind`、`normalizeEntityName`、`resolveFastModel`、`applyNoThinkingFlag`、`buildProviderHeaders`、`extractJsonObject`） |
| `src/errors.ts` | 异常安全提取与 `AbortError` 判定 |
| `src/tokenizer.ts` | 零依赖中文优先两阶段分词器、Markdown 章节感知分块器、FTS5 查询编译器与片段提取 |
| `src/embeddings.ts` | OpenAI 兼容 `/embeddings` 客户端（4 路受控并发 + 退避重试）与单列 BLOB 编解码 `packInt8Vec` / `unpackInt8Vec`（`[4B LE float32 scale \| Int8[]]`） |
| `src/reranker.ts` | 可选 Cross-Encoder `/rerank` 客户端（同源 Key 自动复用、12s 超时 + 退避重试 + fail-open 降级） |
| `src/vector-slab.ts` | 物理分板的常驻 Int8 向量池（`contentSlab` 与 `triggerSlab` 独立扫描、O(1) swap-remove、O(1) `excludeBlockIds` 过滤） |
| `src/block-store.ts` | `blocks` 确定性 Q↔A 投影、`blockAttachments` 冷文件原子落盘与 `attachment_fts` 纯词法反查、`turnRecalls` 窗口注入台账、`computeActiveWindowContext`（`visibleBlockIds`）、`readBlockFull`（含 `part='reasoning'`）、`listTimelineBlocks` 与级联删除/覆写链回滚保护 |
| `src/memory.ts` | L0 分支感知工作记忆检查点存储（提供 `watermarkNodeId` 水位线）与 `pinnedNotes` 保护 |
| `src/memory-compactor.ts` | L0 自动/手动增量压缩引擎与 `onCompactionCommitted` 通知钩子 |
| `src/search-index.ts` | 写穿透 `memoryIndex` + `memory_fts` 维护、`isActive` 分支零重算翻转、实体词表与会话 DF 缓存、后台限流向量回填 |
| `src/struct-extractor.ts` | 两阶段异步结构提取队列：零成本寒暄门禁、单次 `{ entities, triggers }` 提取、泛词黑名单、`triggerSlab`（`sim >= 0.72`）冲突碰撞与三选一覆盖裁决（`supersede \| coexist \| duplicate`） |
| `src/search.ts` | 三路纯算法检索原语：`searchTriggerChannel`（纯 `max` 不进 Rerank）、`searchContentChannel`（BM25+Int8 → RRF → `s1 + 0.15*s2 + 0.02*s3` → Block 级双侧 Rerank）、`searchEntityChannel`（B-tree 覆盖索引 + `>30%` IDF 熔断 + Per-Session Cap） |
| `src/recall.ts` | 统一 `<200ms` 确定性轮次召回 `recallForTurn`、优先级配额（`trigger > content > entity`）、居中/头尾精确截断（`false \| 'q' \| 'a' \| 'qa'`）与严格同构 7 字段 JSON 拼装 |
| `src/memory-tools.ts` | 直接面向主模型的 5 个统一只读工具（`memory_search`、`memory_timeline`、`memory_read_block`、`memory_search_attachments`、`memory_read_attachment`） |

## 2. 核心设计变化（相比 v1 / `mvp-3`）

- **彻底移除 4 个高复杂度旧模块**：前置 Librarian（`agentic-recall.ts`、`librarian-tools.ts`）、L1 简历画像库（`user-profile.ts`）与异步自由文本 `tips` 裁判（`feedback-learner.ts`）；
- **核心表收口为 4 张（28 列）**：`blocks`、`memoryIndex`（`content` / `trigger` / `entity` 三合一）、`blockAttachments`、`turnRecalls`；
- **窗口级零重复注入 + 前缀缓存友好**：按活跃窗口 `[watermarkNodeId 之后 .. parentId]` 计算 `visibleBlockIds`，历史轮次由 `turnRecalls` 原样回放，本轮仅增量附着差集至当轮 `user` 消息前。
