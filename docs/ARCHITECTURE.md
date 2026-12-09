# 架构设计规范 · `memory-manage (mvp-3)`

> 本文档描述 `mvp-3` 四层长期记忆引擎的源码模块划分、数据模型、核心不变式、读写管道、只读核验逃生口以及宿主/独立运行生命周期契约，所有细节均直接对应 `src/` 真实实现。

---

## 0. 源码模块地图（`src/`）

| 模块 | 职责 |
| :--- | :--- |
| `src/index.ts` | 公共 API 统一出口 |
| `src/types.ts` | 零运行时代码的领域类型定义（`ChatNode` / `BlockRecord` / `BlockDetailMeta` / `WorkingMemory` / `UserProfileFact` / `RecallItem` 等） |
| `src/host.ts` | 宿主依赖反转契约 `configureMemoryHost(host)`、`MemoryDb`、`MemoryRuntimeConfig` 与回落估算器（`estimateTokens` / `normalizeUsage`） |
| `src/standalone.ts` | 零依赖 Node 22+ `node:sqlite` 独立运行时 `openStandaloneMemory()`（建表/索引、嵌套事务毒药回滚、多实例隔离与 `close()` 资源清理） |
| `src/utils.ts` | 内部共享纯工具（`SAFE_ID_RE`、`VALID_DETAIL_KINDS`、`isLocalUrl`、`isDeepSeekModel`、`resolveEndpointUrl`、`extractJsonObject`） |
| `src/errors.ts` | 异常安全提取与 `AbortError` 判定 |
| `src/tokenizer.ts` | 零依赖中文优先两阶段分词器、Markdown 章节感知分块器、口语虚词查询编译器与高密度片段提取 |
| `src/embeddings.ts` | OpenAI 兼容 `/embeddings` 客户端（4 路受控并发 + 快速失败取消 + 退避重试）、Float32 / 对称 Int8 SQ8 编解码与零分配点积 |
| `src/reranker.ts` | 可选 Cross-Encoder `/rerank` 客户端（同源 Key 自动复用、12s 超时 + 退避重试 + fail-open 降级） |
| `src/vector-slab.ts` | 常驻连续 `Int8Array` 向量池（按 `dbRef + modelKey` 隔离、O(1) swap-remove、支持 `allowedSessionIds` fail-closed 过滤） |
| `src/block-store.ts` | L2 确定性 `Block(Q↔A)` 投影、L3 外部冷细节原子落盘、`detail_fts` 纯 FTS5 倒排索引、`readBlockFull` / `readBlockDetail` 无损分页与 `match` 100% 全文扫描 |
| `src/memory.ts` | L0 分支感知工作记忆检查点存储、`pinnedNotes` 保护与导入导出 |
| `src/memory-compactor.ts` | L0 自动/手动增量压缩引擎（支持非 DeepSeek 供应商与失败回退） |
| `src/user-profile.ts` | L1 独立用户画像小表、Int8 阈值匹配、L1→L2 原话下钻与后台防抖静默提炼 |
| `src/search-index.ts` | 写穿透索引维护（按 `WeakSet<MemoryHost>` 注册宿主钩子、FTS5 同步、`isActive` 翻转、后台 O(N) 限流向量回填） |
| `src/search.ts` | SQLite FTS5 + Int8 向量池 + 文件兜底 BM25 + RRF 融合 + 同 Block 归并 + 可选 Cross-Encoder 精排 |
| `src/rag-recall.ts` | Stage 0 跨会话召回（相对时间窗解析、防假前提门控、确定性 Block 还原、自适应升级判定 `shouldEscalateFromStage0`） |
| `src/agentic-recall.ts` | Stage 2 纯图书管理员多步检索（4 工具 + 择优早停）与唯一统一编排入口 `orchestrateCrossSessionRecall` |
| `src/verify-tools.ts` | 面向下游主模型的 4 个只读核验工具（`MEMORY_VERIFY_TOOLS` + `executeMemoryVerifyTool` + `MemoryVerifyScope`） |

---

## 1. 核心设计不变式（Invariants）

1. **零第三方运行时依赖**：仅使用 Node.js 22+ 标准库（`node:sqlite`、`node:crypto`、`node:fs`、`node:path`）与标准 `fetch`，不依赖外部向量数据库进程、原生 C++ 插件或 WASM 分词器。
2. **唯一原文真相（Single Source of Truth）**：对话原话只存在 `nodes` 表；`blocks` 只存轻量结构投影（零正文冗余），`searchChunks` 只存可重建的检索切片，`blockDetails` 仅存磁盘 JSON 元数据指针。
3. **重外部细节物理隔离 + 独立冷箱倒排**：网页抓取、A11y 无障碍树、120K 文本附件、工作台 JSON、MCP/Shell/Browser 工具原始返回**绝不进入**会话内存树、**绝不进入** `searchChunks` 向量池，统一原子落盘到 `<detailsDir>/<sessionId>/<detailId>.json`；词法反查走独立的纯 SQLite FTS5 虚拟表 `detail_fts`（零向量调用、零向量池污染），总目录仅留 1 条 `≤ 320` 字的 `detail_meta` 回执切片。
4. **纯图书管理员 vs 唯一思考者**：流前 Agentic 子代理只负责检索、阅读、打开冷细节并输出结构化 JSON 选单（`selected` / `noEvidence`），绝不写二手散文总结塞给主模型，绝不替主模型做加减计算或下最终结论；主模型则可通过只读核验逃生口（`verify-tools`）在需要时直接对原件做 100% 扫描或无损翻页。
5. **作用域隔离默认 Fail-Closed**：`allowedSessionIds == null`（`undefined` / `null`）表示不限范围；一旦显式传入 `ReadonlySet<string>`（哪怕为空集合 `new Set()`），检索、向量池、冷箱反查、精读与画像匹配全部严格按集合放行，空集合一律返回空结果而非退回全库。
6. **非破坏性与隐私零孤儿**：压缩永不删历史原话（只推进 `watermarkNodeId`）；但删会话、容量淘汰或回退删节点时，必须同步清理 `blocks`、`blockDetails`、`detail_fts`、`searchChunks`、`search_fts`、`vectorSlab` 与磁盘 `<detailsDir>/<sessionId>/` 物理文件。

---

## 2. 四层数据模型与双索引层

### 2.1 L0 · 会话内工作记忆（`src/memory.ts`、`src/memory-compactor.ts`）
- **存储表**：`memoryCheckpoints`（`id`, `sessionId`, `watermarkNodeId`, `memory` JSON, `trigger`, `beforeTokens`, `afterTokens`, `compactedCount`, `createdAt`, `updatedAt`）。
- **7 维结构 `WorkingMemory`**：`goal`、`constraints[]`、`verifiedFacts[]`、`exclusions[]`、`openQuestions[]`、`rollingSummary`、`pinnedNotes[]`。
- **关键机制**：
  - **置顶保护**：`pinnedNotes` 在后续自动/手动压缩中强制原样保留，模型不可改写或删除；
  - **分支安全**：`activeCheckpointForPath(session, upToId)` 仅采用 `watermarkNodeId` 落在当前活跃路径上的最新检查点，切分支互不污染；
  - **压缩后原话仍可按需下钻**：读侧允许传入 `allowCurrentSessionNodeIds`（水位线之前已移出上下文窗口的早期节点集合），让跨会话检索在必要时把当前会话被压缩掉的早期原话重新捞回来。

### 2.2 L1 · 跨会话长期用户画像（`src/user-profile.ts`）
- **存储表**：`userProfileFacts`（上限 `200` 条，超限时优先淘汰最旧的非置顶卡；`pinned=true` 永不自动覆盖或淘汰）。
- **6 类标签**：`preference`、`equipment`、`habit`、`constraint`、`identity`、`project`。
- **经控制变量实验确立的 4 条铁律**：
  1. 独立小表、独立检索，绝不混入聊天大池；
  2. 严禁经过 QA Cross-Encoder `0.20` 硬门控，改用独立 Int8 余弦阈值 `>= 0.50`（`pinned` 卡片无条件保送）；
  3. 后台防抖提炼时**仅喂 `role === 'user'` 发言**（省 ~93% 输入 Token），保留原文语种并要求单卡自包含，自动匹配回填精确 `sourceBlockId`；
  4. 命中动态非置顶画像卡后，顺 `(sourceSessionId, sourceBlockId)` 自动下钻 L2 原话补全上下文（`buildProfileSourceGroundings`），日常不点亮跨会话召回时也默认轻量生效（最多 2 会话 / 2,400 字）。
- **完整备份支持**：提供 `exportAllProfileFacts()` 与事务内同步的 `importProfileFacts(raw, validSessionIds)`（按 ID 与归一化文本双去重，悬空会话指针自动清零，事务提交后异步补向量）。

### 2.3 L2 · 确定性 `Session → Block(Q↔A)` 投影（`src/block-store.ts`）
- **存储表**：`blocks`（`id`, `sessionId`, `userNodeId`, `assistantNodeId`, `turnIndex`, `isActive`, `hasDetails`, `detailSummary`, `createdAt`, `updatedAt`）。
- **三阶段生命周期**：
  1. **待回复阶段 (`t0`)**：用户提问 `U` 落盘，暂成 pending Block（`blockId = U.id`）；此时若用户带了长文本附件，冷细节先挂在 `U.id` 上。
  2. **配对完成阶段 (`t1`)**：助手回复 `A` 落盘，Block 确定性升级为 `blockId = A.id`（`userNodeId = U.id, assistantNodeId = A.id`），`rebindPendingUserDetails` 与 `syncSessionBlocks` 自动把 `t0` 挂在 `U.id` 上的冷细节与 `searchChunks.blockId` 无缝重绑到 `A.id`。
  3. **重生成与分支切换**：同一提问 `U` 下重生成 `A1 / A2` 时，因为 `blockId = assistantNodeId`，两版回答天然各自成块永不碰撞；沿当前活跃分支赋予连续 `0-based turnIndex`，切分支时仅翻 `isActive` 与 `U` 的归属 `blockId`，绝不重算已有向量。
- **无损分页与全文核验**：`readBlockFull(blockId, { part, offset, limit, match, includeNeighbors })` 支持按精确字符偏移量翻页拼接 100% 完整原文，或传 `match`（支持 `|` 多词）执行 100% 全文行扫描与居中长行切片。

### 2.4 L3 · 外部冷细节仓库与 `detail_fts` 纯词法倒排（`src/block-store.ts`）
- **存储结构**：`blockDetails` 轻量元数据表 + 磁盘原子 JSON 文件 `<detailsDir>/<sessionId>/<detailId>.json`（`.tmp` + `rename` 原子落盘，单文件上限 `128,000` 字符，超长保留头 58% + 尾 35%）。
- **支持的 6 类细节**：`web_search`、`tool_call`、`mcp_tool`、`attachment`、`surface`、`reasoning`。
- **结构化渲染**：针对 `attachment`、`web_search`、`mcp_tool`/`tool_call`、`surface`、以及 Git 风格网页状态变迁载荷 `git_a11y_v2`（优先呈现 `[State Transitions Summary]` 与 `[Step Diffs]` `+NEW`/`~CHANGED`，再附 `[Base Snapshot]`）分别格式化为高密度可读文本。
- **强防错标注 + 无损核验**：`readBlockDetail(detailId, { focus, offset, limit, match })` 强制附带 `[历史外部细节快照 · YYYY-MM-DD · 非实时 | ...]` 标头，并明确标示「已完整展示，无截断」「展示 start-end/total（可用 offset 续读）」或「全文核验 100%（匹配 N 处）」，同时对超长单行（如压缩 JSON）围绕命中位置居中切片避免截断目标词。
- **纯 FTS5 冷箱倒排表 `detail_fts`**：
  - Schema：`(detail_id UNINDEXED, session_id UNINDEXED, block_id UNINDEXED, kind UNINDEXED, tool_name UNINDEXED, title_tok, delta_tok, body_tok)`，分词器 `unicode61 remove_diacritics 2`；
  - 写入优化：入库先做 $O(\log N)$ 主键判新（`isNew`），新记录跳过 `DELETE FROM detail_fts WHERE detail_id = ?` 的 UNINDEXED 全表扫，消除大库 $O(N^2)$ 写入退化；
  - 查询优化：用 `WeakSet` + 首次 $O(1)$ `SELECT 1 FROM detail_fts LIMIT 1` 替代全表 `count(*)`；单次 `bm25(detail_fts, ..., 2.5, 4.0, 1.0)`（状态变化 `delta_tok` 权重 **4.0×** > 标题 **2.5×** > 静态正文 **1.0×**）；在 SQLite 行阶段先按 `session_id` / `kind` 预过滤再读盘；
  - 精度纪律：先跑严格全词 AND（`matchMode='strict'`），仅当严格命中不足 3 条时谨慎补充宽松部分词（3+ 词查询至少命中 2 词，`relaxedCap ≤ 4`），文件兜底引擎镜像相同口径。

### 2.5 统一热索引层（`src/tokenizer.ts`、`src/embeddings.ts`、`src/vector-slab.ts`、`src/search-index.ts`）
- **分词器（`src/tokenizer.ts`）**：应用层零依赖 CJK Bigram + Unigram + ASCII 分词，送入 SQLite FTS5 `unicode61 remove_diacritics 2`（彻底规避 SQLite `trigram` 对 1–2 字中文 0 命中的缺陷）；两阶段 `1,600` token 分词保留长中文块尾，Markdown 标题/代码块感知分块并注入 `[会话标题 · YYYY-MM-DD · 章节]` 上下文前缀。
- **对称 Int8 标量量化向量池（`src/embeddings.ts`、`src/vector-slab.ts`）**：
  - L2 归一化 Float32 向量按 `maxAbs / 127` 量化为 `Int8Array + scale`，体积缩小 **75%**（1024 维 `4 KB → 1 KB`），10 万块常驻内存约 `130 MB`，61.5 万块约 `1,037 MB`；
  - 内存并行数组维护 `chunkIds / sessionIds / blockIds / kinds / roles / active / createdAts`，按 `dbRef + modelKey` 自动隔离，支持 `allowedSessionIds`、`allowCurrentSessionNodeIds`、`dateFromTs / dateToTs`、`role` 与 `maxPerSession` 的零锁扫描；
  - `embedTexts` 内置 4 路受控子批并发、错误联动快速取消（`groupCtl.abort()`）及 429/5xx 退避重试；后台 `runVectorBackfillPass({ drainAll: true })` 支持单批 128 块与 5 次瞬态错误恢复，并在异步返回后核验 `getDb() === targetDb` 防止跨库误写。
- **归档工作台隔离**：`syncSessionBranchActive` 与 `vectorSlab.setSessionActiveNodes` 仅刷新 `kind = 'message'` 与 `kind = 'memory'`，绝不把已归档工作台（`kind = 'surface', isActive = 0`）误翻回活跃状态。

---

## 3. 统一读侧编排管线与只读核验逃生口

全系统共用唯一编排入口 `orchestrateCrossSessionRecall(opts)`（`src/agentic-recall.ts`），按严格顺序执行：

### 3.1 L1 长期画像自动匹配
- 调用 `matchProfileFacts(query, { limit: 5, allowedSessionIds })`（置顶保送 + Int8 `>= 0.50`）。

### 3.2 L2/L3 跨会话召回（仅当 `opts.recall === true`）
- **路由分流**：`isComplexHistoryQuery(query)`（跨会话盘点、计数、比较、时间线、多跳）或 `forceAgentic` 直接走 **Stage 2 纯图书管理员**；常规问句走 **Stage 0 混合精排**。
- **Stage 0 混合精排（`src/rag-recall.ts`、`src/search.ts`）**：
  - FTS5（严格 AND 优先，0 命中降级按 `lexCoverage` 降权的宽松 OR）+ Int8 向量池 RRF 融合；
  - 同 `blockId` 多切片确定性去重并微加成（`+0.0015`/片，上限 3 片）；
  - 精排候选池（48 槽）按会话轮询多样化且每会话保底带 `role='user'`；
  - Cross-Encoder Reranker 门控（12s 超时降级 RRF）：首条锚点严守 `>= 0.20` 防假前提，首条过线后次级互补会话按 `>= 0.02` 放行；
  - 按 `blockId` + `turnIndex` 确定性还原完整 `Q↔A` 及同场邻块，超预算自动附带原件链接与截断提示；
  - 若 Stage 0 被 `0.20` 挡空但粗排呈现强语义/多会话分散/过去时间锚点信号（`shouldEscalateFromStage0`），自动升级执行**一次** Stage 2（透传 `maxRounds`）。
- **Stage 2 纯图书管理员（`src/agentic-recall.ts`）**：
  - 硬安全预算：默认最多 `4` 轮、`10` 次工具调用、`24s` 超时；
  - **4 把缩放工具**：
    1. `search_history(query, dateFrom?, dateTo?, role?, limit?)`：跨会话混合粗排 + 时间窗兜底列举；
    2. `search_details(query, kind?, limit?)`：直连 `detail_fts` 全库反查 Tier 3 冷快照（`delta 4×` 优先）；
    3. `read_session(sessionId, focus?)`：P1 命中轮+配对轮+尾 2 轮优先保真，附带 `[外部细节指针: detailId=...]`；
    4. `read_detail(detailId, focus?, offset?, limit?, match?)`：懒加载或 100% 核验冷箱原件（独立预留预算保底，不被长会话原文挤掉）；
  - **择优早停（抗同质化大库干扰）**：仅在第 2 轮起本轮为纯确认精读（`!roundHadSearch`）、已有成功精读（`successfulReadCount >= 1`）且前期锁定窄范围精确冷箱（`1 <= strictCount <= 3`）或显著拉开分差的 Top-1 会话（`sessLines <= 2` 需伴随 `strictHit || vecSim >= 0.60`，或明显领先第二会话）时提前收口；多候选高拥挤池保留第 3–4 轮继续深挖；
  - **严格区分拒答与故障**：`ag.noEvidence === true` → 直接静音空召回，绝不倒灌 Stage 0、绝不二次拉起 Agentic；`ag === null`（故障/超时）→ fail-open 回退 Stage 0。
- **L1 → L2 原话下钻**：若 L1 命中动态画像，顺 `sourceBlockId` 补齐原话（`recall=false` 轻量 `2 会话 / 2,400 字`，`recall=true` 放宽至 `4 会话 / 5,200 字`）。

### 3.3 下游主模型只读核验逃生口（`src/verify-tools.ts`）
当流前证据标注「局部截断」或需对冷箱做 100% 存在性证伪时，宿主可将 `MEMORY_VERIFY_TOOLS` 暴露给主模型，并通过 `executeMemoryVerifyTool(name, args, scope)` 执行：
- `memory_read_block(blockId, offset?, limit?, part?, match?, includeNeighbors?)`
- `memory_read_detail(detailId, offset?, limit?, focus?, match?)`
- `memory_list_session_blocks(sessionId)`
- `memory_search_details(query, kind?, limit?)`

安全与隔离契约：
- 严格只读，ID 受 `SAFE_ID_RE`（`^[A-Za-z0-9_-]{1,160}$`）校验，禁止路径穿越；
- 全量遵守 `MemoryVerifyScope`（`excludeSessionId`、`allowedSessionIds`、`allowCurrentSessionNodeIds`），`allowedSessionIds` 空集合 fail-closed；
- 流前召回通过 `exposeEscapeHatch` 控制是否在提示中暴露 `memory_read_*` 工具名（单轮无工具 Reader 传 `false` 仅保留原件坐标与防幻觉截断提示，不诱发模型输出假工具调用）。

---

## 4. 宿主接入边界与独立运行生命周期（`src/host.ts` vs `src/standalone.ts`）

- **宿主集成模式**：通过 `configureMemoryHost(host)` 注入回调闭包（`getDb`, `inTx`, `getDetailsDir`, `getConfig`, `getSession`, `listSessionHeads`, `exportSessions`, `pathOf`, `updateSession`, `onSessionChange`, `onSessionDrop`, `onSurfaceChange`, `loadSurfaces`, `recordUsage` 等），在同进程内共享 SQLite 连接与事务。
- **独立运行模式（`openStandaloneMemory`）**：内置零依赖 `node:sqlite` 建表/索引（含 `searchChunks_vecModel`、`blockDetails_sessionId`、`nodes_sessionId`、`memoryCheckpoints_sessionId` 等热点索引）与会话树管理器，具备完整生命周期保障：
  - **多实例同进程隔离**：`initSearchIndex()` 按 `WeakSet<MemoryHost>` 挂接写穿透钩子，`vectorSlab` 按 `dbRef + modelKey` 隔离，同进程顺序开关多个独立库互不串库、钩子不丢；
  - **嵌套事务毒药回滚**：内层 `db.transaction` 抛错即使被调用方捕获，最外层退出时仍强制 `ROLLBACK` 并抛错；
  - **强类型参数编码**：`whereSql` 按表列定义编码 `bool`/`json`/`blob` 参数，避免 `node:sqlite` 布尔绑定异常；
  - **原子写入与资源释放**：`addNode` 先提交 SQLite 事务再更新内存树（重复 ID 原地覆盖）；`openStandaloneMemory` 与 `mem.close()` 均自动清理后台向量与画像定时器并重置 `vectorSlab`；
  - **跨 LLM 供应商兼容**：仅当模型名匹配 `deepseek` 时附带 DeepSeek 专属 `thinking: { type: 'disabled' }` 参数，并对 `/chat/completions`、`/embeddings`、`/rerank` 做防重复后缀拼接，可直接对接 OpenAI / OpenRouter / vLLM / Ollama 等标准接口。
