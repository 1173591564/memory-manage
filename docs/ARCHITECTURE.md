# 架构设计规范 · `memory-manage (mvp-3)`

> 本文档描述 `mvp-3` 四层长期记忆引擎的数据模型、核心不变式、读写管道以及宿主依赖反转契约，所有细节均直接对应 `src/` 真实实现。

---

## 1. 核心设计不变式（Invariants）

1. **零第三方运行时依赖**：仅使用 Node.js 22+ 标准库（`node:sqlite`、`node:crypto`、`node:fs`、`node:path`）与标准 `fetch`，不依赖外部向量数据库进程、原生 C++ 插件或 WASM 分词器。
2. **唯一原文真相（Single Source of Truth）**：对话原话只存在 `nodes` 表；`blocks` 只存轻量结构投影（零正文冗余），`searchChunks` 只存可重建的检索切片，`blockDetails` 仅存磁盘 JSON 元数据指针。
3. **重外部细节物理隔离**：网页抓取、120K 文本附件、工作台 JSON、MCP/Shell/Browser 工具原始返回**绝不进入**会话内存树、**绝不进入** `searchChunks` 向量池，统一原子落盘到 `<detailsDir>/<sessionId>/<detailId>.json`，索引层仅留 1 条 `≤ 320` 字的 `detail_meta` 回执切片。
4. **纯图书管理员 vs 唯一思考者**：流前 Agentic 子代理只负责检索、阅读、打开冷细节并输出结构化 JSON 选单（`selected` / `noEvidence`），绝不写二手散文总结塞给主模型，绝不替主模型做加减计算或下最终结论。
5. **非破坏性与隐私零孤儿**：压缩永不删历史原话（只推进 `watermarkNodeId`）；但删会话、容量淘汰或回退删节点时，必须同步清理 `blocks`、`blockDetails`、`searchChunks`、FTS5、`vectorSlab` 与磁盘 `<detailsDir>/<sessionId>/` 物理文件。

---

## 2. 四层数据模型与统一索引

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

### 2.4 L3 · 外部冷细节仓库（`src/block-store.ts`）
- **存储结构**：`blockDetails` 轻量元数据表 + 磁盘原子 JSON 文件 `<detailsDir>/<sessionId>/<detailId>.json`（`.tmp` + `rename` 原子落盘，单文件上限 `128,000` 字符，超长保留头 58% + 尾 35%）。
- **支持的 6 类细节**：`web_search`、`tool_call`、`mcp_tool`、`attachment`、`surface`、`reasoning`。
- **强防错标注**：`readBlockDetail(detailId, { focus, maxChars })` 懒加载并围绕 `focus` 关键词居中截取，强行附带非实时快照标头：
  ```
  [历史外部细节快照 · YYYY-MM-DD · 非实时 | detailId=... | toolName | title]
  ```
  防止主模型把历史工具快照误当成当前实时状态。

### 2.5 统一检索索引层（`src/tokenizer.ts`、`src/embeddings.ts`、`src/vector-slab.ts`、`src/search-index.ts`）
- **分词器（`src/tokenizer.ts`）**：应用层零依赖 CJK Bigram + Unigram + ASCII 分词，送入 SQLite FTS5 `unicode61 remove_diacritics 2`（彻底规避 SQLite `trigram` 对 1–2 字中文 0 命中的缺陷）；两阶段 `1,600` token 分词保留长中文块尾，Markdown 标题/代码块感知分块并注入 `[会话标题 · YYYY-MM-DD · 章节]` 上下文前缀。
- **对称 Int8 标量量化向量池（`src/embeddings.ts`、`src/vector-slab.ts`）**：
  - L2 归一化 Float32 向量按 `maxAbs / 127` 量化为 `Int8Array + scale`，体积缩小 **75%**（1024 维 `4 KB → 1 KB`），10 万块常驻内存约 `130 MB`，61.5 万块约 `1,037 MB`；
  - 内存并行数组维护 `chunkIds / sessionIds / blockIds / kinds / roles / active / createdAts`，支持 `allowedSessionIds`、`allowCurrentSessionNodeIds`、`dateFromTs / dateToTs`、`role` 与 `maxPerSession` 的零锁并发扫描；
  - 保留 `contentHash` 与嵌入输入不变，切换分支或升级表结构仅翻 `isActive` / 贴 `blockId`，**零向量失效、零重算费用**。
- **归档工作台隔离**：`syncSessionBranchActive` 与 `vectorSlab.setSessionActiveNodes` 仅刷新 `kind = 'message'` 与 `kind = 'memory'`，绝不把已归档工作台（`kind = 'surface', isActive = 0`）误翻回活跃状态。

---

## 3. 统一读侧编排管线（`src/agentic-recall.ts`、`src/rag-recall.ts`、`src/search.ts`）

全系统共用唯一编排入口 `orchestrateCrossSessionRecall(opts)`，按严格顺序执行：

1. **L1 长期画像自动匹配**：`matchProfileFacts(query, { limit: 5, allowedSessionIds })`（置顶保送 + Int8 `>= 0.50`）。
2. **L2 跨会话召回（仅当 `opts.recall === true`）**：
   - **路由分流**：`isComplexHistoryQuery(query)`（跨会话盘点、计数、比较、时间线、多跳）或 `forceAgentic` 直接走 **Stage 2 纯图书管理员**；常规问句走 **Stage 0 混合精排**。
   - **Stage 0 混合精排（`src/rag-recall.ts`、`src/search.ts`）**：
     - FTS5（严格 AND 优先，0 命中降级按 `lexCoverage` 降权的宽松 OR）+ Int8 向量池 RRF 融合；
     - 同 `blockId` 多切片确定性去重并小幅信号叠加（`+0.0015`/片，上限 3 片）；
     - 精排候选池（48 槽）按会话轮询多样化且每会话保底带 `role='user'`；
     - Cross-Encoder Reranker 门控：首条锚点严守 `>= 0.20` 防假前提，首条过线后次级互补会话按 `>= 0.02` 放行；
     - 按 `blockId` + `turnIndex` 确定性还原完整 `Q↔A` 及同场邻块（彻底废弃 `idx±1` 下标猜测）；
     - 若 Stage 0 被 `0.20` 挡空但粗排呈现强语义/多会话分散/过去时间锚点信号（`shouldEscalateFromStage0`），自动升级执行**一次** Stage 2。
   - **Stage 2 纯图书管理员（`src/agentic-recall.ts`）**：
     - 硬安全预算：最多 `4` 轮、`10` 次工具调用、`24s` 超时；
     - 3 把缩放镜：`search_history(query, dateFrom?, dateTo?, role?, limit?)` → `read_session(sessionId, focus?)`（P1 命中轮+配对轮+尾 2 轮优先保真，附带 `[外部细节指针: detailId=...]`）→ `read_detail(detailId, focus?)`（独立预留预算保底，不被长会话原文挤掉）；
     - 严格区分 **明确拒答（`ag.noEvidence === true` → 直接静音空召回，绝不回退 Stage 0、绝不二次拉起 Agentic）** 与 **故障/超时降级（`ag === null` → fail-open 回退 Stage 0）**。
3. **L1 → L2 原话下钻**：若 L1 命中动态画像，顺 `sourceBlockId` 补齐原话（`recall=false` 轻量 `2 会话 / 2,400 字`，`recall=true` 放宽至 `4 会话 / 5,200 字`）。

---

## 4. 宿主接入边界（`src/host.ts` vs `src/standalone.ts`）

- **宿主集成模式（如 Workbot）**：通过 `configureMemoryHost(host)` 注入回调闭包（`getDb`, `inTx`, `getDetailsDir`, `getConfig`, `getSession`, `listSessionHeads`, `exportSessions`, `pathOf`, `onSessionChange`, `onSessionDrop`, `onSurfaceChange`, `loadSurfaces`, `recordUsage` 等），在同进程内共享 SQLite 连接与事务。
- **独立运行模式（`openStandaloneMemory`）**：内置零依赖 `node:sqlite` 建表与会话树管理器，3 行代码即可启动完整 4 层引擎，用于独立单测、CLI、MCP Server 与 LongMemEval v1/v2 评测实验。
