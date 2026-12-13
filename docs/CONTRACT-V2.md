# `memory-manage` vNext 重构契约（CONTRACT-V2）

> 状态：**契约已定稿（v2.0 Locked）** — 所有架构边界、JSON 注入协议、4 张核心表结构与读写算法契约已全部锁定，编码实现严格服从本文档。
> 本文档只记录架构不变式、对外协议与数据库契约；具体实现严格服从本契约。

---

## 1. 架构边界与总原则（已锁定）

1. **全局底色归宿主 Rules**：极少数始终生效的全局规则（身份、回答风格、绝对红线）由宿主 System Prompt / Rules 注入，不在记忆引擎职责范围内。彻底移除 L1 个人简历库（`userProfileFacts`）与 `coreDigest`。
2. **零前置 Librarian、零异步 `tips` 裁判**：
   - 热路径（前置自动注入）为纯算法确定性检索（`<200ms`，0 LLM 调用）；
   - 深路径由主模型直接调用统一只读工具按需翻查，不设中间代理角色。
3. **唯一原文真相（Single Source of Truth）**：
   - 对话原文仅存 `nodes` 表，`blocks` 只存 `Q↔A` 结构投影；
   - 重外部附件（工具输出、上传文件、搜索来源、工作台快照等）物理隔离落盘为冷文件，不进对话向量池；
   - 所有检索通道（原文、触发场景、实体/时间线）最终全部收敛为 `blockId`，只向主模型交付一手原话与确定性结构关系，**绝不把内部检索实现细节（如触发句、召回通道名）泄露进模型上下文**。
4. **窗口内按轮附着 & 零重复注入**：
   - 本轮新注入的记忆附着在当轮 `userNode` 上（不塞头部 `system`，保住前缀 KV Cache，不污染 `userNode.content` 原文与检索索引）；
   - 每次召回前，纯函数扫描当前活跃分支 `[watermarkNodeId 之后 .. parentId]` 已注入的 `blockId` 集合，只注入**差集**；
   - 差集为空时本轮零注入（0 token）；L0 压缩推进 `watermarkNodeId` 后旧轮次自然滑出窗口，允许按需重新注入；切分支天然隔离、重启不丢状态。

---

## 2. 结构化 JSON 注入契约（已锁定）

### 2.1 外层信封

本轮差集非空时，紧凑序列化（无多余缩进换行）后置于当轮 `user` 消息正文之前：

```text
[MEMORY_CONTEXT]
{"fetch":{...},"blocks":[...]}
[/MEMORY_CONTEXT]

<当前用户提问原文>
```

差集为空时，不输出任何 `[MEMORY_CONTEXT]` 包装与占位文本。

### 2.2 TypeScript 协议定义

```ts
export type BlockTruncatedPart = false | 'q' | 'a' | 'qa';

export type AttachmentKind =
  | 'tool_output'
  | 'mcp_output'
  | 'web_search'
  | 'file'
  | 'surface';

export interface InjectedAttachmentRef {
  attachmentId: string;
  kind: AttachmentKind;
  title: string;
}

export interface InjectedMemoryBlock {
  blockId: string;
  date: string;                  // YYYY-MM-DD（对话记录日期）
  status: string;                // 'active' | `superseded_by:${string}`
  q: string;                     // 提问原文（或截断预览）
  a: string;                     // 回答原文（或截断预览）
  truncated: BlockTruncatedPart; // false | 'q' | 'a' | 'qa'
  attachments: InjectedAttachmentRef[];
}

export interface TurnMemoryContextPayload {
  fetch: {
    truncatedBlock: 'memory_read_block(blockId)';
    attachment: 'memory_read_attachment(attachmentId)';
  };
  blocks: InjectedMemoryBlock[]; // 严格按时间从旧到新排布；每个元素固定同构 7 个字段
}
```

### 2.3 注入约束与样例

- **严格同构**：`blocks` 数组中每一个元素必须包含完全相同的 7 个字段（`blockId` / `date` / `status` / `q` / `a` / `truncated` / `attachments`），绝不使用多态字段（如一会儿 `summary` 一会儿 `q/a`）。
- **超预算/旧块折叠方式**：保持完全相同的 7 个字段，截短 `q` / `a` 文本并将 `truncated` 标为 `"qa"`（或对应被截断侧）。
- **截断与附件的读取入口完全显式且命名对齐**：
  - `truncated !== false` → 调 `memory_read_block(blockId)` 读取 SQLite `nodes` 中的完整 Q/A 原文；
  - `attachments` 非空 → 调 `memory_read_attachment(attachmentId)` 读取磁盘冷文件原文。
- **零检索内部泄漏**：`triggerQuery`、命中的检索通道（trigger/entity/content）等仅可出现在宿主调试事件/日志中，严禁进入 `TurnMemoryContextPayload`。

样例（格式化展示；实际注入为紧凑单行 JSON）：

```json
{
  "fetch": {
    "truncatedBlock": "memory_read_block(blockId)",
    "attachment": "memory_read_attachment(attachmentId)"
  },
  "blocks": [
    {
      "blockId": "blk_840",
      "date": "2026-11-28",
      "status": "superseded_by:blk_a102",
      "q": "先把服务跑在本地内网 127.0.0.1:3000...",
      "a": "已通过 127.0.0.1:3000 暴露，暂未接入域名...",
      "truncated": "qa",
      "attachments": []
    },
    {
      "blockId": "blk_a102",
      "date": "2026-12-01",
      "status": "active",
      "q": "gateway-prod 接 example.com 的 nginx 怎么配？",
      "a": "宿主 nginx 443 反代 127.0.0.1:3000，容器不改 0.0.0.0；SSE 路由必须配 proxy_buffering off。",
      "truncated": false,
      "attachments": []
    },
    {
      "blockId": "blk_b204",
      "date": "2026-12-05",
      "status": "active",
      "q": "排查今天 nginx 502 日志",
      "a": "定位到上游容器重启期间 keepalive 超时，已调大 proxy_read_timeout...",
      "truncated": "a",
      "attachments": [
        {
          "attachmentId": "att-771",
          "kind": "tool_output",
          "title": "nginx error.log 原始输出 (6.4KB)"
        }
      ]
    }
  ]
}
```

### 2.4 主模型统一只读工具集（5 个）

| 工具名 | 核心参数 | 说明 |
| :--- | :--- | :--- |
| `memory_search` | `query, entity?, dateFrom?, dateTo?, includeSuperseded?` | 统一三路确定性检索（原文 + 触发场景 + 实体） |
| `memory_timeline` | `dateFrom?, dateTo?, sessionId?, entity?, order?, limit?` | 按时间正序浏览历史目录与版本链 |
| `memory_read_block` | `blockId, part?, offset?, limit?, match?, includeNeighbors?` | 无损读取完整 QA（`part`: `all \| user \| assistant \| reasoning`） |
| `memory_search_attachments` | `query, kind?, limit?` | 关键词反查全部外部附件冷文件 |
| `memory_read_attachment` | `attachmentId, offset?, limit?, focus?, match?` | 无损读取附件冷文件原文 |

---

## 3. SQLite 存储表契约（已锁定：4 张核心表 · 28 列）

> 宿主既有的 `sessions`、`nodes`（对话原文唯一真相）、`memoryCheckpoints`（L0 会话内压缩水位线）与 `meta`（存当前活跃 `vecModel` 等键值）保持不变；以下为记忆引擎自身维护的全部 **4 张表 + 2 张 FTS5 虚表**。旧表 `userProfileFacts` 与 `feedbackTraces` 正式废弃。

### 3.1 `blocks`（8 列）—— QA 块真相骨架

不复制对话正文（原文只存 `nodes`），只管 Q↔A 配对、分支态、覆盖链与异步提取队列状态：

```sql
CREATE TABLE blocks (
  id              TEXT PRIMARY KEY,     -- 配对后 = assistantNodeId；待回复暂用 userNodeId
  sessionId       TEXT NOT NULL,
  userNodeId      TEXT,                 -- 指向 nodes 中的 Q 原文
  assistantNodeId TEXT,                 -- 指向 nodes 中的 A 原文（NULL 表示待回复）
  isActive        INTEGER NOT NULL,     -- 1=在当前活跃路径，0=非活跃旧分支
  supersededBy    TEXT,                 -- 被哪条新 block.id 覆盖（NULL=当前有效）
  indexed         INTEGER NOT NULL DEFAULT 0, -- 0=待异步提取，1=已完成，2=跳过（寒暄等）
  createdAt       INTEGER NOT NULL      -- 提问时间（时间线唯一基准）
);
CREATE INDEX idx_blocks_session_active ON blocks (sessionId, isActive, createdAt);
CREATE INDEX idx_blocks_extract_queue  ON blocks (indexed, isActive, createdAt);
```

### 3.2 `memoryIndex`（8 列 + `memory_fts`）—— 三合一唯一检索索引表

将原文切片（`content`）、未来提问触发场景（`trigger`）、实体倒排（`entity`）收束进同一张派生索引表，查询时按 `kind` 隔离召回；删块/切分支只需联动这一张表：

```sql
CREATE TABLE memoryIndex (
  id        TEXT PRIMARY KEY,
  blockId   TEXT NOT NULL,              -- 指向 blocks.id
  sessionId TEXT NOT NULL,              -- 作用域隔离
  kind      TEXT NOT NULL,              -- 'content' | 'trigger' | 'entity'
  text      TEXT NOT NULL,              -- 原文片 / 未来提问场景 / 归一化实体名
  isActive  INTEGER NOT NULL,           -- 1=可检索（跟随 block.isActive；trigger 额外要求未 superseded）
  vec       BLOB,                       -- [前4字节 float32 scale + Int8[]]，仅 content/trigger 有，entity 为 NULL
  createdAt INTEGER NOT NULL            -- 冗余 block.createdAt，支持 entity 覆盖索引按时间直扫
);
CREATE INDEX idx_memoryIndex_entity ON memoryIndex (kind, text, isActive, createdAt DESC);
CREATE INDEX idx_memoryIndex_block  ON memoryIndex (blockId);
```

- `memory_fts`（FTS5）：仅索引 `kind IN ('content', 'trigger')` 的分词，`entity` 不进 FTS5 直接走 B-tree 复合索引；
- 内存 Int8 向量池按 `kind` 物理分板（`contentSlab` 与 `triggerSlab`），严禁将短 `trigger` 与长 `content` 混排；
- 当前活跃 Embedding 模型名记录于 `meta(key='vec_model')`，切换模型时清空 `vec = NULL` 由后台队列平滑重填。

### 3.3 `blockAttachments`（8 列 + `attachment_fts`）—— 冷附件指针

```sql
CREATE TABLE blockAttachments (
  id        TEXT PRIMARY KEY,           -- att-<16hex> 或确定性 ID
  sessionId TEXT NOT NULL,
  blockId   TEXT NOT NULL,              -- 归属的 blocks.id（回答落盘升级时随 block 原子重绑）
  kind      TEXT NOT NULL,              -- 'tool_output' | 'mcp_output' | 'web_search' | 'file' | 'surface'
  title     TEXT NOT NULL,              -- 简短标题（含工具/文件名，注入 JSON 直接展示）
  filePath  TEXT NOT NULL,              -- 磁盘相对路径 <sessionId>/<id>.json（原子写盘，上限 128KB）
  bytes     INTEGER NOT NULL,
  createdAt INTEGER NOT NULL
);
CREATE INDEX idx_blockAttachments_block ON blockAttachments (blockId);
```

- 配套 `attachment_fts`（FTS5）做纯词法反查，绝不进对话向量池；
- 兼容迁移：首次打开既有老库检测到 `blockDetails` 时自动无损迁移至 `blockAttachments`。

### 3.4 `turnRecalls`（4 列）—— 窗口注入台账

```sql
CREATE TABLE turnRecalls (
  userNodeId   TEXT PRIMARY KEY,        -- 发起该轮提问的 user 节点 ID
  sessionId    TEXT NOT NULL,           -- 删会话级联清理用
  blockIdsJson TEXT NOT NULL,           -- 本轮新注入的 blockId[]（供窗口去重）
  payloadJson  TEXT NOT NULL            -- 本轮落盘的紧凑 TurnMemoryContextPayload（回放保 KV Cache）
);
CREATE INDEX idx_turnRecalls_session ON turnRecalls (sessionId);
```

### 3.5 窗口上下文生命周期与 `visibleBlockIds` 统一隔离（已锁定）

每轮准备发问（父节点 = `parentId`）时，仅跑一条纯函数：取当前分支路径 `root → parentId` 上有效压缩检查点 `activeCheckpointForPath` 之后的活跃窗口 `activeWindowNodes`，由此统一算出当前窗口内模型已经可见的全部块：

```ts
const visibleBlockIds = new Set<string>([
  ...activeWindowOwnBlockIds,      // ① 本会话当前活跃窗口内自己的 Q-A 块（防重复回声）
  ...activeWindowRecalledBlockIds, // ② 窗口内 turnRecalls 已注入过的历史块（防未压缩前重复注入）
]);
```

所有检索通道统一排除 `visibleBlockIds`，自动覆盖全部场景且零特殊状态标记：
- **正常多轮**：按窗口路径累积 `turnRecalls`，历史轮原样回放保住前缀 KV Cache，本轮只注差集，差集为空则零注入不写行；
- **切分支 / 编辑第 k 轮重发（开叉新节点 `u_k'`）**：路径不含旧分支节点，旧分支台账不删除也不串台；若宿主原地修改 `u_k`，则先删 `turnRecalls(u_k)` 再重检；
- **重生成回答（同 `u_k` 生成 `a_k'`）**：默认直接复用 `turnRecalls(u_k)`；
- **L0 压缩**：水位线推进后旧轮次自动滑出 `activeWindowNodes`（无需删老行，防切回压缩前分支），`visibleBlockIds` 自动清空，同时水位线前本会话早期块重新开放召回；
- **新开会话**：活跃窗口为空，`visibleBlockIds = {}`；
- **回滚 / 删除节点或会话**：单事务级联删 `turnRecalls`、`blocks`、`memoryIndex`、`blockAttachments` + 磁盘文件，并自动回滚恢复被删除块曾覆盖的旧块（`supersededBy = NULL` 及重新激活其 `trigger`）。

---

## 4. 写入与读取算法契约（已锁定）

### 4.1 写入链路（严格两阶段：同步热写 + 异步提取队列）

#### 阶段 1 · 同步热写（与对话落盘同事务，0 LLM，`<5ms`）
1. **提问落盘（Q）**：写入 `blocks(id = userNodeId, assistantNodeId = NULL, isActive = 1, indexed = 0)`；若有上传附件，落盘 `blockAttachments` + `attachment_fts`；若有本轮新增召回，落盘 `turnRecalls`。
2. **回答落盘（A）**：单事务原子升级 `blocks.id: userNodeId → assistantNodeId`，同步重绑该轮 `blockAttachments.blockId` 与 `attachment_fts.block_id`，落盘工具/搜索附件；将 Q/A 正文按 ~560 字语义切片写入 `memoryIndex(kind='content', vec=NULL)` 与 `memory_fts`；保持 `blocks.indexed = 0`。
3. **后台向量回填**：异步限流调用 Embedding 接口，补齐 `memoryIndex WHERE kind IN ('content','trigger') AND vec IS NULL` 的 Int8 向量（前 4 字节 float32 `scale` + `Int8[]`）并同步进内存分板（`contentSlab` / `triggerSlab`）。

#### 阶段 2 · 异步结构提取（消费 `blocks WHERE indexed = 0 AND isActive = 1 AND assistantNodeId IS NOT NULL`）
1. **零成本门禁**：纯寒暄、极短确认（有效内容不足）直接标 `indexed = 2`（跳过），0 LLM 费用。
2. **单次轻量提取**：仅输入当前单条 Block 的 Q↔A（不塞历史全库），一次输出 `{ entities[], triggers[] }`：
   - **`entities` 写入规则**：只收强区分度专名（项目名、型号、工具/服务名、人名、地名、具体物品）；过滤长度 `< 2` 与内置泛词黑名单；归一化后写入 `memoryIndex(kind='entity', vec=NULL)`，单块上限 **6 个**；显著别名直接多行指向同一 `blockId`。
   - **`triggers` 准入规则**：仅对同时满足「跨会话长期有效」与「未来提问词与原文词可能不重合」的 Block（个人偏好/硬约束、自有设备/环境配置、踩坑排错经验、长期决策）生成 **1~3 条**未来提问场景句（每条 `8–48` 字）；普通科普/一次性问答/局部指令返回 `[]`。
3. **`trigger` 向量化与冲突覆盖闭环**：
   - 将新生成的 `trigger` 算成 Int8 向量后，先在内存 `triggerSlab` 全扫当前活跃触发器：
     - 最高余弦 **`< 0.72`**（未撞车）→ 直接写入 `memoryIndex(kind='trigger')` + `memory_fts` + `triggerSlab`，**0 额外 LLM 调用**；
     - 最高余弦 **`≥ 0.72`**（撞车）→ 捞出命中的 Top 1~3 个旧 Block 做一次极简三选一裁决：
       - `supersede`（新推翻旧）：单事务更新旧块 `blocks.supersededBy = newBlockId`，旧块所有 `trigger` 置 `isActive = 0` 并从 `triggerSlab` 移除，新 `trigger` 入库；
       - `coexist`（互补信息）：共存；
       - `duplicate`（事实完全重复）：不重复写入 `trigger`。
4. 完成后更新 `blocks.indexed = 1`。

#### 一致性与级联变更铁律
- **切分支 / 重生成**：按当前活跃路径原子翻转 `blocks.isActive` 与 `memoryIndex.isActive`（注：`trigger` 仅在 `block.isActive = 1 AND block.supersededBy IS NULL` 时有效），零向量重算。
- **回滚 / 删除节点**：单事务级联删 `blocks`、`memoryIndex`、`blockAttachments` + `attachment_fts` + 磁盘冷文件、`turnRecalls`；对曾被删除块覆盖的旧块（`WHERE supersededBy IN (deletedBlockIds)`）自动回滚 `supersededBy = NULL` 并重新激活其 `trigger`。
- **删除会话**：按 `sessionId` 单事务全清上述全部表 + 删除磁盘目录 + 内存向量板 `swap-remove`。

---

### 4.2 读取链路（纯算法三路并行 · 0 LLM · `<200ms`）

收到新问题 `Q` 后，先计算 `visibleBlockIds`（当前活跃窗口本会话块 ∪ `turnRecalls` 已注入块），对 `Q` 计算 **1 次分词 + 1 次 `queryVec`**，三路并行检索（统一过滤 `isActive = 1` 且 `blockId NOT IN visibleBlockIds`）：

#### 路 1 · `trigger` 路（未来提问场景 · Query-to-Query）
- 扫独立内存板 `triggerSlab`（Int8 余弦）+ `memory_fts(kind='trigger')`（BM25 词法辅助/无向量兜底）；
- **聚合到 Block**：严格取纯 **`max(score)`**（一个 Block 的多条触发句对应不同正交场景，不取平均、不累加）；
- **门控（严禁送入 QA Reranker）**：
  - 有向量：余弦 `≥ 0.62`（若同时命中 `trigger` 词法实词可放宽至 `≥ 0.56`，具体阈值由离线偏好集校准）；
  - 无向量纯 FTS 兜底：`lexCoverage ≥ 0.45` 且至少 2 个实词命中；
  - 最多放行 **Top 3 个 `blockId`**；
- **内部用完即弃**：只交出 `[{ blockId, triggerScore }]`，绝不将 `trigger` 文本注入主模型上下文。

#### 路 2 · `content` 路（原文混合检索 + 双侧锚点 Rerank）
- 双路粗排：`memory_fts(kind='content')` BM25 Top-48 + `contentSlab` Int8 余弦 Top-48 → RRF（`k = 60`）融合；
- **Chunk → Block 粗排归并（MaxP + 衰减加成，绝不拉平均）**：
  - 仅聚合进入候选池的命中切片，设同一 `blockId` 命中切片分从高到低为 $s_1 \ge s_2 \ge s_3$：
    $$
    \text{BlockScore} = s_1 + 0.15 \cdot s_2 + 0.02 \cdot s_3
    $$
  - 记录得分最高的主切片文本供后续居中截断使用；
- **Block 级精排（Cross-Encoder Rerank）**：
  - 取粗排 Top 32~48 个 `blockId`，组装 Block 级双侧文档（≤750 字：短块送完整 Q↔A，长块送 `[Q 锚点] + [最高分命中切片]`）送 Reranker 得 Block 级最终相关性分；
  - 过 `rerankFloor` + `relativeDropRatio` 门控产出 `[{ blockId, rerankScore, hitSnippet }]`。

#### 路 3 · `entity` + 时间窗路（确定性跨会话盘点）
- 本地缓存已知 `entity` 词表扫描 `Q`；命中实体过 **IDF 高频熔断**（覆盖 `> 30%` 历史会话的高频泛词跳过）；
- 走复合覆盖索引 `idx_memoryIndex_entity` 直扫该实体活跃 `blockId`（按 `createdAt DESC`，配合 Per-Session Cap 每会话最多占 2 块）；
- 若 `parseTemporalWindow(Q)` 解析出明确时间窗，作为时间过滤或原生时间线补召回。

---

### 4.3 三路汇合、预算分配、截断与渲染

1. **版本过滤**：默认过滤 `blocks.supersededBy !== null` 的旧块；仅当 `Q` 明确包含演变/历史意图（如「以前/最初/为什么改/历史演变」）时放开并在 JSON 中标 `status: "superseded_by:<newBlockId>"`。
2. **确定性优先级配额**（默认上限：单轮增量最多 `8` 块、总正文 `≤ 8,000` 字，可配置）：
   - **第 1 顺位 · `trigger` 路命中块**（最多 3 块）：优先保障名额与高保真正文预算，防隐式约束被长历史挤掉；
   - **第 2 顺位 · `content` 路精排高分块**：按 Rerank 分从高到低分配主力正文预算；
   - **第 3 顺位 · `entity` 路跨会话补充块**：吃剩余预算；命中较多时最新/最相关块展开，其余块截短 `q/a` 并标 `truncated: "qa"`（保持完全同构 7 字段且盘点不漏项）。
3. **单块截断策略**：
   - 有 `hitSnippet`（`content` 路）：围绕命中片段居中截取（前 40% + 后 60%）；
   - 无 `hitSnippet`（`trigger` / `entity` 路）：保留头尾（前 55% + 后 45%），避免砍掉末尾结论；
   - 精确标注 `truncated: false | 'q' | 'a' | 'qa'`。
4. **最终组装与落账**：
   - 全部入选块统一按 `block.createdAt` 升序（旧 → 新）排列；
   - 批量查 `blockAttachments WHERE blockId IN (...)` 填入各块的 `attachments[]`；
   - 序列化为紧凑单行 `TurnMemoryContextPayload`，写入 `turnRecalls`，置于当轮 `user` 消息正文前；若差集为空则零注入、不写 `turnRecalls`。

---

## 5. 演进与落地顺序

1. **阶段 1（核心引擎重构 · `packages/memory-manage`）**：
   - 落地 4 表 Schema（含老库无损迁移）与统一写穿透层；
   - 实现 `memoryIndex`（`contentSlab` / `triggerSlab` / `entity` B-tree）与两阶段异步提取队列（含 `trigger` 向量撞车覆写闭环）；
   - 实现纯算法三路召回 `recall.ts`、`TurnMemoryContextPayload` 同构 JSON 渲染、`turnRecalls` + `visibleBlockIds` 去重、以及 5 个统一主模型只读工具；
   - 移除 `agentic-recall.ts`、`librarian-tools.ts`、`user-profile.ts`、`feedback-learner.ts`；补全离线单元测试覆盖全部写入/分支/压缩/回滚/三路召回不变式。
2. **阶段 2（宿主统一接入 · Workbot & Hermes 插件）**：
   - 接入 `turnRecalls` 窗口按轮附着回放（修复前缀 KV Cache）与 `visibleBlockIds` 隔离；
   - 统一暴露 5 个主模型只读记忆工具（深度模式 Hermes 插件 + 快速模式轻量只读工具循环）。
