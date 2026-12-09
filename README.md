# memory-manage (`mvp-3`)

> **面向 LLM Agent 的零运行时依赖四层长期记忆引擎**
> Zero-runtime-dependency 4-tier long-term memory engine for LLM agents — built on Node.js 22+ native `node:sqlite` (FTS5) + contiguous Int8 vector slab + optional Cross-Encoder Reranker + deterministic `Session → Block(Q↔A)` zoom + external cold detail archive with pure-FTS5 `detail_fts` + Pure Librarian sub-agent + Read-Only Verify Escape-Hatch.

**分支说明（Repository Branches）**
- `mvp-3` (**默认分支 / 当前主线**)：零运行时依赖 TypeScript 四层记忆引擎（L0 工作记忆 / L1 独立用户画像 / L2 确定性 `Q↔A` Block / L3 外部冷细节储藏室 + `detail_fts` 纯词法倒排 + 只读核验逃生口），支持脱离宿主独立运行（Node 22+ `openStandaloneMemory`）或通过 `configureMemoryHost` 嵌入宿主应用。
- `mvp-2`：早期 TypeScript `tasklog/`（面向 Coding Agent 的事件日志与 MCP 探索版，完整保留）。
- `mvp-1`：早期 Python `hybrid_memory` 原型（完整保留）。

---

## 为什么做这套架构？（核心工程原则）

在真实长期使用的 Agent 对话与多步操作轨迹里，传统 RAG 往往死在 5 个坑上：
1. **工具 / MCP / DOM 原始返回污染向量库**：一次数据库查询或网页无障碍树吐出几万字 JSON/HTML，直接硬切进向量库会彻底淹没核心语义；
2. **固定字数硬切分 + 启发式拼邻块**：命中提问丢了回答、命中重生成旧分支、切完块找不到完整一轮上下文；
3. **跨会话偏好被 QA 精排误杀**：控制变量实验证实，对开放推荐问句走 Cross-Encoder QA `0.20` 门控会把偏好召回放行率从 `63.3%` 压死到 `13.3%`；
4. **检索子代理替主模型写结论导致“锚定幻觉”**：弱模型写二手总结塞给强主模型，容易带偏计数、时间线或假前提拒答；
5. **流前召回截断后无法证伪假前提**：局部片段看不到长页面/附件的剩余部分，模型要么瞎猜要么不敢判“不存在”。

`memory-manage` (`mvp-3`) 用 **「4 个抽屉 + 2 张分工索引 + 纯图书管理员 + 只读核验逃生口」** 解决这 5 个问题：

```mermaid
flowchart LR
  subgraph Storage["4 个分工明确的记忆抽屉"]
    L0["L0 临时便签 · 工作记忆<br/>memoryCheckpoints<br/>分支安全 / 置顶指令永不篡改"]
    L1["L1 个人档案卡 · 长期画像<br/>userProfileFacts (≤200条)<br/>独立小表 / sourceBlockId 精确指针"]
    L2["L2 聊天原话本 + Block(Q↔A)<br/>sessions + nodes + blocks<br/>唯一原文真相 / 重生成 A1·A2 独立"]
    L3["L3 外部大件储藏室 · 冷细节<br/>blockDetails + details/sid/*.json<br/>MCP / 联网 / 附件 / A11y / 工作台物理隔离"]
  end

  subgraph Index["2 张分工索引（绝不互相污染）"]
    IDX["searchChunks 总目录<br/>SQLite FTS5 + Int8 常驻向量池<br/>每片贴 (blockId, turnIndex, sliceType)<br/>旧分支/归档只翻 isActive 零重算"]
    DFTS["detail_fts 冷箱倒排<br/>纯 SQLite FTS5 · 零向量池污染<br/>delta 4× / title 2.5× / body 1×"]
  end

  L0 --> IDX
  L2 --> IDX
  L3 -. "仅落 ≤320 字短回执" .-> IDX
  L3 --> DFTS
```

---

## 读写双侧一图看懂

### 写侧（Write Path · 写穿透自动分流，零阻塞主回复）

```mermaid
flowchart TD
  U["用户提问(U) + 模型回答(A) 落入原话树"] --> A["线 A · 核心正文 → 进总目录"]
  U --> B["线 B · 外部重细节 → 进 L3 储藏室"]
  U --> C["线 C · 后台静默整理"]

  A --> A1["确定性配对 Block(Q↔A)<br/>已配对 blockId=A，待回复 blockId=U"]
  A1 --> A2["Markdown/段落语义切块 + 贴 blockId 门牌<br/>同步写 FTS5 · 后台异步补 Int8 向量"]

  B --> B1["多路接入：联网来源 / 长附件(U→A重绑) /<br/>工作台终态(归档停索) / MCP 与网页快照"]
  B1 --> B2["原始大 JSON 原子写盘 details/{sid}/*.json<br/>同步写 detail_fts（零向量）+ 总目录 ≤320 字回执"]

  C --> C1["防抖提炼 L1 档案卡（只读 user 发言，写入 sourceBlockId）"]
  C --> C2["上下文触达阈值自动推进 L0 压缩水位线（原话不删）"]
```

### 读侧（Read Path · 统一编排器 `orchestrateCrossSessionRecall` + 只读核验逃生口）

```mermaid
flowchart LR
  Q["用户新提问"] --> P1["第 1 步（默认常开 · 毫秒级）<br/>L1 个人档案卡匹配<br/>置顶必带 + Int8≥0.50 → 顺 sourceBlockId 捞原话"]
  Q --> P2{"开启跨会话召回？"}

  P2 -- "常规问句" --> S0["Stage 0 快检直出<br/>FTS5+Int8 RRF → 同 blockId 归并<br/>→ Rerank 首条≥0.20 → 还原整轮 Q↔A"]
  S0 -. "被 0.20 挡空但粗排有强信号" .-> S2
  P2 -- "盘点 / 对比 / 时间线 / 强追踪" --> S2["Stage 2 纯图书管理员（4 把工具）<br/>search_history · search_details · read_session · read_detail<br/>择优早停 · 只交 JSON 选单 · noEvidence=true 直接静音"]

  P1 --> M["主模型（唯一思考者）<br/>L0 便签 + L1 档案 + 带坐标一手原话"]
  S0 --> M
  S2 --> M
  M -. "可选只读逃生口（verify-tools）<br/>memory_read_block / memory_read_detail(match/offset)<br/>memory_list_session_blocks / memory_search_details" .-> L3READ["100% 原件核验与无损翻页"]
```

---

## 核心实测成绩单（全量真实公榜，无作弊路由）

完整控制变量消融、127 题 X 光解剖、扩容曲线、LongMemEval-V2 归因与详细账单见 **[docs/EXPERIMENTS.md](./docs/EXPERIMENTS.md)**；底层数据模型与不变量见 **[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)**。

### 1. 中文十万级检索全榜：C-MTEB `DuRetrieval`（100,001 篇 / 116,419 块 × 全 2,000 题）

- 常驻 Int8 向量池仅占 **`129.63 MB`** 内存（冷启动加载 `~2.3–2.7 s`），Schema v5 → v6 原位零重算迁移仅 `22 ms`（`pendingVec = 0`），`2k → 100k`（**50× 扩容**）下 `R@10` 仅衰减 `0.85%`（`97.0% → 96.15%`）；以下为最新 **`v4 (mvp-3)`** 全量实测（`0` fallback）：

| 引擎路径 | 题数 | R@1 | R@5 | **R@10** | **NDCG@10** | p50 延迟 / 吞吐 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 零配置中文 FTS5（CJK Bigram+Unigram） | 2,000 | 66.3% | 82.7% | 86.1% | 0.518 | **58.7 ms** *(单进程 `17.9 q/s`)* |
| Hybrid Int8 (`BAAI/bge-m3`) | 2,000 | 80.0% | **93.9%** | **96.2%** | **0.781** | 528–644 ms *(4 并发)* / `10.2 q/s` *(18 路并行)* |
| Hybrid Int8 + Reranker (`bge-reranker-v2-m3`, Hold-out 100q) | 100 | **84.0%** | **96.0%** | **98.0%** | **0.826** | 965 ms *(3 并发)* / `4.5 q/s` *(12 路并行)* |

### 2. 跨会话长对话记忆全榜：ICLR 2025 `LongMemEval_S`（19,195 会话 / 615,728 块 × 全 500 题）

- `615,728` 块 Int8 向量池常驻内存 **`1,037 MB`**；100% 真实线上统一编排路径，Zero-Re-Embed 平滑升级（`pendingVec = 0`）：

| 题型 / 切片 | 题数 | v3.1 Hi | v3.2 Hi | **v4 (`mvp-3`) Hi** | 演进特征 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **7 类宏平均（均衡无偏科分）** | 7 类等权 | 81.3% | 86.5% | **90.4%** | **+3.9%** · 短板抬高 `+21.9%` |
| **全量 500 题（加权总分）** | 500 | 79.4% (397) | 88.2% (441) | **87.0% (435)** | 检索 All-Hit **88.4%** |
| Dev 35 / Hold-out 465 | 35 / 465 | 85.7% / 78.9% | 77.1% / 89.0% | **88.6% / 86.9%** | Dev +11.4%，泛化均衡 |
| `single-session-preference` | 30 | 70.0% | 53.3% | **96.7% (29/30)** | **+43.3%**（L1→L2 指针下钻） |
| `single-session-assistant` | 56 | 76.8% | 94.6% | **96.4% (54/56)** | **+1.8%**（尾轮保真） |
| `abstention`（诚实拒答） | 30 | 100.0% | 96.7% | **96.7% (29/30)** | 纯图书管理员零幻觉 |
| `single-session-user` | 64 | 85.9% | 93.8% | **93.8% (60/64)** | Block(Q↔A) 确定性还原 |
| `knowledge-update` | 72 | 86.1% | 93.1% | **88.9% (64/72)** | 显式日期标注消解冲突 |
| `temporal-reasoning` | 127 | 74.8% | 92.1% | **85.0% (108/127)** | 相对时间窗 + 日期兜底 |
| `multi-session` | 121 | 75.2% | 81.8% | **75.2% (91/121)** | 纯原话交付主模型独立算账 |
| **500 题真实费用（检索+QA）** | 500 | ¥4.20 | ¥7.26 | **¥8.51** *(1.7分/题)* | 主模型 QA 输入 `-22%` / 费用 `-16%` |

### 3. 超长操作轨迹记忆全榜：`LongMemEval-V2`（Small 100 轨迹 & Medium 500 轨迹 × 全 422 纯文本题）

基于 L2 状态变迁块 + L3 Git 风格裁剪/差分冷档（`git_a11y_v2`）+ `detail_fts` 纯词法反查 + 主模型只读核验逃生口，Reader 与 Librarian 统一采用 `deepseek-flash`（Reader 开 `reasoning_effort=high`，Librarian/Judge 关思考），评测套件见 **[benchmarks/lme-v2/README.md](./benchmarks/lme-v2/README.md)**：

| 评测档位 | 全量 422 题 | Ent / Web | 非拒答 / 拒答 | Dev-36 / **Hold-Out-386（纯盲测）** | 检索耗时 / 含核验 | 官方 LAFS 增益 *(仅检索 / 含核验)* | 单题总成本 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LME-V2-Small** *(100 轨迹/域)* | **73.70%** *(311/422)* | 69.54% / 77.33% | 81.63% / 55.47% | 69.44% / **74.09%** | `5.26s` / `9.68s` | **`+10.96`** / **`+8.35`** *(ref 55.76)* | ~¥0.033 |
| **LME-V2-Medium** *(500 轨迹/题, 5× 规模)* | **68.48%** *(289/422)* | 66.50% / 70.22% | 76.87% / 49.22% | 61.11% / **69.17%** | `5.79s` / `11.17s` | **`+10.03`** / **`+7.23`** *(ref 51.07)* | **¥0.0362** *(全套 ¥15.28)* |

> **口径透明披露**：
> 1. 官方 LME-V2 榜单参考基线（如 `RAG+notes`、`AgentRunbook-R/C`、`Codex`）的固定 Reader 为 `Qwen/Qwen3.5-9B`，而上表全量结果使用 `deepseek-flash (high)` 作为 Reader；
> 2. 我们在 Dev-36 上做了严格控制变量归因：固定相同记忆上下文，`Qwen/Qwen3.5-9B` 单轮答题为 `41.7%` vs `deepseek-flash (high)` 单轮 `61.1%`（模型红利 **`+19.4%`**）；而固定 `deepseek-flash (high)`，纯记忆架构演进带来 **`+37.6%`**（`36.1% → 73.7%`）；
> 3. 两档测试中 **纯盲测 Hold-Out-386 均高于 Dev-36**（Small `+4.65%`、Medium `+8.06%`），证明零过拟合。

---

## 快速上手（Quick Start）

### 方式 1：脱离宿主独立运行（Node 22+，零第三方运行时依赖）

```bash
npm install   # 仅安装开发期 typescript / @types/node
npm run build
npm test      # 运行全部离线单测（独立 4 层引擎 + LME-V2 评分器/LAFS + A11y 裁剪差分）
```

```ts
import {
  openStandaloneMemory,
  saveBlockDetail,
  indexDetailMetaSlice,
  orchestrateCrossSessionRecall,
  executeMemoryVerifyTool,
} from 'memory-manage';

const mem = openStandaloneMemory({
  dataDir: './data/memory',
  config: {
    apiKey: process.env.OPENAI_API_KEY,
    baseUrl: process.env.OPENAI_BASE_URL, // 兼容 OpenAI / DeepSeek / OpenRouter / Ollama
    // 以下均可选：留空即自动走零配置中文 FTS5 + 模糊检索
    embeddingBaseUrl: process.env.EMBEDDING_BASE_URL,
    embeddingApiKey: process.env.EMBEDDING_API_KEY,
    embeddingModel: process.env.EMBEDDING_MODEL,
    rerankBaseUrl: process.env.RERANK_BASE_URL,
    rerankModel: process.env.RERANK_MODEL,
  },
});

const s = mem.createSession({ title: '订单排查' });
const u = mem.addNode(s.id, { parentId: null, role: 'user', content: '用 MCP 查下失败订单' });
const a = mem.addNode(s.id, { parentId: u.id, role: 'assistant', content: '查出 1 条失败订单，待复核。' });

// 原始大工具结果扔进 L3 冷储藏室（同步建 detail_fts，零向量池污染），总目录只留短回执
const detail = saveBlockDetail({
  sessionId: s.id,
  blockId: a.id,
  nodeId: a.id,
  kind: 'mcp_tool',
  toolName: 'mcp_postgres__query_orders',
  title: '失败订单快照',
  payload: { rows: [{ order_id: 'ORD-99421', amount: 1280 }] },
});
indexDetailMetaSlice({
  sessionId: s.id,
  blockId: a.id,
  nodeId: a.id,
  content: '[深度工具回执] mcp_postgres__query_orders (ORD-99421)',
});

const recalled = await orchestrateCrossSessionRecall({
  query: '上次 MCP 查出的失败订单号是多少？',
  sessionId: 'current-session',
  recall: true,
});
console.log(recalled.recallBlock);

// 下游主模型可按需调用只读核验逃生口，100% 全文核验原件
const verified = executeMemoryVerifyTool(
  'memory_read_detail',
  { detailId: detail.id, match: 'ORD-99421' },
  { excludeSessionId: 'current-session' },
);
console.log(verified.text);

mem.close();
```

### 方式 2：作为外部引擎嵌入宿主应用（如 `git submodule`）

宿主无需复制记忆代码，只需在启动时通过 `configureMemoryHost(host)` 注入 `getDb / inTx / getDetailsDir / getConfig / sessions / hooks` 回调闭包即可共享同一份 SQLite 事务与零序列化内存向量池，详见 [src/host.ts](./src/host.ts) 与 [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)。

---

## 文档导航与下一步方向

- **[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)**：源码模块地图、四层数据模型、Block 三阶段生命周期、Tier 3 `detail_fts` 与只读核验逃生口、Int8 向量板与多实例/宿主生命周期契约。
- **[docs/EXPERIMENTS.md](./docs/EXPERIMENTS.md)**：完整工程实验账本（`v1 → v2 → 37k 控制变量消融 → DuRetrieval 100k → LongMemEval_S 500q → LongMemEval-V2 Small & Medium Full-422` 与 Token/延迟/费用剖析）。
- **[benchmarks/lme-v2/README.md](./benchmarks/lme-v2/README.md)**：LongMemEval-V2（`small` / `medium`）完整复现指南、A11y 裁剪差分管线、CLI 参数与评测口径。
- **后续迭代方向**：
  - 编码表示层升级：支持 MRL 可变维度与指令前缀，评估升级 `Qwen3-Embedding` / `Qwen3-Reranker`；
  - 多模态记忆探索：面向网页截图与图片附件的视觉编码检索（`Qwen3-VL-Embedding / Reranker`）；
  - Medium 档 `dynamic-abs` 归因优化：针对 500 轨迹高同质化环境下的动态状态假前提退化（`63.4% → 36.6%`）做离线诊断与检索信号增强。
