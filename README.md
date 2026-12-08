# memory-manage (`mvp-3`)

> **面向 LLM Agent 的零运行时依赖四层长期记忆引擎**
> Zero-runtime-dependency 4-tier long-term memory engine for LLM agents — built on Node.js 22+ native `node:sqlite` (FTS5) + contiguous Int8 vector slab + optional Cross-Encoder Reranker + deterministic `Session → Block(Q↔A)` zoom + external cold detail archive + Pure Librarian sub-agent.

**分支说明（Repository Branches）**
- `mvp-3` (**默认分支 / 当前主线**)：从生产实战中抽离的零依赖 TypeScript 四层记忆引擎（L0 工作记忆 / L1 独立用户画像 / L2 确定性 `Q↔A` Block / L3 外部冷细节储藏室），作为 Workbot 外部引用核心及下一阶段 LongMemEval-V2 轨迹记忆实验底座。
- `mvp-2`：早期 TypeScript `tasklog/`（面向 Coding Agent 的事件日志与 MCP 探索版，完整保留）。
- `mvp-1`：早期 Python `hybrid_memory` 原型（完整保留）。

---

## 为什么做这套架构？（核心工程原则）

在真实长期使用的 Agent 对话里，传统 RAG 往往死在 4 个坑上：
1. **工具/MCP 原始返回污染向量库**：一次数据库查询或网页抓取吐出几万字 JSON/HTML，直接硬切进向量库会彻底淹没用户真正聊过的核心信息；
2. **固定字数硬切分 + 启发式拼邻块**：命中提问丢了回答、命中重生成旧分支、切完块找不到完整一轮上下文；
3. **跨会话偏好被 QA 精排误杀**：控制变量实验证实，对开放推荐问句走 Cross-Encoder QA `0.20` 门控会把偏好召回放行率从 `63.3%` 压死到 `13.3%`；
4. **检索子代理替主模型写结论导致“锚定幻觉”**：弱模型写二手总结塞给强主模型，容易带偏计数、时间线或假前提拒答。

`memory-manage` (`mvp-3`) 用 **「4 个抽屉 + 1 本总目录 + 纯图书管理员」** 一次解决这 4 个问题：

```mermaid
flowchart LR
  subgraph Storage["4 个分工明确的记忆抽屉"]
    L0["L0 临时便签 · 工作记忆<br/>memoryCheckpoints<br/>分支安全 / 置顶指令永不篡改"]
    L1["L1 个人档案卡 · 长期画像<br/>userProfileFacts (≤200条)<br/>独立小表 / sourceBlockId 精确指针"]
    L2["L2 聊天原话本 + Block(Q↔A)<br/>sessions + nodes + blocks<br/>唯一原文真相 / 重生成 A1·A2 独立"]
    L3["L3 外部大件储藏室 · 冷细节<br/>blockDetails + details/sid/*.json<br/>MCP / 联网 / 附件 / 工作台物理隔离"]
  end

  subgraph Index["1 本总目录 · 统一检索索引"]
    IDX["searchChunks<br/>SQLite FTS5 + Int8 内存向量池<br/>每片贴 (blockId, turnIndex, sliceType)<br/>旧分支/归档只翻 isActive 零重算"]
  end

  L0 --> IDX
  L2 --> IDX
  L3 -. "仅落 ≤320 字短回执" .-> IDX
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

  B --> B1["4 路接入：联网来源 / 长附件(U→A重绑) /<br/>工作台终态(归档停索) / MCP 工具返回"]
  B1 --> B2["原始大 JSON 原子写盘 details/{sid}/*.json<br/>总目录仅写入 1 条 ≤320 字 detail_meta 回执"]

  C --> C1["防抖提炼 L1 档案卡（只读 user 发言，写入 sourceBlockId）"]
  C --> C2["上下文触达阈值自动推进 L0 压缩水位线（原话不删）"]
```

### 读侧（Read Path · 统一编排器 `orchestrateCrossSessionRecall`）

```mermaid
flowchart LR
  Q["用户新提问"] --> P1["第 1 步（默认常开 · 毫秒级）<br/>L1 个人档案卡匹配<br/>置顶必带 + Int8≥0.50 → 顺 sourceBlockId 捞原话"]
  Q --> P2{"开启跨会话召回？"}

  P2 -- "常规问句" --> S0["Stage 0 快检直出<br/>FTS5+Int8 RRF → 同 blockId 归并<br/>→ Rerank 首条≥0.20 → 还原整轮 Q↔A"]
  S0 -. "被 0.20 挡空但粗排有强信号" .-> S2
  P2 -- "盘点 / 对比 / 时间线" --> S2["Stage 2 纯图书管理员<br/>search_history → read_session → read_detail[非实时]<br/>只交 JSON 选单 · noEvidence=true 直接静音"]

  P1 --> M["主模型（唯一思考者）<br/>L0 便签 + L1 档案 + 纯一手原始证据"]
  S0 --> M
  S2 --> M
```

---

## 核心实测成绩单（全量真实公榜，无作弊路由）

完整控制变量消融、127 题 X 光解剖、扩容曲线与详细账单见 **[docs/EXPERIMENTS.md](./docs/EXPERIMENTS.md)**；底层数据模型与不变量见 **[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)**。

### 1. 中文十万级检索全榜：C-MTEB `DuRetrieval`（100,001 篇 / 116,419 块 × 全 2,000 题）

- 常驻 Int8 向量池仅占 **`129.63 MB`** 内存（冷启动加载 `2.26 s`），从 `2k → 100k`（**50× 扩容**）下 `R@10` 仅衰减 `1.3%`（`97.0% → 95.7%`）：

| 引擎路径 | 题数 | R@1 | R@5 | **R@10** | **NDCG@10** | p50 延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 零配置中文 FTS5（CJK Bigram+Unigram） | 2,000 | 66.2% | 82.7% | 86.1% | 0.519 | **54.3 ms** |
| Hybrid Int8 (`BAAI/bge-m3`) | 2,000 | 79.9% | **93.9%** | **96.1%** | **0.781** | 528.3 ms |
| Hybrid Int8 + Reranker (`bge-reranker-v2-m3`, Hold-out 100q) | 100 | **84.0%** | **96.0%** | **98.0%** | **0.827** | 964.8 ms |

### 2. 跨会话长对话记忆全榜：ICLR 2025 `LongMemEval_S`（19,195 会话 / 615,728 块 × 全 500 题）

- `615,728` 块 Int8 向量池常驻内存 **`1,037 MB`**；100% 真实线上统一编排路径，Zero-Re-Embed 平滑升级 v6（`pendingVec = 0`）：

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

---

## 快速上手（Quick Start）

### 方式 1：脱离宿主独立运行（Node 22+，零第三方运行时依赖）

```bash
npm install   # 仅安装开发期 typescript / @types/node
npm run build
npm test      # 跑通独立 SQLite 4 层闭环回归测试
```

```ts
import {
  openStandaloneMemory,
  saveBlockDetail,
  indexDetailMetaSlice,
  orchestrateCrossSessionRecall,
} from 'memory-manage';

const mem = openStandaloneMemory({
  dataDir: './data/memory',
  config: {
    apiKey: process.env.DEEPSEEK_API_KEY,
    baseUrl: process.env.DEEPSEEK_BASE_URL,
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

// 原始大工具结果扔进 L3 冷储藏室，目录只留短回执
saveBlockDetail({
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
```

### 方式 2：作为外部引擎嵌入宿主应用（如 Workbot `git submodule`）

宿主无需复制记忆代码，只需在启动时通过 `configureMemoryHost(host)` 注入 `db / detailsDir / getConfig / sessions / hooks` 回调闭包即可共享同一份 SQLite 事务与零序列化内存向量池，详见 [src/host.ts](./src/host.ts) 与 [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)。

---

## 文档导航与下一步路线

- **[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)**：四层数据模型、Block 三阶段生命周期、Tier 3 冷存储与隐私清理、Int8 向量板与 `MemoryHost` 接口契约。
- **[docs/EXPERIMENTS.md](./docs/EXPERIMENTS.md)**：完整工程实验账本（`v1 → v2 → 37k 控制变量消融 → DuRetrieval 100k → LongMemEval_S 500q v3 / v3.1 / v3.2 / v4` 与 Token/延迟/费用剖析）。
- **下一阶段（LongMemEval-V2 轨迹记忆）**：面向 `xiaowu0162/LongMemEval-V2`（25M–115M token Web/企业 Agent 操作轨迹），在本分支验证 **超长轨迹 L3 分步冷索引** 与 **过程性经验/避坑记忆（Workflow & Gotcha Memory）**，成熟后再按指针合入宿主应用。
