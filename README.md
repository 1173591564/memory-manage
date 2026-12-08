# memory-manage (`mvp-3`)

Zero-runtime-dependency **4-tier long-term memory engine** for LLM agents — built on Node.js 22+ native `node:sqlite` (FTS5) + contiguous Int8 vector slab + optional Cross-Encoder Reranker + deterministic `Session → Block(Q↔A)` zoom + external cold detail storage.

> **Branch Overview**
> - `mvp-3` (**default**): Production-hardened 4-tier memory engine extracted from Workbot Retrieval v4 (ready for standalone mounting & LongMemEval-V2 trajectory memory experiments).
> - `mvp-2`: Earlier TypeScript `tasklog/` coding-agent event log exploration (preserved intact).
> - `main`: Early Python `hybrid_memory` prototype (preserved intact).

---

## Architecture (4 Tiers + 1 Unified Index)

```
L0 · Working Memory (memoryCheckpoints)
     Branch-safe, non-destructive structured summaries + immutable pinnedNotes

L1 · Long-Term User Profile (userProfileFacts, <= 200 facts)
     Isolated small table + dedicated Int8 cosine matching (>= 0.50) + exact sourceBlockId pointer

L2 · Conversation Truth + Deterministic Block(Q↔A) (sessions/nodes + blocks)
     Single-turn Q↔A as atomic unit (blockId = assistantNodeId; regenerations never collide)

L3 · External Cold Detail Store (blockDetails + <detailsDir>/<sessionId>/<detailId>.json)
     Physically isolated storage for web search sources, long attachments, workbench snapshots,
     and MCP/tool raw outputs — never bloats RAM or vector pool; physically deleted with sessions

Unified Index (searchChunks + SQLite FTS5 + Int8 VectorSlab)
     Multi-slice indexing tagged with deterministic (blockId, turnIndex, sliceType)
     + compact <=320-char detail_meta receipts for L3 payloads
```

### Read Path (`orchestrateCrossSessionRecall`)
1. **L1 Profile Match (always-on, low latency)**: pinned facts + Int8 cosine `>= 0.50` → exact `sourceBlockId` L2 grounding.
2. **Stage 0 Hybrid Search + Rerank** (regular queries): FTS5 + Int8 VectorSlab RRF → same-`blockId` dedup & reinforcement → Cross-Encoder Reranker (`>= 0.20` primary anchor, `>= 0.02` secondary) → deterministic `Block(Q↔A)` & adjacent turn expansion.
3. **Stage 2 Pure Librarian** (aggregation / comparison / timeline / adaptive escalation): non-thinking fast model equipped with 3 zoom tools (`search_history` → `read_session` → `read_detail` tagged `[历史外部细节快照 · 非实时]`). Outputs structured JSON selection only (`selected`, `noEvidence`) — never injects biased prose conclusions into the main reasoner.

---

## Quick Start

### 1. Standalone (Node 22+, zero runtime deps)

```bash
npm install
npm run build
npm test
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
    embeddingBaseUrl: process.env.EMBEDDING_BASE_URL,
    embeddingApiKey: process.env.EMBEDDING_API_KEY,
    embeddingModel: process.env.EMBEDDING_MODEL,
  },
});

const s = mem.createSession({ title: 'Order Audit' });
const u = mem.addNode(s.id, { parentId: null, role: 'user', content: 'Check failed orders via MCP.' });
const a = mem.addNode(s.id, { parentId: u.id, role: 'assistant', content: 'Found 1 failed order requiring review.' });

saveBlockDetail({
  sessionId: s.id,
  blockId: a.id,
  nodeId: a.id,
  kind: 'mcp_tool',
  toolName: 'mcp_postgres__query_orders',
  title: 'failed orders snapshot',
  payload: { rows: [{ order_id: 'ORD-99421', amount: 1280 }] },
});
indexDetailMetaSlice({
  sessionId: s.id,
  blockId: a.id,
  nodeId: a.id,
  content: '[MCP Receipt] mcp_postgres__query_orders (ORD-99421)',
});

const recalled = await orchestrateCrossSessionRecall({
  query: 'What failed order ID did MCP return?',
  sessionId: 'current-session-id',
  recall: true,
});
console.log(recalled.recallBlock);
```

### 2. Host Integration (e.g. Workbot Submodule)

Inject your host's DB, session tree, config, and hooks once via `configureMemoryHost(host)` — zero duplicate storage or network hops.

---

## Verified Baseline (`LongMemEval_S` 500q · ThinkHigh)

- **7-Category Macro Average**: **90.4%** (Overall 500q: **87.0%**, 435/500; Dev-35: **88.6%**)
- `single-session-preference`: **96.7%** (29/30, All-Hit 100%)
- `single-session-assistant`: **96.4%** (54/56, All-Hit 100%)
- `abstention`: **96.7%** (29/30)
- `single-session-user`: **93.8%** (60/64, All-Hit 98.4%)
- `knowledge-update`: **88.9%** (64/72)
- `temporal-reasoning`: **85.0%** (108/127)
- `multi-session`: **75.2%** (91/121)

### Next Stage
- **LongMemEval-V2 (`trajectories.jsonl`)**: evaluating Tier 3 cold trajectory storage, step-level `read_detail` zoom, and procedural/gotcha memory distillation.
