# memory-manage v2.1 Contract: Multimodal Qwen3-VL Backbone + Three-Tier Continual Learning

> Additive extension on top of `CONTRACT-V2.md` (`v2.0 Locked`).
> Zero destructive edits to v2 tables, 7-field JSON injection format, or 5 unified read-only tools.

---

## 1. Multimodal Backbone (`embeddings.ts` + `reranker.ts`)

1. **Dual-Protocol Auto-Routing**:
   - **OpenAI / SiliconFlow Compatible** (`Qwen/Qwen3-VL-Embedding-8B`, `Qwen/Qwen3-VL-Reranker-8B`, `Qwen/Qwen3-Embedding-*`, `BAAI/bge-*`):
     - Embedding: `POST /embeddings` with `{ model, input, dimensions? }`. When an item contains both `text` and `image` on compatible endpoints that ignore mixed keys, embeds `{ text }` and `{ image }` separately in the shared multimodal space and fuses `normalize(0.65 * v_text + 0.35 * v_img)`.
     - Reranker: `POST /rerank` with `{ model, query, documents, top_n, return_documents: false }`, passing multimodal `{ text?, image? }` objects for VL rerankers and falling back to plain strings for text-only rerankers.
   - **DashScope Native Multimodal** (`qwen3-vl-embedding`, `qwen3-vl-rerank`):
     - Embedding: `POST /api/v1/services/embeddings/multimodal-embedding/multimodal-embedding` with `input.contents`, `parameters: { dimension, enable_fusion }`, parsing `output.embeddings[].embedding`.
     - Reranker: `POST /api/v1/services/rerank/text-rerank/text-rerank` with `input: { query, documents }`, `parameters: { top_n, return_documents: false }`, parsing `output.results[].relevance_score`.
2. **Matryoshka Dimension (`embeddingDimension`)**:
   - MRL-capable Qwen3 models (`qwen3-vl-embedding`, `qwen3-embedding`) default to **`1024`** dims when `embeddingDimension` is unspecified, keeping Int8 `vectorSlab` compact (`1 KB/vector`) while preserving >99% retrieval fidelity.
   - `activeEmbeddingKey` encodes `baseUrl|model|d<dim>` so switching models or dimensions automatically triggers clean incremental re-vectorization.
3. **Cross-Modal Indexing & Recall**:
   - When a user turn contains inline image attachment(s) and a VL embedding model is configured, `search-index.ts` stores an additional image chunk (`{ image: dataUri }`) under the same `blockId` in `memoryIndex(kind='content')` and records a `file` attachment stub.
   - Query turns with attached images fuse `{ text, image }` into `getQueryVector` and pass multimodal query/doc hints to `rerankDocuments`.

---

## 2. Persistence Extension (Table 5: `memoryFeedback`)

Only 1 additive table is added (`SCHEMA_VERSION = 9` in host ORM); trained learner artifacts live in existing `meta['memory_learner_v1']`.

```sql
CREATE TABLE IF NOT EXISTS memoryFeedback (
  id           TEXT PRIMARY KEY,   -- `${userNodeId}::${blockId}` (idempotent upsert/undo)
  userNodeId   TEXT NOT NULL,      -- Turn anchor (enables within-turn Pairwise RankNet)
  sessionId    TEXT NOT NULL,
  blockId      TEXT NOT NULL,
  queryText    TEXT NOT NULL,
  qVec         BLOB,               -- Int8 packed query vector (`packInt8Vec`, ~1KB)
  featuresJson TEXT NOT NULL,      -- Frozen 16-dim feature vector captured at recall time
  baseScore    REAL NOT NULL,      -- Deterministic v2 baseline score s_v2
  label        INTEGER,            -- NULL=exposure only | 1=useful | -1=useless | 2=tool_rescue FN
  reason       TEXT DEFAULT '',    -- '' | 'irrelevant' | 'outdated' | 'tool_rescue'
  wasMissed    INTEGER DEFAULT 0,  -- 1 when missed by auto-recall & rescued by memory tools
  createdAt    INTEGER NOT NULL,
  labeledAt    INTEGER DEFAULT 0
);
```

- Unlabeled exposures (`label IS NULL`) are pruned to the most recent 500 rows; labeled records are retained permanently.
- Unclicked rows (`label IS NULL`) and `reason='outdated'` rows **never** enter the ranking loss.

---

## 3. Frozen 16-Dimensional Feature Contract

Captured at recall time in `recallForTurn()` to eliminate training-serving skew:

| Index | Feature | Range / Formula |
| :---: | :--- | :--- |
| 0 | `triggerSim` | `[0, 1]` Channel 1 max cosine |
| 1 | `triggerLexCov` | `[0, 1]` Channel 1 lexical coverage |
| 2 | `contentVecS1` | `[0, 1]` Channel 2 top chunk cosine |
| 3 | `contentVecS2` | `[0, 1]` Channel 2 2nd chunk cosine |
| 4 | `bm25Norm` | `[0, 1]` `min(1, log1p(bm25) / 4)` |
| 5 | `lexCoverage` | `[0, 1]` Channel 2 lexical coverage |
| 6 | `strictHit` | `{0, 1}` exact/strict lexical match |
| 7 | `rrfNorm` | `[0, 1]` `min(1, rrfScore * 30)` |
| 8 | `hasRerank` | `{0, 1}` cloud Cross-Encoder active |
| 9 | `rerankScore` | `[0, 1]` cloud Qwen3-VL-Rerank score |
| 10 | `entityScore` | `[0, 1]` IDF-discounted entity match |
| 11 | `channelCountNorm` | `[0, 1]` `channels.size / 3` |
| 12 | `recencyDecay` | `[0, 1]` `exp(-ageDays / 45)` |
| 13 | `structuralRichness` | `[0, 1]` `0.5 * hasAttachments + 0.5 * min(1, log1p(qaChars) / 8)` |
| 14 | `memrlUtilityQ` | `[-1, 1]` time-decayed MemRL block utility $Q(b)$ (`0` for cold blocks) |
| 15 | `protoContrast` | `[-1, 1]` `simPosProto(q, b) - simNegProto(q, b)` |

---

## 4. Three-Tier Continual Learning Engine

### Tier 0 (1+ clicks — MemRL Utility, Prototypes & FN Probe)
- **Explicit 👍 (`label=1`)**: Updates block utility $Q(b)$ & positive query prototypes; if Channel 1 did not fire (`triggerSim < 0.62`), adds 1 bounded user trigger (`max 2` user-learned triggers per block) into `memoryIndex(kind='trigger')`.
- **Explicit 👎 Irrelevant (`label=-1, reason='irrelevant'`)**: Updates $Q(b)$ & negative query prototypes (localized semantic suppression).
- **Explicit 👎 Outdated (`label=-1, reason='outdated'`)**: Immediately marks `blocks.isActive=0` and deactivates `memoryIndex` + `vectorSlab` entries; excluded from ranker training.
- **Undo (`label=0`)**: Resets `label=NULL`, removes any user-learned trigger from this feedback, and reactivates `isActive=1` if previously marked outdated.
- **FN Probe (Tool-Rescue)**: When main LLM invokes `memory_search` / `memory_timeline` / `memory_read_block` and surfaces a block omitted by auto-recall, records `wasMissed=1, label=2, reason='tool_rescue'` (`w_src = 1.5`) and emits `recall_rescue` to the UI.

### Tier 1 (≥ 20 labeled samples — Bayesian Residual Logistic Head / IRLS)
- Residual logit anchored at v2 baseline:
  $$z(x) = z_0 + \alpha(N)\,\theta^\top x, \quad z_0 = \operatorname{logit}(\operatorname{clip}(s_{\text{v2}}, 0.02, 0.98)), \quad \alpha(N) = \min\!\big(1, \max(0, \tfrac{N-15}{35})\big)$$
- Complaint-bias-immune convex objective:
  $$\mathcal{L}_{\text{lin}}(\theta) = \sum_i w_i c(y_i)\big[-y_i\log\hat{p}_i - (1-y_i)\log(1-\hat{p}_i)\big] + \frac{\lambda(N)}{2}\|\theta\|_2^2$$
  where $w_i = e^{-\Delta t_i/90\text{d}} w_{\text{src}}$, $c(y_i)$ applies inverse-frequency class balancing with recall protection factor $1.25$ on positives, and $\lambda(N) = \max(0.5, 8/\sqrt{N})$.
- Full-batch Newton-Raphson (IRLS, 6–10 steps, `< 1ms`) yields global optimum $\theta^*$ and posterior covariance $H^{-1}$ for bounded UCB exploration ($\gamma \sqrt{x^\top H^{-1} x}$, $\gamma = 0.35$) on the last spare slot only.

### Tier 2 (≥ 300 labeled samples — Tiny Residual MLP Arena)
- Architecture: `16 -> 8 (SiLU) -> 1` (zero-initialized output layer, 145 params), $z(x) = z_0 + \operatorname{MLP}_\phi(x)$.
- Objective: Class-balanced residual BCE + within-turn **Pairwise RankNet** ($\lambda_{\text{pair}} = 0.5$) + L2 weight decay, trained full-batch with AdamW (80 epochs, cosine LR, `< 25ms`).
- Promoted **only** if temporal holdout strictly beats both v2 baseline and Tier 1 on AUC & MCC while preserving the TPR recall floor.

### Shadow Validation Gate (Diagonal Confusion Matrix Convergence)
- Rolling temporal 80/20 split (last 20% labeled rows as holdout).
- Computes ROC-AUC, Within-Turn Pairwise Accuracy, 2×2 Confusion Matrix (`TP/FP/FN/TN`), **MCC**, **TPR**, **FPR**, and $F_{1.5}$-optimal threshold $\tau^*$ subject to $\text{TPR} \ge \max(0.88, \text{TPR}_{\text{base}} - 0.03)$.
- Promotion requires: `learnedAuc >= baseAuc + 0.01 && learnedMcc >= baseMcc && learnedTpr >= tprFloor`.
- Auto-retrain debounces every 5 new labeled items; reset clears learned weights in `meta` while preserving all historical `memoryFeedback` labels.
