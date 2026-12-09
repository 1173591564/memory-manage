/**
 * SQLite 原生 FTS5 + 常驻 Int8 量化向量池 + RRF（k=60）+ 可选 Cross-Encoder Reranker 混合检索引擎（Retrieval v2）。
 *
 * 检索链路：
 *   1. 词法路（Lexical）：SQLite 走 C 级 `search_fts JOIN searchChunks(isActive=1)` 严格 AND / 宽松 OR，
 *      内置单会话粗排配额（≤ 3 块）防超长会话霸榜；文件引擎走同构内存 Okapi BM25；
 *   2. 向量/模糊路（Semantic / Fuzzy）：
 *      - 已配 Embedding 时：走 `vectorSlab` 常驻对称 Int8 连续内存池零 SQLite 读取扫描；
 *      - 零配置时：仅当精确词法路 0 命中时对最近 400 条活跃块做轻量字符二元组模糊补位，彻底消除全表扫描；
 *   3. 惰性回表 + RRF 融合：仅按最终候选 chunkId 做 `WHERE id IN (...)` 投影回表（不读 tokens / vec BLOB）；
 *   4. 可选 Cross-Encoder Reranker（侧栏搜索 + 跨会话 RAG 共用）：携带 `[标题 · 日期 · 章节]` 上下文
 *      按会话轮询多样化抽取最多 48 条候选逐条细读精排，12 秒超时或异常无缝降级回 RRF。
 */
import { getDb } from './host.js';
import {
  buildContextualPrefix,
  charBigramCosine,
  extractBestSnippet,
  formatDateYmd,
  normalizeText,
  parseSearchQuery,
} from './tokenizer.js';
import { activeEmbeddingKey, embeddingConfigured, embedTexts } from './embeddings.js';
import { rerankConfigured, rerankDocuments } from './reranker.js';
import { vectorSlab } from './vector-slab.js';
import { getBlockSignalsBatch } from './block-store.js';
import { isEvolutionQuery } from './utils.js';
import { exportSessions, getSession, listSessionHeads, pathOf } from './host.js';
import type { StoredSearchChunk } from './search-index.js';
import type { SessionTree } from './types.js';

const RRF_K = 60;
const MAX_PER_SESSION_COARSE = 3;
const COARSE_TOP_K = 150;
const RERANK_POOL_SIZE = 48;
const QUERY_VEC_CACHE_MAX = 64;
const queryVecCache = new Map<string, Float32Array>();

export async function getQueryVector(query: string): Promise<Float32Array | null> {
  if (!embeddingConfigured()) return null;
  const modelKey = activeEmbeddingKey();
  const cacheKey = `${modelKey}::${query}`;
  const cached = queryVecCache.get(cacheKey);
  if (cached) return cached;
  try {
    const res = await embedTexts([query]);
    const vec = res.vectors[0] || null;
    if (vec) {
      if (queryVecCache.size >= QUERY_VEC_CACHE_MAX) {
        const oldest = queryVecCache.keys().next().value;
        if (oldest) queryVecCache.delete(oldest);
      }
      queryVecCache.set(cacheKey, vec);
    }
    return vec;
  } catch {
    return null;
  }
}

interface HydratedChunk {
  id: string;
  sessionId: string;
  nodeId: string | null;
  blockId: string | null;
  turnIndex: number | null;
  sliceType: string | null;
  kind: 'message' | 'memory' | 'surface';
  role: string | null;
  title: string;
  section: string;
  chunkIndex: number;
  sourceCreatedAt: number;
  content: string;
  updatedAt: number;
}

/** 仅按命中的 chunkId 集合回表（SQLite 不读 tokens / vec BLOB，内存零膨胀） */
function hydrateChunksByIds(ids: string[], fileChunkMap?: Map<string, StoredSearchChunk>): Map<string, HydratedChunk> {
  const out = new Map<string, HydratedChunk>();
  if (!ids.length) return out;
  const db = getDb();

  if (db.kind === 'sqlite' && db.queryRaw) {
    const batch = 200;
    for (let i = 0; i < ids.length; i += batch) {
      const slice = ids.slice(i, i + batch);
      const ph = slice.map(() => '?').join(', ');
      const rows = db.queryRaw(
        `SELECT id, sessionId, nodeId, blockId, turnIndex, sliceType, kind, role, title, section, chunkIndex, sourceCreatedAt, content, updatedAt
         FROM searchChunks
         WHERE id IN (${ph}) AND (isActive IS NULL OR isActive != 0)`,
        ...slice,
      ) as Array<Record<string, unknown>>;
      for (const r of rows) {
        const id = String(r.id || '');
        if (!id) continue;
        out.set(id, {
          id,
          sessionId: String(r.sessionId || ''),
          nodeId: r.nodeId ? String(r.nodeId) : null,
          blockId: r.blockId ? String(r.blockId) : null,
          turnIndex: typeof r.turnIndex === 'number' && Number.isFinite(r.turnIndex) ? r.turnIndex : null,
          sliceType: r.sliceType ? String(r.sliceType) : null,
          kind: (String(r.kind || 'message') as HydratedChunk['kind']),
          role: r.role ? String(r.role) : null,
          title: String(r.title || ''),
          section: String(r.section || ''),
          chunkIndex: Number(r.chunkIndex ?? 0) || 0,
          sourceCreatedAt: Number(r.sourceCreatedAt || r.updatedAt || 0) || 0,
          content: String(r.content || ''),
          updatedAt: Number(r.updatedAt || 0) || 0,
        });
      }
    }
    return out;
  }

  for (const id of ids) {
    const r = fileChunkMap?.get(id) || (db.get('searchChunks', { id }) as StoredSearchChunk | null);
    if (!r || r.isActive === false || r.isActive === 0) continue;
    out.set(r.id, {
      id: r.id,
      sessionId: r.sessionId,
      nodeId: r.nodeId,
      blockId: r.blockId ? String(r.blockId) : null,
      turnIndex: typeof r.turnIndex === 'number' && Number.isFinite(r.turnIndex) ? r.turnIndex : null,
      sliceType: r.sliceType ? String(r.sliceType) : null,
      kind: r.kind,
      role: r.role,
      title: r.title,
      section: String(r.section || ''),
      chunkIndex: Number(r.chunkIndex ?? 0) || 0,
      sourceCreatedAt: Number(r.sourceCreatedAt || r.updatedAt || 0) || 0,
      content: r.content,
      updatedAt: r.updatedAt || 0,
    });
  }
  return out;
}

/** 将 YYYY-MM-DD 解析为含当日边界的 UTC 毫秒戳 */
export function parseDateBoundTs(ymd: string | null | undefined, endOfDay = false): number | null {
  const s = String(ymd || '').trim();
  if (!/^\d{4}-\d{2}-\d{2}$/.test(s)) return null;
  const ts = Date.parse(endOfDay ? `${s}T23:59:59.999Z` : `${s}T00:00:00.000Z`);
  return Number.isFinite(ts) ? ts : null;
}

/** SQLite FTS5 BM25 通道：在 SQL 层直接过滤 isActive / excludeSessionId / kind / role / 时间窗，并施加单会话粗排配额 */
function runSqliteFts(
  strictFts: string,
  relaxedFts: string,
  limit = COARSE_TOP_K,
  excludeSessionId?: string | null,
  allowedKinds?: Set<string> | null,
  role?: 'user' | 'assistant' | null,
  dateFromTs?: number | null,
  dateToTs?: number | null,
  allowedSessionIds?: ReadonlySet<string> | null,
  allowCurrentSessionNodeIds?: ReadonlySet<string> | null,
): Array<{ chunkId: string; sessionId: string; score: number; strict: boolean }> {
  const db = getDb();
  if (db.kind !== 'sqlite' || !db.queryRaw) return [];
  if (allowedSessionIds != null && allowedSessionIds.size === 0) return [];
  const hits: Array<{ chunkId: string; sessionId: string; score: number; strict: boolean }> = [];
  const seen = new Set<string>();
  const perSession = new Map<string, number>();
  const allowedList = allowedSessionIds && allowedSessionIds.size > 0 && allowedSessionIds.size <= 200
    ? [...allowedSessionIds]
    : null;
  const allowCurNodes = allowCurrentSessionNodeIds && allowCurrentSessionNodeIds.size
    ? allowCurrentSessionNodeIds
    : null;

  const runOne = (expr: string, weight: number, isStrict: boolean) => {
    if (!expr) return;
    try {
      // 不在 FTS5 ORDER BY 内部 JOIN searchChunks：让 FTS5 先用内部倒排快取 Top N，
      // 再用一次 WHERE id IN (...) 批量核验 isActive / kind / role / sourceCreatedAt，避免大库宽 OR 触发全表随机回表
      const rawLimit = (allowedSessionIds && allowedSessionIds.size > 0 && !allowedList)
        ? Math.min(720, Math.max(420, limit * 5))
        : Math.min(480, Math.max(240, limit * 3));
      const ftsConds = ['search_fts MATCH ?'];
      const ftsParams: unknown[] = [expr];
      if (excludeSessionId && !allowCurNodes) {
        ftsConds.push('session_id != ?');
        ftsParams.push(excludeSessionId);
      }
      if (allowedList) {
        ftsConds.push(`session_id IN (${allowedList.map(() => '?').join(', ')})`);
        ftsParams.push(...allowedList);
      }
      ftsParams.push(rawLimit);
      const rows = db.queryRaw(
        `SELECT chunk_id, session_id, bm25(search_fts, 0, 0, 2.5, 1.0) AS score FROM search_fts WHERE ${ftsConds.join(' AND ')} ORDER BY score LIMIT ?`,
        ...ftsParams,
      ) as Array<{ chunk_id: string; session_id: string; score: number }>;
      if (!rows.length) return;

      const rawIds = rows.map((r) => r.chunk_id).filter(Boolean);
      const validMetaById = new Map<string, { sessionId: string; kind: string; nodeId: string | null }>();
      const batch = 200;
      for (let off = 0; off < rawIds.length; off += batch) {
        const slice = rawIds.slice(off, off + batch);
        const ph = slice.map(() => '?').join(', ');
        const metaConds = [`id IN (${ph})`, '(isActive IS NULL OR isActive != 0)'];
        const metaParams: unknown[] = [...slice];
        if (allowedKinds && allowedKinds.size) {
          const list = [...allowedKinds];
          // +kind 防止 SQLite 误用低基数 searchChunks_kind 替代主键 id IN (...)
          metaConds.push(`+kind IN (${list.map(() => '?').join(', ')})`);
          metaParams.push(...list);
        }
        if (role) {
          metaConds.push('role = ?');
          metaParams.push(role);
        }
        if (dateFromTs && dateFromTs > 0) {
          metaConds.push('(sourceCreatedAt IS NULL OR sourceCreatedAt = 0 OR sourceCreatedAt >= ?)');
          metaParams.push(dateFromTs);
        }
        if (dateToTs && dateToTs > 0) {
          metaConds.push('(sourceCreatedAt IS NULL OR sourceCreatedAt = 0 OR sourceCreatedAt <= ?)');
          metaParams.push(dateToTs);
        }
        const validRows = db.queryRaw(
          `SELECT id, sessionId, kind, nodeId FROM searchChunks WHERE ${metaConds.join(' AND ')}`,
          ...metaParams,
        ) as Array<{ id: string; sessionId: string; kind: string; nodeId?: string | null }>;
        for (const v of validRows) {
          validMetaById.set(v.id, {
            sessionId: v.sessionId,
            kind: v.kind || 'message',
            nodeId: v.nodeId ? String(v.nodeId) : null,
          });
        }
      }

      for (const r of rows) {
        if (!r.chunk_id || seen.has(r.chunk_id)) continue;
        const meta = validMetaById.get(r.chunk_id);
        if (!meta) continue;
        const sid = meta.sessionId;
        if (excludeSessionId && sid === excludeSessionId) {
          if (!allowCurNodes || meta.kind !== 'message' || !meta.nodeId || !allowCurNodes.has(meta.nodeId)) continue;
        }
        if (allowedSessionIds != null && !allowedSessionIds.has(sid)) continue;
        // 工作记忆每会话至多 1 块且密度最高，豁免普通消息块配额防止被同会话闲聊挤出粗排
        const isMemory = meta.kind === 'memory';
        const used = perSession.get(sid) || 0;
        if (!isMemory && used >= MAX_PER_SESSION_COARSE) continue;
        seen.add(r.chunk_id);
        if (!isMemory) perSession.set(sid, used + 1);
        hits.push({
          chunkId: r.chunk_id,
          sessionId: sid,
          score: Math.max(0.001, -Number(r.score || 0)) * weight,
          strict: isStrict,
        });
        if (hits.length >= limit) break;
      }
    } catch { /* 查询语法异常时静默退化 */ }
  };

  runOne(strictFts, 1.0, true);
  // 严格 AND 已经命中时不再用宽松 OR 稀释精确搜索；仅当严格 0 命中（如长自然语言问句）时退回宽松 OR
  if (hits.length === 0 && relaxedFts && relaxedFts !== strictFts) {
    runOne(relaxedFts, 0.55, false);
  }
  return hits;
}

/** 文件兜底引擎同构内存 Okapi BM25 通道（含单会话配额防霸榜） */
function runMemoryBm25(
  chunks: StoredSearchChunk[],
  terms: string[],
  limit = 80,
): Array<{ chunkId: string; sessionId: string; score: number; strict: boolean }> {
  if (!chunks.length || !terms.length) return [];
  const k1 = 1.5;
  const b = 0.75;
  const N = chunks.length;
  const docs = chunks.map((c) => {
    const words = String(c.tokens || '').split(' ').filter(Boolean);
    const tf = new Map<string, number>();
    for (const w of words) tf.set(w, (tf.get(w) || 0) + 1);
    return { id: c.id, sessionId: c.sessionId, kind: c.kind || 'message', len: words.length || 1, tf };
  });
  const avgLen = docs.reduce((s, d) => s + d.len, 0) / N || 1;
  const df = new Map<string, number>();
  for (const term of terms) {
    let count = 0;
    for (const d of docs) {
      for (const k of d.tf.keys()) {
        if (k === term || (term.length >= 2 && k.startsWith(term))) { count += 1; break; }
      }
    }
    df.set(term, count);
  }

  const scoreWith = (requireAll: boolean) => {
    const raw: Array<{ chunkId: string; sessionId: string; kind: string; score: number; strict: boolean }> = [];
    for (const d of docs) {
      let score = 0;
      let matched = 0;
      for (const term of terms) {
        let freq = d.tf.get(term) || 0;
        if (!freq && term.length >= 2) {
          for (const [k, v] of d.tf) {
            if (k.startsWith(term)) freq += v;
          }
        }
        if (!freq) continue;
        matched += 1;
        const nq = df.get(term) || 0;
        const idf = Math.log(1 + (N - nq + 0.5) / (nq + 0.5));
        score += idf * ((freq * (k1 + 1)) / (freq + k1 * (1 - b + b * (d.len / avgLen))));
      }
      if (score > 0 && (!requireAll || matched === terms.length)) {
        raw.push({ chunkId: d.id, sessionId: d.sessionId, kind: d.kind, score, strict: requireAll });
      }
    }
    raw.sort((x, y) => y.score - x.score);
    const out: Array<{ chunkId: string; sessionId: string; score: number; strict: boolean }> = [];
    const perSession = new Map<string, number>();
    for (const r of raw) {
      const isMemory = r.kind === 'memory';
      const used = perSession.get(r.sessionId) || 0;
      if (!isMemory && used >= MAX_PER_SESSION_COARSE) continue;
      if (!isMemory) perSession.set(r.sessionId, used + 1);
      out.push({ chunkId: r.chunkId, sessionId: r.sessionId, score: r.score, strict: r.strict });
      if (out.length >= limit) break;
    }
    return out;
  };
  const strict = terms.length > 1 ? scoreWith(true) : scoreWith(false);
  return strict.length ? strict : scoreWith(false);
}

/** 仅当无 Embedding 且精确词法 0 命中时，对最近 400 条活跃分块做轻量字符二元组模糊补位 */
function runBoundedFuzzyFallback(
  query: string,
  excludeSessionId?: string | null,
  allowedKinds?: Set<string> | null,
  fileVisibleChunks?: StoredSearchChunk[],
  allowedSessionIds?: ReadonlySet<string> | null,
  allowCurrentSessionNodeIds?: ReadonlySet<string> | null,
): Array<{ chunkId: string; sim: number }> {
  const db = getDb();
  if (allowedSessionIds != null && allowedSessionIds.size === 0) return [];
  let sample: Array<{ id: string; title: string; content: string }> = [];
  const allowCurNodes = allowCurrentSessionNodeIds && allowCurrentSessionNodeIds.size
    ? allowCurrentSessionNodeIds
    : null;

  if (db.kind === 'sqlite' && db.queryRaw) {
    const conds = ['(isActive IS NULL OR isActive != 0)'];
    const params: unknown[] = [];
    if (excludeSessionId && !allowCurNodes) {
      conds.push('sessionId != ?');
      params.push(excludeSessionId);
    }
    const useSqlAllowList = Boolean(allowedSessionIds && allowedSessionIds.size > 0 && allowedSessionIds.size <= 200);
    if (useSqlAllowList && allowedSessionIds) {
      const sList = [...allowedSessionIds];
      conds.push(`sessionId IN (${sList.map(() => '?').join(', ')})`);
      params.push(...sList);
    }
    if (allowedKinds && allowedKinds.size) {
      const list = [...allowedKinds];
      conds.push(`kind IN (${list.map(() => '?').join(', ')})`);
      params.push(...list);
    }
    const sampleCap = allowedSessionIds && allowedSessionIds.size > 200 ? 800 : 400;
    params.push(sampleCap);
    const rawSample = db.queryRaw(
      `SELECT id, sessionId, kind, nodeId, title, content FROM searchChunks WHERE ${conds.join(' AND ')} ORDER BY rowid DESC LIMIT ?`,
      ...params,
    ) as Array<{ id: string; sessionId: string; kind: string; nodeId?: string | null; title: string; content: string }>;
    sample = rawSample.filter((r) => {
      if (allowedSessionIds != null && !allowedSessionIds.has(r.sessionId)) return false;
      if (excludeSessionId && r.sessionId === excludeSessionId) {
        return Boolean(allowCurNodes && r.kind === 'message' && r.nodeId && allowCurNodes.has(String(r.nodeId)));
      }
      return true;
    });
  } else if (fileVisibleChunks) {
    sample = [...fileVisibleChunks]
      .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))
      .slice(0, 400)
      .map((c) => ({ id: c.id, title: c.title, content: c.content }));
  }

  const fuzzy: Array<{ chunkId: string; sim: number }> = [];
  for (const c of sample) {
    const sim = Math.max(
      charBigramCosine(query, c.title) * 1.1,
      charBigramCosine(query, c.content.slice(0, 360)),
    );
    if (sim >= 0.22) fuzzy.push({ chunkId: c.id, sim });
  }
  fuzzy.sort((a, b) => b.sim - a.sim);
  return fuzzy.slice(0, 40);
}

function computeLexCoverage(haystackNorm: string, bm25Terms: string[]): number {
  if (!bm25Terms.length) return 0;
  let matched = 0;
  for (const term of bm25Terms) {
    if (haystackNorm.includes(term)) matched += 1;
  }
  return matched / bm25Terms.length;
}

export interface SearchChunkHit {
  chunkId: string;
  sessionId: string;
  sessionTitle: string;
  nodeId: string | null;
  blockId?: string | null;
  turnIndex?: number | null;
  sliceType?: string | null;
  kind: 'message' | 'memory' | 'surface';
  role: string | null;
  section: string;
  chunkIndex: number;
  sourceCreatedAt: number;
  sourceDate: string;
  snippet: string;
  content: string;
  score: number;
  matchType: 'fts' | 'vector' | 'hybrid' | 'memory';
  matchedTerms: string[];
  updatedAt: number;
  /** 内部与精排/拒答诊断字段 */
  strictHit: boolean;
  bm25Score: number;
  vecSim: number;
  lexCoverage: number;
  titleDirectMatch: boolean;
  reranked: boolean;
  rerankScore?: number;
  supersededByBlockId?: string | null;
  utilityBias?: number;
}

/**
 * 按会话轮询多样化 + 用户发言保底挑选送入 Reranker 的候选池（Retrieval v3 · 阶段 0）：
 *   - 37k 实测证明 71%~75% 精排掉榜源于「对的会话进了冗长助手建议块，没进用户原话块」；
 *   - 第一轮每会话最多取 2 槽：若该会话在粗排中存在 role='user' 块，第 2 槽（或第 1 槽）保底留给
 *     该会话最高分 user 块，确保用户偏好/事实原话绝不被通用助手长回复挤出精排池；
 *   - 第二轮再把剩余名额补齐。
 */
function selectRerankPool(merged: SearchChunkHit[], poolSize: number): SearchChunkHit[] {
  if (merged.length <= poolSize) return merged;
  const picked: SearchChunkHit[] = [];
  const pickedSet = new Set<string>();
  const perSess = new Map<string, number>();
  const sessHasPickedUser = new Set<string>();
  const bestUserBySess = new Map<string, SearchChunkHit>();

  for (const h of merged) {
    if (h.role === 'user' && !bestUserBySess.has(h.sessionId)) {
      bestUserBySess.set(h.sessionId, h);
    }
  }

  for (const h of merged) {
    if (pickedSet.has(h.chunkId)) continue;
    const used = perSess.get(h.sessionId) || 0;
    if (used >= 2) continue;

    // 若这是该会话第 2 槽、此前尚未选入 user 块且该会话存在 user 块，则优先把该会话最高分 user 块保底入池
    let chosen = h;
    if (used === 1 && !sessHasPickedUser.has(h.sessionId) && h.role !== 'user') {
      const userCandidate = bestUserBySess.get(h.sessionId);
      if (userCandidate && !pickedSet.has(userCandidate.chunkId)) {
        chosen = userCandidate;
      }
    }
    perSess.set(chosen.sessionId, used + 1);
    if (chosen.role === 'user') sessHasPickedUser.add(chosen.sessionId);
    picked.push(chosen);
    pickedSet.add(chosen.chunkId);
    if (picked.length >= poolSize) return picked;
  }
  for (const h of merged) {
    if (pickedSet.has(h.chunkId)) continue;
    picked.push(h);
    pickedSet.add(h.chunkId);
    if (picked.length >= poolSize) break;
  }
  return picked;
}

export type SearchSortBy = 'relevance' | 'time_asc' | 'time_desc';

export function applySearchSortBy(hits: SearchChunkHit[], sortBy?: SearchSortBy): SearchChunkHit[] {
  if (sortBy === 'time_asc') {
    return [...hits].sort((a, b) => (a.sourceCreatedAt - b.sourceCreatedAt) || (b.score - a.score));
  }
  if (sortBy === 'time_desc') {
    return [...hits].sort((a, b) => (b.sourceCreatedAt - a.sourceCreatedAt) || (b.score - a.score));
  }
  return hits;
}

export async function hybridSearchChunks(
  query: string,
  opts?: {
    limit?: number;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
    allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
    kinds?: Array<'message' | 'memory' | 'surface'>;
    role?: 'user' | 'assistant' | null;
    dateFrom?: string | null;
    dateTo?: string | null;
    minVectorSim?: number;
    useRerank?: boolean;
    rerankPoolSize?: number;
    sortBy?: SearchSortBy;
    includeSuperseded?: boolean;
  },
): Promise<{
  hits: SearchChunkHit[];
  usedVector: boolean;
  usedRerank: boolean;
  rawTerms: string[];
  contentTermCount: number;
}> {
  const q = String(query || '').trim();
  const limit = Math.max(1, Math.min(60, opts?.limit || 12));
  if (!q) return { hits: [], usedVector: false, usedRerank: false, rawTerms: [], contentTermCount: 0 };

  const parsed = parseSearchQuery(q);
  const db = getDb();
  const allowedSessions = opts?.allowedSessionIds ?? null;
  if (allowedSessions && allowedSessions.size === 0) {
    return { hits: [], usedVector: false, usedRerank: false, rawTerms: parsed.rawTerms, contentTermCount: parsed.contentTermCount };
  }
  const allowCurNodes = opts?.allowCurrentSessionNodeIds && opts.allowCurrentSessionNodeIds.size
    ? opts.allowCurrentSessionNodeIds
    : null;
  const allowedKinds = opts?.kinds?.length ? new Set<string>(opts.kinds) : null;
  const roleFilter = opts?.role || null;
  const dateFromTs = parseDateBoundTs(opts?.dateFrom, false);
  const dateToTs = parseDateBoundTs(opts?.dateTo, true);

  // 文件兜底引擎无 SQLite 索引，准备内存可见列表；SQLite 路径 0 全表加载！
  let fileVisible: StoredSearchChunk[] | undefined;
  let fileChunkMap: Map<string, StoredSearchChunk> | undefined;
  if (db.kind !== 'sqlite') {
    const activeBySession = new Map<string, Set<string>>();
    for (const s of exportSessions() as SessionTree[]) {
      activeBySession.set(s.id, new Set(pathOf(s).map((n) => n.id)));
    }
    fileVisible = (db.all('searchChunks') as StoredSearchChunk[]).filter((c) => {
      if (opts?.excludeSessionId && c.sessionId === opts.excludeSessionId) {
        if (!allowCurNodes || c.kind !== 'message' || !c.nodeId || !allowCurNodes.has(c.nodeId)) return false;
      }
      if (allowedSessions && !allowedSessions.has(c.sessionId)) return false;
      if (allowedKinds && !allowedKinds.has(c.kind)) return false;
      if (roleFilter && c.role !== roleFilter) return false;
      if (dateFromTs || dateToTs) {
        const ts = Number(c.sourceCreatedAt || c.updatedAt || 0);
        if (dateFromTs && ts > 0 && ts < dateFromTs) return false;
        if (dateToTs && ts > 0 && ts > dateToTs) return false;
      }
      if (c.isActive === false || c.isActive === 0) return false;
      const activeNodes = activeBySession.get(c.sessionId);
      if (!activeNodes) return false;
      if (c.kind === 'message') return !!c.nodeId && activeNodes.has(c.nodeId);
      return true;
    });
    if (!fileVisible.length) {
      return { hits: [], usedVector: false, usedRerank: false, rawTerms: parsed.rawTerms, contentTermCount: parsed.contentTermCount };
    }
    fileChunkMap = new Map(fileVisible.map((c) => [c.id, c]));
  }

  // 1. 词法路（SQLite FTS5 或 File 内存 BM25，单会话 ≤ 3 块配额 + 150 槽粗排覆盖 50+ 会话）
  const rawLexical = db.kind === 'sqlite'
    ? runSqliteFts(parsed.strictFts, parsed.relaxedFts, COARSE_TOP_K, opts?.excludeSessionId, allowedKinds, roleFilter, dateFromTs, dateToTs, allowedSessions, allowCurNodes)
    : runMemoryBm25(fileVisible || [], parsed.bm25Terms, COARSE_TOP_K);

  const ftsRank = new Map<string, number>();
  const ftsScoreMap = new Map<string, number>();
  const strictHitIds = new Set<string>();
  rawLexical.forEach((h, idx) => {
    ftsRank.set(h.chunkId, idx + 1);
    ftsScoreMap.set(h.chunkId, h.score);
    if (h.strict) strictHitIds.add(h.chunkId);
  });

  // 2. 向量语义路（常驻 Int8 连续内存池零 DB 读取，支持时间窗与角色过滤）或零配置有界模糊补位
  const vecRank = new Map<string, number>();
  const vecSimMap = new Map<string, number>();
  let usedVector = false;
  const modelKey = activeEmbeddingKey();
  const qVec = modelKey ? await getQueryVector(q) : null;

  if (qVec && modelKey) {
    const minSim = opts?.minVectorSim ?? 0.28;
    const slabHits = vectorSlab.searchTopK(qVec, {
      modelKey,
      topK: COARSE_TOP_K,
      minSim,
      excludeSessionId: opts?.excludeSessionId,
      allowedSessionIds: allowedSessions,
      allowCurrentSessionNodeIds: allowCurNodes,
      allowedKinds,
      role: roleFilter,
      dateFromTs,
      dateToTs,
      maxPerSession: MAX_PER_SESSION_COARSE,
    });
    if (slabHits.length) {
      usedVector = true;
      slabHits.forEach((item, idx) => {
        vecRank.set(item.chunkId, idx + 1);
        vecSimMap.set(item.chunkId, item.sim);
      });
    }
  } else if (ftsRank.size === 0) {
    // 零配置模式且精确词法 0 命中时才跑有界 400 块模糊补位，彻底消除全表扫描卡顿
    const fuzzy = runBoundedFuzzyFallback(q, opts?.excludeSessionId, allowedKinds, fileVisible, allowedSessions, allowCurNodes);
    fuzzy.forEach((item, idx) => {
      vecRank.set(item.chunkId, idx + 1);
      vecSimMap.set(item.chunkId, item.sim);
    });
  }

  // 3. 仅对候选 ID 做惰性回表（不读 tokens 与 vec BLOB）
  const candidateIds = [...new Set<string>([...ftsRank.keys(), ...vecRank.keys()])];
  if (!candidateIds.length) {
    return { hits: [], usedVector, usedRerank: false, rawTerms: parsed.rawTerms, contentTermCount: parsed.contentTermCount };
  }
  const hydrated = hydrateChunksByIds(candidateIds, fileChunkMap);
  const candidateBlockIds: string[] = [];
  for (const c of hydrated.values()) {
    if (c.blockId) candidateBlockIds.push(c.blockId);
  }
  const blockSignals = candidateBlockIds.length ? getBlockSignalsBatch(candidateBlockIds) : new Map();
  const suppressSuperseded = opts?.includeSuperseded !== true && !isEvolutionQuery(q);

  const lowerQ = normalizeText(q);
  const wFts = 1.0;
  const wVec = usedVector ? 1.25 : 0.4;
  const merged: SearchChunkHit[] = [];

  for (const id of candidateIds) {
    const c = hydrated.get(id);
    if (!c) continue;
    const sess = getSession(c.sessionId);
    if (!sess) continue;
    const rFts = ftsRank.get(id);
    const rVec = vecRank.get(id);

    const hayNorm = normalizeText(`${sess.title || c.title} ${c.section} ${c.content}`);
    const titleNorm = normalizeText(sess.title || c.title);
    const titleDirectMatch = lowerQ.length >= 2 && titleNorm.includes(lowerQ);

    // 零配置模式下：无精确词法命中且模糊分低于 0.34 且无直接子串时屏蔽噪音
    if (!usedVector && !rFts) {
      if (ftsRank.size > 0) continue;
      const directSub = titleDirectMatch || hayNorm.includes(lowerQ);
      if (!directSub && (vecSimMap.get(id) || 0) < 0.34) continue;
    }

    const isStrict = strictHitIds.has(id);
    const lexCoverage = computeLexCoverage(hayNorm, parsed.bm25Terms);
    let score = 0;
    // 严格 AND 词法精确命中权重略高于纯向量近邻；宽松 OR（非严格）在启用向量时按实词覆盖率折减权重，
    // 防止只蹭到 1–2 个高频泛词的噪音文档借双路 RRF 红利压过纯语义高匹配正例（模型无关、语种无关）
    const effFtsW = isStrict
      ? 1.35
      : (usedVector ? wFts * (0.25 + 0.75 * lexCoverage) : wFts);
    if (rFts) score += effFtsW / (RRF_K + rFts);
    if (rVec) score += wVec / (RRF_K + rVec);
    if (c.kind === 'memory') score *= 1.15;
    if (titleDirectMatch) score *= 1.25;

    const sig = c.blockId ? blockSignals.get(c.blockId) : undefined;
    const supersededByBlockId = sig?.supersededByBlockId || null;
    if (suppressSuperseded && supersededByBlockId) {
      score *= 0.35;
    }
    const rawUtil = sig && sig.utilityCount > 0 && Number.isFinite(sig.utilityBias)
      ? Math.max(-1, Math.min(1, sig.utilityBias))
      : 0;
    if (rawUtil !== 0) {
      // 有界在线效用偏置：RRF 乘数严格锁在 [0.88, 1.12]，足以打破平局与压制 hub 噪音，绝不篡改主相关性排序
      score *= 1 + rawUtil * 0.12;
    }

    let matchType: SearchChunkHit['matchType'] = 'fts';
    if (c.kind === 'memory') matchType = 'memory';
    else if (usedVector && rFts && rVec) matchType = 'hybrid';
    else if (usedVector && rVec && !rFts) matchType = 'vector';

    const sourceCreatedAt = c.sourceCreatedAt || sess.updatedAt || c.updatedAt || 0;

    merged.push({
      chunkId: c.id,
      sessionId: c.sessionId,
      sessionTitle: sess.title || c.title || '新对话',
      nodeId: c.nodeId,
      blockId: c.blockId || null,
      turnIndex: c.turnIndex,
      sliceType: c.sliceType || null,
      kind: c.kind,
      role: c.role,
      section: c.section,
      chunkIndex: c.chunkIndex,
      sourceCreatedAt,
      sourceDate: formatDateYmd(sourceCreatedAt),
      snippet: extractBestSnippet(c.content, parsed.rawTerms, 88),
      content: c.content,
      score: Number(score.toFixed(6)),
      matchType,
      matchedTerms: parsed.rawTerms,
      updatedAt: sess.updatedAt || c.updatedAt || 0,
      strictHit: strictHitIds.has(id),
      bm25Score: Number((ftsScoreMap.get(id) || 0).toFixed(4)),
      vecSim: Number((vecSimMap.get(id) || 0).toFixed(4)),
      lexCoverage: Number(lexCoverage.toFixed(4)),
      titleDirectMatch,
      reranked: false,
      supersededByBlockId,
      ...(rawUtil !== 0 ? { utilityBias: Number(rawUtil.toFixed(4)) } : {}),
    });
  }

  // 粗排按 RRF 排序（时间中立，仅同分偏新），并对同一 blockId 下的多切片命中做确定性归并微加权
  merged.sort((a, b) => (b.score - a.score) || (b.updatedAt - a.updatedAt));
  const dedupedByBlock: SearchChunkHit[] = [];
  const blockWinner = new Map<string, { hit: SearchChunkHit; sliceHits: number }>();
  for (const h of merged) {
    if (!h.blockId || h.kind !== 'message') {
      dedupedByBlock.push(h);
      continue;
    }
    const key = `${h.sessionId}::${h.blockId}`;
    const prev = blockWinner.get(key);
    if (!prev) {
      blockWinner.set(key, { hit: h, sliceHits: 1 });
      dedupedByBlock.push(h);
    } else {
      prev.sliceHits += 1;
      // 同一 Block 多个切片同时命中（如 Q 切片 + A 切片），按确定性归属给该 Block 微加成而不重复占位
      if (prev.sliceHits <= 3) {
        prev.hit.score = Number((prev.hit.score + 0.0015).toFixed(6));
      }
      prev.hit.vecSim = Math.max(prev.hit.vecSim, h.vecSim);
      prev.hit.lexCoverage = Math.max(prev.hit.lexCoverage, h.lexCoverage);
      if (h.strictHit) prev.hit.strictHit = true;
    }
  }
  dedupedByBlock.sort((a, b) => (b.score - a.score) || (b.updatedAt - a.updatedAt));
  merged.length = 0;
  merged.push(...dedupedByBlock);

  // 4. 可选 Cross-Encoder Reranker 精排（侧栏搜索 + 跨会话 RAG 共用；12s 超时自动降级 RRF）
  let usedRerank = false;
  if (opts?.useRerank !== false && rerankConfigured() && merged.length > 0) {
    const targetPool = Math.max(8, Math.min(64, opts?.rerankPoolSize ?? RERANK_POOL_SIZE));
    const poolSize = Math.min(merged.length, targetPool);
    const pool = selectRerankPool(merged, poolSize);
    const docs = pool.map((h) => {
      const prefix = buildContextualPrefix({
        title: h.sessionTitle,
        section: h.section,
        sourceCreatedAt: h.sourceCreatedAt,
      });
      return prefix ? `${prefix}\n${h.content}` : h.content;
    });
    const reranked = await rerankDocuments(q, docs, { topN: pool.length });
    if (reranked && reranked.length) {
      usedRerank = true;
      const ordered: SearchChunkHit[] = [];
      const seenPool = new Set<number>();
      const seenIds = new Set<string>();
      for (const item of reranked) {
        const hit = pool[item.index];
        if (!hit || seenPool.has(item.index)) continue;
        seenPool.add(item.index);
        seenIds.add(hit.chunkId);
        hit.reranked = true;
        // 精确代码标识符/严格词法全中在 Reranker 低置信时保底微加权，避免罕见代码符号被通用语义模型压低
        const exactLexFloor = hit.strictHit && hit.lexCoverage >= 0.85 ? 0.18 : 0;
        const supPenalty = suppressSuperseded && hit.supersededByBlockId ? 0.25 : 0;
        const rawU = typeof hit.utilityBias === 'number' && Number.isFinite(hit.utilityBias)
          ? Math.max(-1, Math.min(1, hit.utilityBias))
          : 0;
        // 严格防假前提：正效用偏置（≤+0.06）仅在 Rerank 原分 >= 0.08 时生效，绝不把 0.005 假前提顶过 0.20 门控
        const utilDelta = rawU > 0 ? (item.score >= 0.08 ? rawU * 0.06 : 0) : (rawU * 0.06);
        hit.rerankScore = Number(Math.max(0, Math.min(1, item.score + exactLexFloor + utilDelta) - supPenalty).toFixed(4));
        ordered.push(hit);
      }
      // 按 Reranker 校准分降序，仅在极近分（< 0.005）时由 RRF 打破平局
      ordered.sort((a, b) => {
        const diff = (b.rerankScore ?? 0) - (a.rerankScore ?? 0);
        if (Math.abs(diff) >= 0.005) return diff;
        return (b.score - a.score) || (b.updatedAt - a.updatedAt);
      });
      // 若 limit 超过精排池大小（如侧栏大分页），将剩余 RRF 尾部追加在精排结果之后
      if (ordered.length < limit) {
        for (const h of merged) {
          if (seenIds.has(h.chunkId)) continue;
          ordered.push(h);
          if (ordered.length >= limit) break;
        }
      }
      return {
        hits: applySearchSortBy(ordered.slice(0, limit), opts?.sortBy),
        usedVector,
        usedRerank,
        rawTerms: parsed.rawTerms,
        contentTermCount: parsed.contentTermCount,
      };
    }
  }

  return {
    hits: applySearchSortBy(merged.slice(0, limit), opts?.sortBy),
    usedVector,
    usedRerank,
    rawTerms: parsed.rawTerms,
    contentTermCount: parsed.contentTermCount,
  };
}

/** 侧栏会话搜索：按 RRF / Cross-Encoder 精排相关度归并到会话级（带标题命中、最佳摘要、日期、matchType 与跳转 hitNodeId） */
export async function searchSessionsHybrid(query: string) {
  const q = String(query || '').trim();
  if (!q) return [];
  const lowerQ = q.toLowerCase();
  const { hits, rawTerms, usedRerank } = await hybridSearchChunks(q, { limit: 40 });

  const bestBySession = new Map<string, {
    rankScore: number;
    score: number;
    snippet?: string;
    hit?: 'title' | 'content';
    matchType: 'fts' | 'vector' | 'hybrid' | 'memory';
    hitNodeId: string | null;
    matchedTerms: string[];
    sourceDate?: string;
    section?: string;
    reranked?: boolean;
    rerankScore?: number;
  }>();

  // 先把标题直接命中的会话放进来（走轻量 listSessionHeads，不深拷贝全库消息树）
  for (const s of listSessionHeads()) {
    if (String(s.title || '').toLowerCase().includes(lowerQ)) {
      bestBySession.set(s.id, {
        rankScore: usedRerank ? 0.85 : 0.05,
        score: 0.05,
        hit: 'title',
        matchType: 'fts',
        hitNodeId: null,
        matchedTerms: rawTerms,
        sourceDate: formatDateYmd(s.updatedAt),
        reranked: false,
      });
    }
  }

  for (const h of hits) {
    // 侧栏搜索以高召回为主（人眼一眼筛选）：真实 bge-reranker 对零字面重合短词（如「海边度假民宿」）
    // 常把正例排在第一但给 0.003~0.08 的绝对分；仅剔除「精排几乎为 0 且向量与词法双弱」的纯垃圾噪音
    if (
      usedRerank &&
      (h.rerankScore ?? 0) < 0.001 &&
      h.vecSim < 0.48 &&
      !h.strictHit &&
      h.lexCoverage < 0.25 &&
      !bestBySession.has(h.sessionId)
    ) {
      continue;
    }
    const rankScore = usedRerank ? (h.rerankScore ?? 0) : h.score;
    const prev = bestBySession.get(h.sessionId);
    if (!prev) {
      bestBySession.set(h.sessionId, {
        rankScore,
        score: h.score,
        snippet: h.snippet,
        hit: 'content',
        matchType: h.matchType,
        hitNodeId: h.nodeId,
        matchedTerms: h.matchedTerms,
        sourceDate: h.sourceDate,
        section: h.section,
        reranked: h.reranked,
        rerankScore: h.rerankScore,
      });
    } else if (prev.hit === 'title') {
      prev.rankScore = usedRerank
        ? Math.max(prev.rankScore, Math.min(1, rankScore + 0.15))
        : Math.max(prev.rankScore, h.score * 1.35);
      prev.score = Math.max(prev.score, h.score * 1.35);
      if (!prev.snippet) prev.snippet = h.snippet;
      if (!prev.hitNodeId && h.nodeId) prev.hitNodeId = h.nodeId;
      if (h.sourceDate) prev.sourceDate = h.sourceDate;
      if (h.section) prev.section = h.section;
      if (h.reranked) {
        prev.reranked = true;
        prev.rerankScore = h.rerankScore;
      }
      if (h.matchType === 'hybrid' || h.matchType === 'memory') prev.matchType = h.matchType;
    } else if (rankScore > prev.rankScore) {
      bestBySession.set(h.sessionId, {
        rankScore,
        score: h.score,
        snippet: h.snippet,
        hit: 'content',
        matchType: h.matchType,
        hitNodeId: h.nodeId,
        matchedTerms: h.matchedTerms,
        sourceDate: h.sourceDate,
        section: h.section,
        reranked: h.reranked,
        rerankScore: h.rerankScore,
      });
    }
  }

  const out: Array<Record<string, unknown>> = [];
  for (const [sid, info] of bestBySession.entries()) {
    const s = getSession(sid);
    if (!s) continue;
    const active = pathOf(s);
    out.push({
      id: s.id,
      title: s.title,
      model: s.model,
      updatedAt: s.updatedAt,
      count: active.filter((n) => n.role === 'user').length,
      hermesId: s.hermesId || null,
      hit: info.hit,
      snippet: info.snippet,
      matchType: info.matchType,
      hitNodeId: info.hitNodeId,
      matchedTerms: info.matchedTerms,
      sourceDate: info.sourceDate || formatDateYmd(s.updatedAt),
      section: info.section || '',
      reranked: !!info.reranked,
      rerankScore: info.rerankScore,
      score: info.rankScore,
    });
  }
  out.sort((a, b) => (Number(b.score || 0) - Number(a.score || 0)) || (Number(b.updatedAt || 0) - Number(a.updatedAt || 0)));
  return out;
}
