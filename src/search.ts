/**
 * Three-way deterministic search engine over the unified `memoryIndex` table (CONTRACT-V2 §4.2):
 *   - Channel 1 (`trigger`): Query-to-Query Int8 `triggerSlab` + `memory_fts(kind='trigger')`, pure `max(score)`, NO Reranker
 *   - Channel 2 (`content`): `memory_fts(kind='content')` BM25 + `contentSlab` Int8 -> RRF -> Chunk-to-Block
 *                            `s1 + 0.15*s2 + 0.02*s3` -> Block-level dual-anchor Cross-Encoder Rerank
 *   - Channel 3 (`entity`):  B-tree `idx_memoryIndex_entity` scan with `>30%` session DF circuit breaker & Per-Session Cap
 *
 * Also provides `hybridSearchChunks` and `searchSessionsHybrid` for Workbot's sidebar search & `/api/search`.
 */
import { getConfig, getDb, getSession, listSessionHeads } from './host.js';
import { errorMessage } from './errors.js';
import { extractBestSnippet, formatDateYmd, parseSearchQuery, tokenizeForIndex } from './tokenizer.js';
import {
  activeEmbeddingKey,
  embeddingConfigured,
  embedInputs,
  isMultimodalEmbeddingModel,
} from './embeddings.js';
import { isMultimodalRerankModel, rerankConfigured, rerankDocuments } from './reranker.js';
import { vectorSlab } from './vector-slab.js';
import { ensureMemoryIndexSchema, extractNodeFirstImage, getEntityDictionary } from './search-index.js';
import { getBlocksBatch } from './block-store.js';
import { normalizeEntityName } from './utils.js';
import type { BlockRecord, ChatNode, RerankDoc, RerankQuery } from './types.js';

const RRF_K = 60;
const RERANK_POOL_SIZE = 40;
const MAX_RERANK_DOC_CHARS = 750;
const DEFAULT_RERANK_FLOOR = 0.15;
const DEFAULT_VECTOR_FLOOR = 0.45;
const DEFAULT_RELATIVE_DROP_RATIO = 0.35;
const DEFAULT_TRIGGER_VECTOR_FLOOR = 0.62;
const TRIGGER_LEX_ASSISTED_FLOOR = 0.56;
const ENTITY_IDF_MAX_SESSION_RATIO = 0.30;

/* ---------- Query Embedding LRU Cache (1 embed per query shared across channels) ---------- */

const queryVecCache = new Map<string, { vec: Float32Array; ts: number }>();
const QUERY_CACHE_MAX = 64;
const QUERY_CACHE_TTL_MS = 10 * 60 * 1000;

export async function getQueryVector(
  query: string,
  signal?: AbortSignal,
  queryImage?: string | null,
): Promise<Float32Array | null> {
  if (!embeddingConfigured()) return null;
  const modelKey = activeEmbeddingKey();
  if (!modelKey) return null;
  const useImg = !!queryImage && isMultimodalEmbeddingModel();
  const imgTag = useImg ? `::img:${queryImage!.length}:${queryImage!.slice(-24)}` : '';
  const cacheKey = `${modelKey}::${query}${imgTag}`;
  const cached = queryVecCache.get(cacheKey);
  const now = Date.now();
  if (cached && now - cached.ts < QUERY_CACHE_TTL_MS) return cached.vec;

  try {
    const input = useImg ? { text: query, image: queryImage! } : query;
    const res = await embedInputs([input], { signal });
    const vec = res.vectors[0] || null;
    if (!vec) return null;
    if (queryVecCache.size >= QUERY_CACHE_MAX) {
      const oldest = queryVecCache.keys().next().value;
      if (oldest) queryVecCache.delete(oldest);
    }
    queryVecCache.set(cacheKey, { vec, ts: now });
    return vec;
  } catch (err) {
    console.warn('[search] 查询向量化降级为纯词法检索：', errorMessage(err));
    return null;
  }
}

export function clearQueryVectorCache(): void {
  queryVecCache.clear();
}

export function parseDateStartMs(ymd?: string | null): number | null {
  const s = String(ymd || '').trim();
  const m = s.match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!m) return null;
  const ms = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]), 0, 0, 0, 0).getTime();
  return Number.isFinite(ms) ? ms : null;
}

export function parseDateEndMs(ymd?: string | null): number | null {
  const s = String(ymd || '').trim();
  const m = s.match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!m) return null;
  const ms = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]), 23, 59, 59, 999).getTime();
  return Number.isFinite(ms) ? ms : null;
}

interface IndexRowBrief {
  id: string;
  blockId: string;
  sessionId: string;
  kind: string;
  text: string;
  isActive: boolean;
  createdAt: number;
}

function fetchIndexRowsByIds(ids: readonly string[]): Map<string, IndexRowBrief> {
  const out = new Map<string, IndexRowBrief>();
  const uniq = [...new Set(ids.filter(Boolean))];
  if (!uniq.length) return out;
  const db = getDb();
  if (db.kind === 'sqlite' && db.queryRaw) {
    for (let i = 0; i < uniq.length; i += 200) {
      const slice = uniq.slice(i, i + 200);
      const ph = slice.map(() => '?').join(',');
      const rows = db.queryRaw(
        `SELECT id, blockId, sessionId, kind, text, isActive, createdAt FROM memoryIndex WHERE id IN (${ph})`,
        ...slice,
      ) as Array<Record<string, unknown>>;
      for (const r of rows) {
        out.set(String(r.id), {
          id: String(r.id),
          blockId: String(r.blockId),
          sessionId: String(r.sessionId),
          kind: String(r.kind),
          text: String(r.text || ''),
          isActive: r.isActive !== 0 && r.isActive !== false,
          createdAt: Number(r.createdAt || 0) || 0,
        });
      }
    }
    return out;
  }
  for (const id of uniq) {
    const r = db.get('memoryIndex', { id }) as Record<string, unknown> | null;
    if (!r) continue;
    out.set(String(r.id), {
      id: String(r.id),
      blockId: String(r.blockId),
      sessionId: String(r.sessionId),
      kind: String(r.kind),
      text: String(r.text || ''),
      isActive: r.isActive !== 0 && r.isActive !== false,
      createdAt: Number(r.createdAt || 0) || 0,
    });
  }
  return out;
}

/** Run FTS5 BM25 on `memory_fts` filtered by `kind` (with pure-JS fallback on FileEngine). */
function ftsSearchIndexKind(
  kind: 'content' | 'trigger',
  query: string,
  opts: {
    limit: number;
    excludeBlockIds?: ReadonlySet<string> | null;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
  },
): Array<{ indexId: string; blockId: string; sessionId: string; bm25: number; strict: boolean; lexCoverage: number; matchedTerms: number }> {
  const parsed = parseSearchQuery(query);
  const terms = (parsed.bm25Terms.length ? parsed.bm25Terms : parsed.rawTerms)
    .map((t) => t.toLowerCase())
    .filter(Boolean);
  const allowed = opts.allowedSessionIds ?? null;
  if (allowed && allowed.size === 0) return [];
  const excludeBlocks = opts.excludeBlockIds && opts.excludeBlockIds.size ? opts.excludeBlockIds : null;

  const db = getDb();
  const hasFts = ensureMemoryIndexSchema(db);
  const out: Array<{ indexId: string; blockId: string; sessionId: string; bm25: number; strict: boolean; lexCoverage: number; matchedTerms: number }> = [];
  const seen = new Set<string>();

  if (hasFts && db.queryRaw && (parsed.strictFts || parsed.relaxedFts)) {
    const runExpr = (expr: string, strict: boolean) => {
      if (!expr) return;
      try {
        const where = ['memory_fts MATCH ?', 'kind = ?'];
        const params: unknown[] = [expr, kind];
        if (opts.excludeSessionId) {
          where.push('session_id != ?');
          params.push(opts.excludeSessionId);
        }
        if (allowed && allowed.size > 0 && allowed.size <= 300) {
          const list = [...allowed];
          where.push(`session_id IN (${list.map(() => '?').join(',')})`);
          params.push(...list);
        }
        params.push(opts.limit * 3);
        const rows = db.queryRaw!(
          `SELECT index_id, block_id, session_id, bm25(memory_fts) AS rank FROM memory_fts WHERE ${where.join(' AND ')} ORDER BY rank LIMIT ?`,
          ...params,
        ) as Array<{ index_id: string; block_id: string; session_id: string; rank: number }>;

        for (const r of rows) {
          if (out.length >= opts.limit) break;
          if (seen.has(r.index_id)) continue;
          if (excludeBlocks && excludeBlocks.has(r.block_id)) continue;
          if (allowed && !allowed.has(r.session_id)) continue;
          seen.add(r.index_id);
          out.push({
            indexId: r.index_id,
            blockId: r.block_id,
            sessionId: r.session_id,
            bm25: Math.max(0.01, -Number(r.rank || 0)),
            strict,
            lexCoverage: strict ? 1 : 0,
            matchedTerms: strict ? terms.length : 0,
          });
        }
      } catch { /* ignore malformed FTS */ }
    };

    if (parsed.strictFts) runExpr(parsed.strictFts, true);
    if (out.length < opts.limit && parsed.relaxedFts) runExpr(parsed.relaxedFts, false);

    // Fill exact lexical coverage from index text so gates work identically across FTS & fallback
    if (out.length && terms.length) {
      const rowMap = fetchIndexRowsByIds(out.map((x) => x.indexId));
      const filtered: typeof out = [];
      for (const h of out) {
        const row = rowMap.get(h.indexId);
        if (!row || !row.isActive) continue;
        const lower = row.text.toLowerCase();
        let matched = 0;
        for (const t of terms) if (lower.includes(t)) matched += 1;
        h.matchedTerms = matched;
        h.lexCoverage = matched / terms.length;
        filtered.push(h);
      }
      return filtered;
    }
    return out;
  }

  // Non-SQLite fallback (FileEngine)
  const qToks = tokenizeForIndex(query, 64).split(/\s+/).filter((t) => t.length >= 2);
  const needleTerms = terms.length ? terms : qToks;
  if (!needleTerms.length) return [];

  const allRows = ((db.all('memoryIndex') as Array<Record<string, unknown>>) || [])
    .filter((r) => r.kind === kind && r.isActive !== 0 && r.isActive !== false);
  for (const r of allRows) {
    const bid = String(r.blockId || '');
    const sid = String(r.sessionId || '');
    if (excludeBlocks && excludeBlocks.has(bid)) continue;
    if (opts.excludeSessionId && sid === opts.excludeSessionId) continue;
    if (allowed && !allowed.has(sid)) continue;
    const lower = String(r.text || '').toLowerCase();
    let matched = 0;
    for (const t of needleTerms) if (lower.includes(t)) matched += 1;
    if (matched === 0) continue;
    out.push({
      indexId: String(r.id),
      blockId: bid,
      sessionId: sid,
      bm25: matched / needleTerms.length,
      strict: matched === needleTerms.length,
      lexCoverage: matched / needleTerms.length,
      matchedTerms: matched,
    });
  }
  out.sort((a, b) => Number(b.strict) - Number(a.strict) || b.bm25 - a.bm25);
  return out.slice(0, opts.limit);
}

/* ---------- Channel 1: Trigger Search (Query-to-Query, Pure Max, NO Reranker) ---------- */

export interface TriggerChannelHit {
  blockId: string;
  sessionId: string;
  score: number;
  vecSim: number;
  lexCoverage: number;
  matchedTriggerText: string; // Internal debug attribution ONLY — never injected to LLM
}

export function searchTriggerChannel(
  query: string,
  queryVec: Float32Array | null,
  opts?: {
    limit?: number;
    excludeBlockIds?: ReadonlySet<string> | null;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
    dateFromTs?: number | null;
    dateToTs?: number | null;
  },
): TriggerChannelHit[] {
  const cfg = getConfig();
  const limit = Math.max(1, Math.min(8, opts?.limit ?? 3));
  const vecFloor = typeof cfg.triggerVectorFloor === 'number' && Number.isFinite(cfg.triggerVectorFloor)
    ? cfg.triggerVectorFloor
    : DEFAULT_TRIGGER_VECTOR_FLOOR;
  const lexAssistedFloor = Math.max(0.42, vecFloor - (DEFAULT_TRIGGER_VECTOR_FLOOR - TRIGGER_LEX_ASSISTED_FLOOR));

  const ftsHits = ftsSearchIndexKind('trigger', query, {
    limit: 24,
    excludeBlockIds: opts?.excludeBlockIds,
    excludeSessionId: opts?.excludeSessionId,
    allowedSessionIds: opts?.allowedSessionIds,
  });
  const ftsByIndexId = new Map(ftsHits.map((h) => [h.indexId, h]));

  const modelKey = queryVec ? activeEmbeddingKey() : '';
  const vecHits = queryVec && modelKey
    ? vectorSlab.searchTopK(queryVec, {
        kind: 'trigger',
        modelKey,
        topK: 24,
        minSim: lexAssistedFloor,
        excludeBlockIds: opts?.excludeBlockIds,
        excludeSessionId: opts?.excludeSessionId,
        allowedSessionIds: opts?.allowedSessionIds,
        dateFromTs: opts?.dateFromTs,
        dateToTs: opts?.dateToTs,
      })
    : [];

  const candidateIds = new Set<string>();
  for (const h of vecHits) candidateIds.add(h.indexId);
  for (const h of ftsHits) candidateIds.add(h.indexId);
  if (!candidateIds.size) return [];

  const rows = fetchIndexRowsByIds([...candidateIds]);
  const vecMap = new Map(vecHits.map((h) => [h.indexId, h.sim]));

  // Pure max(score) per blockId (triggers on one block represent orthogonal future scenarios)
  const bestByBlock = new Map<string, TriggerChannelHit>();
  for (const id of candidateIds) {
    const row = rows.get(id);
    if (!row || !row.isActive || row.kind !== 'trigger') continue;
    if (opts?.dateFromTs && row.createdAt > 0 && row.createdAt < opts.dateFromTs) continue;
    if (opts?.dateToTs && row.createdAt > 0 && row.createdAt > opts.dateToTs) continue;

    const vecSim = vecMap.get(id) ?? 0;
    const fts = ftsByIndexId.get(id);
    const lexCov = fts?.lexCoverage ?? 0;
    const matchedTerms = fts?.matchedTerms ?? 0;

    let admitted = false;
    let score = 0;
    if (queryVec) {
      if (vecSim >= vecFloor) {
        admitted = true;
        score = vecSim;
      } else if (vecSim >= lexAssistedFloor && matchedTerms >= 1 && lexCov >= 0.25) {
        admitted = true;
        score = vecSim + 0.04;
      }
    } else {
      // Zero-vector pure FTS fallback: strict lexical coverage gate
      if ((fts?.strict && matchedTerms >= 2) || (lexCov >= 0.45 && matchedTerms >= 2)) {
        admitted = true;
        score = lexCov;
      }
    }
    if (!admitted) continue;

    const prev = bestByBlock.get(row.blockId);
    if (!prev || score > prev.score) {
      bestByBlock.set(row.blockId, {
        blockId: row.blockId,
        sessionId: row.sessionId,
        score: Number(score.toFixed(6)),
        vecSim: Number(vecSim.toFixed(4)),
        lexCoverage: Number(lexCov.toFixed(4)),
        matchedTriggerText: row.text,
      });
    }
  }

  return [...bestByBlock.values()]
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);
}

/* ---------- Channel 2: Content Search (BM25 + Int8 -> RRF -> s1+0.15s2+0.02s3 -> Block Rerank) ---------- */

export interface ContentChannelHit {
  blockId: string;
  sessionId: string;
  sessionTitle: string;
  createdAt: number;
  sourceDate: string;
  score: number;
  vecSim: number;
  vecS2: number;
  bm25: number;
  rrfScore: number;
  lexCoverage: number;
  matchedTerms: number;
  strictHit: boolean;
  reranked: boolean;
  rerankScore?: number;
  matchType: 'fts' | 'vector' | 'hybrid';
  hitText: string;
  snippet: string;
  supersededBy: string | null;
}

/** Assemble a Block-level dual-anchor document (<=750 chars, optional visual image) for Cross-Encoder Reranking. */
function buildBlockRerankDoc(
  blk: BlockRecord,
  hitText: string,
  sessCache: Map<string, { title: string; nodeById: Map<string, ChatNode> }>,
  allowMultimodal: boolean,
): RerankDoc {
  let view = sessCache.get(blk.sessionId);
  if (!view) {
    const s = getSession(blk.sessionId);
    const nodeById = new Map<string, ChatNode>();
    for (const n of s?.nodes || []) nodeById.set(n.id, n);
    view = { title: s?.title || '新对话', nodeById };
    sessCache.set(blk.sessionId, view);
  }
  const uNode = blk.userNodeId ? view.nodeById.get(blk.userNodeId) : undefined;
  const qText = uNode ? String(uNode.content || '').trim() : '';
  const aText = blk.assistantNodeId ? String(view.nodeById.get(blk.assistantNodeId)?.content || '').trim() : '';
  const dateTag = formatDateYmd(blk.createdAt) || '';
  const prefix = `[${view.title}${dateTag ? ` · ${dateTag}` : ''}]`;

  const visualHint = hitText.startsWith('[图片]') ? hitText : '';
  let docText: string;
  if (qText.length + aText.length + visualHint.length + prefix.length + 20 <= MAX_RERANK_DOC_CHARS) {
    const body = [qText ? `Q: ${qText}` : '', visualHint, aText ? `A: ${aText}` : ''].filter(Boolean).join('\n');
    docText = `${prefix}\n${body}`;
  } else {
    const qAnchor = qText ? `Q: ${qText.slice(0, 200)}${qText.length > 200 ? '…' : ''}` : '';
    const remain = Math.max(240, MAX_RERANK_DOC_CHARS - prefix.length - qAnchor.length - 12);
    const primary = hitText.length > remain ? `${hitText.slice(0, remain - 1)}…` : hitText;
    const combined = qAnchor && !primary.includes(qText.slice(0, 36))
      ? `${prefix}\n${qAnchor}\n${primary}`
      : `${prefix}\n${primary}`;
    docText = combined.length > MAX_RERANK_DOC_CHARS
      ? `${combined.slice(0, MAX_RERANK_DOC_CHARS - 1)}…`
      : combined;
  }

  if (allowMultimodal) {
    const img = extractNodeFirstImage(uNode);
    if (img) return { text: docText, image: img.image };
  }
  return docText;
}

export async function searchContentChannel(
  query: string,
  queryVec: Float32Array | null,
  opts?: {
    limit?: number;
    excludeBlockIds?: ReadonlySet<string> | null;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
    dateFromTs?: number | null;
    dateToTs?: number | null;
    useRerank?: boolean;
    applyGate?: boolean;
    queryImage?: string | null;
    signal?: AbortSignal;
  },
): Promise<{ hits: ContentChannelHit[]; usedVector: boolean; usedRerank: boolean }> {
  const q = String(query || '').trim();
  if (!q) return { hits: [], usedVector: false, usedRerank: false };
  const allowed = opts?.allowedSessionIds ?? null;
  if (allowed && allowed.size === 0) return { hits: [], usedVector: false, usedRerank: false };

  const cfg = getConfig();
  const limit = Math.max(1, Math.min(48, opts?.limit ?? 12));
  const parsed = parseSearchQuery(q);

  // 1. Coarse dual recall: BM25 Top-48 + Int8 Vector Top-48
  const ftsHits = ftsSearchIndexKind('content', q, {
    limit: 48,
    excludeBlockIds: opts?.excludeBlockIds,
    excludeSessionId: opts?.excludeSessionId,
    allowedSessionIds: opts?.allowedSessionIds,
  });

  const modelKey = queryVec ? activeEmbeddingKey() : '';
  const vecHits = queryVec && modelKey
    ? vectorSlab.searchTopK(queryVec, {
        kind: 'content',
        modelKey,
        topK: 48,
        minSim: 0.25,
        excludeBlockIds: opts?.excludeBlockIds,
        excludeSessionId: opts?.excludeSessionId,
        allowedSessionIds: opts?.allowedSessionIds,
        dateFromTs: opts?.dateFromTs,
        dateToTs: opts?.dateToTs,
        maxPerSession: 4,
      })
    : [];
  const usedVector = Boolean(queryVec && modelKey && vecHits.length > 0);

  // 2. RRF fusion (k = 60) at chunk level
  const chunkScores = new Map<string, {
    indexId: string;
    blockId: string;
    sessionId: string;
    rrf: number;
    bm25: number;
    vecSim: number;
    lexCoverage: number;
    matchedTerms: number;
    strict: boolean;
    hasFts: boolean;
    hasVec: boolean;
  }>();

  ftsHits.forEach((h, rank) => {
    const contrib = 1 / (RRF_K + rank + 1);
    chunkScores.set(h.indexId, {
      indexId: h.indexId,
      blockId: h.blockId,
      sessionId: h.sessionId,
      rrf: contrib + (h.strict ? 0.004 : 0),
      bm25: h.bm25,
      vecSim: 0,
      lexCoverage: h.lexCoverage,
      matchedTerms: h.matchedTerms,
      strict: h.strict,
      hasFts: true,
      hasVec: false,
    });
  });

  vecHits.forEach((h, rank) => {
    const contrib = 1 / (RRF_K + rank + 1);
    const prev = chunkScores.get(h.indexId);
    if (prev) {
      prev.rrf += contrib;
      prev.vecSim = Math.max(prev.vecSim, h.sim);
      prev.hasVec = true;
    } else {
      chunkScores.set(h.indexId, {
        indexId: h.indexId,
        blockId: h.blockId,
        sessionId: h.sessionId,
        rrf: contrib,
        bm25: 0,
        vecSim: h.sim,
        lexCoverage: 0,
        matchedTerms: 0,
        strict: false,
        hasFts: false,
        hasVec: true,
      });
    }
  });

  if (!chunkScores.size) return { hits: [], usedVector, usedRerank: false };

  const rowMap = fetchIndexRowsByIds([...chunkScores.keys()]);

  // 3. Chunk -> Block aggregation using diminishing MaxP: BlockScore = s1 + 0.15*s2 + 0.02*s3 (NEVER average!)
  const chunksByBlock = new Map<string, Array<{
    score: number;
    bm25: number;
    vecSim: number;
    lexCoverage: number;
    matchedTerms: number;
    strict: boolean;
    hasFts: boolean;
    hasVec: boolean;
    row: IndexRowBrief;
  }>>();

  for (const cs of chunkScores.values()) {
    const row = rowMap.get(cs.indexId);
    if (!row || !row.isActive || row.kind !== 'content') continue;
    if (opts?.dateFromTs && row.createdAt > 0 && row.createdAt < opts.dateFromTs) continue;
    if (opts?.dateToTs && row.createdAt > 0 && row.createdAt > opts.dateToTs) continue;
    let arr = chunksByBlock.get(row.blockId);
    if (!arr) {
      arr = [];
      chunksByBlock.set(row.blockId, arr);
    }
    arr.push({
      score: cs.rrf,
      bm25: cs.bm25,
      vecSim: cs.vecSim,
      lexCoverage: cs.lexCoverage,
      matchedTerms: cs.matchedTerms,
      strict: cs.strict,
      hasFts: cs.hasFts,
      hasVec: cs.hasVec,
      row,
    });
  }

  if (!chunksByBlock.size) return { hits: [], usedVector, usedRerank: false };

  const blockMetaMap = getBlocksBatch([...chunksByBlock.keys()]);
  const sessCache = new Map<string, { title: string; nodeById: Map<string, ChatNode> }>();
  const getSessTitle = (sid: string) => {
    let v = sessCache.get(sid);
    if (!v) {
      const s = getSession(sid);
      const nodeById = new Map<string, ChatNode>();
      for (const n of s?.nodes || []) nodeById.set(n.id, n);
      v = { title: s?.title || '新对话', nodeById };
      sessCache.set(sid, v);
    }
    return v.title;
  };

  const aggregated: ContentChannelHit[] = [];
  for (const [blockId, list] of chunksByBlock.entries()) {
    const blk = blockMetaMap.get(blockId);
    if (!blk || !blk.isActive) continue;
    list.sort((a, b) => b.score - a.score);
    const s1 = list[0]?.score ?? 0;
    const s2 = list[1]?.score ?? 0;
    const s3 = list[2]?.score ?? 0;
    const blockScore = s1 + 0.15 * s2 + 0.02 * s3;
    const top = list[0];
    const vecSorted = list.map((x) => x.vecSim).sort((a, b) => b - a);
    const maxVec = vecSorted[0] ?? 0;
    const vecS2 = vecSorted[1] ?? 0;
    const maxBm25 = Math.max(...list.map((x) => x.bm25));
    const maxLex = Math.max(...list.map((x) => x.lexCoverage));
    const maxMatched = Math.max(...list.map((x) => x.matchedTerms));
    const anyStrict = list.some((x) => x.strict);
    const anyFts = list.some((x) => x.hasFts);
    const anyVec = list.some((x) => x.hasVec);
    const matchType: 'fts' | 'vector' | 'hybrid' = anyFts && anyVec ? 'hybrid' : anyVec ? 'vector' : 'fts';

    aggregated.push({
      blockId,
      sessionId: blk.sessionId,
      sessionTitle: getSessTitle(blk.sessionId),
      createdAt: blk.createdAt,
      sourceDate: formatDateYmd(blk.createdAt) || '',
      score: Number(blockScore.toFixed(6)),
      vecSim: Number(maxVec.toFixed(4)),
      vecS2: Number(vecS2.toFixed(4)),
      bm25: Number(maxBm25.toFixed(4)),
      rrfScore: Number(blockScore.toFixed(6)),
      lexCoverage: Number(maxLex.toFixed(4)),
      matchedTerms: maxMatched,
      strictHit: anyStrict,
      reranked: false,
      matchType,
      hitText: top.row.text,
      snippet: extractBestSnippet(top.row.text, [...parsed.rawTerms, ...parsed.bm25Terms], 110),
      supersededBy: blk.supersededBy,
    });
  }

  aggregated.sort((a, b) => (b.score - a.score) || (b.createdAt - a.createdAt));

  // 4. Block-level Cross-Encoder Rerank on Top-40 candidates (supports multimodal Qwen3-VL-Reranker)
  let usedRerank = false;
  if (opts?.useRerank !== false && rerankConfigured() && aggregated.length > 0) {
    const pool = aggregated.slice(0, RERANK_POOL_SIZE);
    const allowMultimodal = isMultimodalRerankModel();
    const docs = pool.map((h) => {
      const blk = blockMetaMap.get(h.blockId)!;
      return buildBlockRerankDoc(blk, h.hitText, sessCache, allowMultimodal);
    });
    const rerankQuery: RerankQuery = (allowMultimodal && opts?.queryImage)
      ? { text: q, image: opts.queryImage }
      : q;
    const reranked = await rerankDocuments(rerankQuery, docs, { signal: opts?.signal, topN: pool.length });
    if (reranked && reranked.length) {
      usedRerank = true;
      for (const item of reranked) {
        const hit = pool[item.index];
        if (!hit) continue;
        hit.reranked = true;
        const exactLexFloor = hit.strictHit && hit.lexCoverage >= 0.8 ? 0.04 : 0;
        hit.rerankScore = Number(Math.min(1, item.score + exactLexFloor).toFixed(6));
      }
      pool.sort((a, b) => {
        const diff = (b.rerankScore ?? 0) - (a.rerankScore ?? 0);
        if (Math.abs(diff) > 0.005) return diff;
        return b.score - a.score;
      });
      aggregated.splice(0, pool.length, ...pool);
    }
  }

  // 5. Model-agnostic gate (when called from turn recall)
  if (opts?.applyGate === false) {
    return { hits: aggregated.slice(0, limit), usedVector, usedRerank };
  }

  const rerankFloor = typeof cfg.rerankFloor === 'number' && Number.isFinite(cfg.rerankFloor)
    ? cfg.rerankFloor
    : DEFAULT_RERANK_FLOOR;
  const vectorFloor = typeof cfg.vectorFloor === 'number' && Number.isFinite(cfg.vectorFloor)
    ? cfg.vectorFloor
    : DEFAULT_VECTOR_FLOOR;
  const relativeDropRatio = typeof cfg.relativeDropRatio === 'number' && Number.isFinite(cfg.relativeDropRatio)
    ? Math.max(0.05, Math.min(0.95, cfg.relativeDropRatio))
    : DEFAULT_RELATIVE_DROP_RATIO;

  const topRerank = usedRerank ? (aggregated[0]?.rerankScore ?? 0) : 0;
  const topVec = usedVector ? Math.max(...aggregated.map((h) => h.vecSim)) : 0;
  const gated: ContentChannelHit[] = [];

  for (const h of aggregated) {
    const anchored = gated.length > 0;
    let pass = false;
    if (usedRerank) {
      const rr = h.rerankScore ?? 0;
      if (rr >= rerankFloor) pass = true;
      else if (anchored && rr >= Math.max(0.01, topRerank * relativeDropRatio)) pass = true;
    } else if (usedVector) {
      if (h.strictHit) pass = true;
      else if (h.vecSim >= vectorFloor + 0.08) pass = true;
      else if (h.vecSim >= vectorFloor && h.lexCoverage >= 0.25) pass = true;
      else if (anchored && h.vecSim >= Math.max(vectorFloor, topVec * (1 - relativeDropRatio))) pass = true;
      else if (h.lexCoverage >= 0.4) pass = true;
    } else {
      if (h.strictHit) pass = true;
      else if (parsed.contentTermCount <= 1) pass = h.lexCoverage > 0;
      else pass = h.matchedTerms >= 2 && h.lexCoverage >= 0.3;
    }
    if (pass) {
      gated.push(h);
      if (gated.length >= limit) break;
    }
  }

  return { hits: gated, usedVector, usedRerank };
}

/* ---------- Channel 3: Entity B-tree Search (with >30% Session DF Circuit Breaker & Per-Session Cap) ---------- */

export interface EntityChannelHit {
  blockId: string;
  sessionId: string;
  entity: string;
  dfRatio: number;
  createdAt: number;
}

/** Detect high-specificity known entities mentioned in `query`, applying the >30% IDF breaker. */
export function matchEntitiesInQuery(query: string, explicitEntity?: string | null): string[] {
  const dict = getEntityDictionary();
  const matched: string[] = [];
  const seen = new Set<string>();

  if (explicitEntity && explicitEntity.trim()) {
    const norm = normalizeEntityName(explicitEntity);
    if (norm) {
      matched.push(norm);
      seen.add(norm);
    }
  }

  const lowerQ = String(query || '').toLowerCase();
  if (!lowerQ || !dict.entitiesByLenDesc.length) return matched;

  const isAsciiWord = (s: string) => /^[a-z0-9_.-]+$/.test(s);
  const hasBoundaryMatch = (hay: string, needle: string): boolean => {
    const idx = hay.indexOf(needle);
    if (idx < 0) return false;
    if (!isAsciiWord(needle)) return true;
    const before = idx > 0 ? hay[idx - 1] : ' ';
    const after = idx + needle.length < hay.length ? hay[idx + needle.length] : ' ';
    return !/[a-z0-9]/i.test(before) && !/[a-z0-9]/i.test(after);
  };

  for (const ent of dict.entitiesByLenDesc) {
    if (seen.has(ent)) continue;
    if (!hasBoundaryMatch(lowerQ, ent)) continue;
    // IDF circuit breaker: if an entity appears in >30% of sessions (when >=4 sessions exist), skip entity fast-pull
    const df = dict.sessionDfByEntity.get(ent) || 0;
    if (dict.totalSessions >= 4 && df / dict.totalSessions > ENTITY_IDF_MAX_SESSION_RATIO) {
      continue;
    }
    seen.add(ent);
    matched.push(ent);
    if (matched.length >= 4) break;
  }
  return matched;
}

export function searchEntityChannel(
  query: string,
  opts?: {
    explicitEntity?: string | null;
    limit?: number;
    maxPerSession?: number;
    excludeBlockIds?: ReadonlySet<string> | null;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
    dateFromTs?: number | null;
    dateToTs?: number | null;
  },
): { entities: string[]; hits: EntityChannelHit[] } {
  const allowed = opts?.allowedSessionIds ?? null;
  if (allowed && allowed.size === 0) return { entities: [], hits: [] };

  const entities = matchEntitiesInQuery(query, opts?.explicitEntity);
  if (!entities.length) return { entities: [], hits: [] };

  const limit = Math.max(1, Math.min(30, opts?.limit ?? 12));
  const maxPerSession = Math.max(1, Math.min(8, opts?.maxPerSession ?? 2));
  const excludeBlocks = opts?.excludeBlockIds && opts.excludeBlockIds.size ? opts.excludeBlockIds : null;
  const db = getDb();

  const rawHits: EntityChannelHit[] = [];
  const seenBlocks = new Set<string>();
  const dict = getEntityDictionary();

  for (const ent of entities) {
    const dfRatio = dict.totalSessions > 0 ? (dict.sessionDfByEntity.get(ent) || 0) / dict.totalSessions : 0;
    let rows: Array<{ blockId: string; sessionId: string; createdAt: number }> = [];
    if (db.kind === 'sqlite' && db.queryRaw) {
      rows = db.queryRaw(
        "SELECT blockId, sessionId, createdAt FROM memoryIndex WHERE kind = 'entity' AND text = ? AND isActive = 1 ORDER BY createdAt DESC LIMIT ?",
        ent,
        limit * 4,
      ) as Array<{ blockId: string; sessionId: string; createdAt: number }>;
    } else {
      rows = ((db.all('memoryIndex') as Array<Record<string, unknown>>) || [])
        .filter((r) => r.kind === 'entity' && r.text === ent && r.isActive !== 0 && r.isActive !== false)
        .map((r) => ({
          blockId: String(r.blockId),
          sessionId: String(r.sessionId),
          createdAt: Number(r.createdAt || 0) || 0,
        }))
        .sort((a, b) => b.createdAt - a.createdAt);
    }

    for (const r of rows) {
      if (seenBlocks.has(r.blockId)) continue;
      if (excludeBlocks && excludeBlocks.has(r.blockId)) continue;
      if (opts?.excludeSessionId && r.sessionId === opts.excludeSessionId) continue;
      if (allowed && !allowed.has(r.sessionId)) continue;
      if (opts?.dateFromTs && r.createdAt > 0 && r.createdAt < opts.dateFromTs) continue;
      if (opts?.dateToTs && r.createdAt > 0 && r.createdAt > opts.dateToTs) continue;
      seenBlocks.add(r.blockId);
      rawHits.push({ blockId: r.blockId, sessionId: r.sessionId, entity: ent, dfRatio, createdAt: r.createdAt });
    }
  }

  // Per-Session Cap so a single long session doesn't crowd out cross-session records
  rawHits.sort((a, b) => b.createdAt - a.createdAt);
  const perSess = new Map<string, number>();
  const capped: EntityChannelHit[] = [];
  for (const h of rawHits) {
    const used = perSess.get(h.sessionId) || 0;
    if (used >= maxPerSession) continue;
    perSess.set(h.sessionId, used + 1);
    capped.push(h);
    if (capped.length >= limit) break;
  }
  return { entities, hits: capped };
}

/* ---------- Host Sidebar Search & `/api/search` Helpers ---------- */

export async function hybridSearchChunks(
  query: string,
  opts?: {
    limit?: number;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
    dateFrom?: string | null;
    dateTo?: string | null;
    useRerank?: boolean;
    sortBy?: 'relevance' | 'time_asc' | 'time_desc';
    signal?: AbortSignal;
  },
) {
  const q = String(query || '').trim();
  const limit = Math.max(1, Math.min(50, opts?.limit ?? 10));
  if (!q) return { hits: [], usedVector: false, usedRerank: false };
  const queryVec = await getQueryVector(q, opts?.signal);
  const res = await searchContentChannel(q, queryVec, {
    limit,
    excludeSessionId: opts?.excludeSessionId,
    allowedSessionIds: opts?.allowedSessionIds,
    dateFromTs: parseDateStartMs(opts?.dateFrom),
    dateToTs: parseDateEndMs(opts?.dateTo),
    useRerank: opts?.useRerank,
    applyGate: false,
    signal: opts?.signal,
  });
  const hits = [...res.hits];
  if (opts?.sortBy === 'time_asc') hits.sort((a, b) => a.createdAt - b.createdAt);
  else if (opts?.sortBy === 'time_desc') hits.sort((a, b) => b.createdAt - a.createdAt);
  return { hits, usedVector: res.usedVector, usedRerank: res.usedRerank };
}

export async function searchSessionsHybrid(query: string, opts?: { limit?: number }) {
  const q = String(query || '').trim();
  const limit = Math.max(1, Math.min(50, opts?.limit ?? 20));
  if (!q) return [];
  const lowerQ = q.toLowerCase();
  const parsed = parseSearchQuery(q);
  const matchedTerms = (parsed.rawTerms.length ? parsed.rawTerms : parsed.bm25Terms).slice(0, 8);
  const { hits: rawHits, usedRerank } = await hybridSearchChunks(q, { limit: 40 });
  const hasStrictHit = rawHits.some((h) => h.strictHit);
  const hits = hasStrictHit
    ? rawHits.filter((h) => h.strictHit || h.matchType !== 'fts' || (h.reranked && (h.rerankScore ?? 0) >= 0.35))
    : rawHits;

  const bestBySession = new Map<string, {
    id: string;
    title: string;
    updatedAt: number;
    snippet: string;
    rankScore: number;
    matchType: string;
    hitBlockId?: string;
    hitNodeId?: string;
    matchedTerms: string[];
    sourceDate?: string;
    reranked?: boolean;
    rerankScore?: number;
  }>();

  // Direct session title matches always get a clean anchor
  for (const s of listSessionHeads()) {
    if (s.title && s.title.toLowerCase().includes(lowerQ)) {
      bestBySession.set(s.id, {
        id: s.id,
        title: s.title,
        updatedAt: s.updatedAt,
        snippet: s.title,
        rankScore: usedRerank ? 0.85 : 0.05,
        matchType: 'title',
        matchedTerms,
        sourceDate: formatDateYmd(s.updatedAt),
        reranked: false,
      });
    }
  }

  for (const h of hits) {
    const rankScore = usedRerank ? (h.rerankScore ?? 0) : h.score;
    const prev = bestBySession.get(h.sessionId);
    if (!prev || rankScore > prev.rankScore) {
      bestBySession.set(h.sessionId, {
        id: h.sessionId,
        title: h.sessionTitle,
        updatedAt: h.createdAt,
        snippet: h.snippet,
        rankScore,
        matchType: h.matchType,
        hitBlockId: h.blockId,
        hitNodeId: h.blockId,
        matchedTerms,
        sourceDate: h.sourceDate,
        reranked: h.reranked,
        rerankScore: h.rerankScore,
      });
    } else if (!prev.hitNodeId) {
      prev.hitBlockId = h.blockId;
      prev.hitNodeId = h.blockId;
    }
  }

  return [...bestBySession.values()]
    .sort((a, b) => b.rankScore - a.rankScore || b.updatedAt - a.updatedAt)
    .slice(0, limit);
}
