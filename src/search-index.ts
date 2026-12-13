/**
 * Unified write-through search index for `memoryIndex` + `memory_fts` (CONTRACT-V2 §3.2 & §4.1).
 *
 * Single derived index table holding all 3 orthogonal index kinds:
 *   - `content`: ~560-char dialogue slices (FTS5 + Int8 contentSlab)
 *   - `trigger`: query-space future-scenario cues (FTS5 + isolated Int8 triggerSlab)
 *   - `entity`:  normalized high-specificity entity names (B-tree index only, zero FTS5/vector)
 *
 * Also maintains a lightweight in-memory entity dictionary with session document frequency (DF)
 * for `<1ms` entity matching and the `>30%` IDF circuit breaker.
 */
import { getDb, getMemoryHost, exportSessions, getSession, onSessionChange, onSessionDrop, onSurfaceChange, pathOf } from './host.js';
import { errorMessage } from './errors.js';
import { buildContextualPrefix, chunkTextWithMeta, tokenizeForIndex } from './tokenizer.js';
import {
  activeEmbeddingKey,
  embeddingConfigured,
  embedInputs,
  getEmbeddingConfig,
  isMultimodalEmbeddingModel,
  packInt8Vec,
} from './embeddings.js';
import { getRerankConfig, isMultimodalRerankModel, rerankConfigured } from './reranker.js';
import { deleteFeedbackForSession, deleteFeedbackForUserNodes, ensureFeedbackSchema } from './feedback-store.js';
import { getStoredVecModel, setStoredVecModel, vectorSlab } from './vector-slab.js';
import {
  backfillAttachmentFts,
  ensureBlockStoreSchema,
  getBlock,
  removeNodesCascade,
  removeSessionCascade,
  saveBlockAttachment,
  syncSessionBlocks,
} from './block-store.js';
import type { MemoryDb } from './host.js';
import type { BlockRecord, ChatNode, ChatNodeFileLike, EmbedInput, MemoryIndexKind, SessionTree } from './types.js';

/** Extract the first inline image data URI (if any) from a user ChatNode's files list. */
export function extractNodeFirstImage(node?: ChatNode | null): { image: string; name: string } | null {
  const files = node?.files;
  if (!Array.isArray(files) || !files.length) return null;
  for (const raw of files) {
    const f = raw as ChatNodeFileLike;
    if (!f || typeof f !== 'object') continue;
    const img = typeof f.image === 'string' ? f.image.trim() : '';
    if (img && (/^data:image\//i.test(img) || /^https?:\/\//i.test(img))) {
      return { image: img, name: String(f.name || 'image').slice(0, 120) };
    }
  }
  return null;
}

const memoryFtsReadyDbs = new WeakSet<object>();
const wiredHosts = new WeakSet<object>();

export function ensureMemoryIndexSchema(db: MemoryDb = getDb()): boolean {
  if (db.kind !== 'sqlite' || !db.exec || !db.runRaw || !db.queryRaw) return false;
  if (memoryFtsReadyDbs.has(db as unknown as object)) return true;
  try {
    db.exec(
      "CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(index_id UNINDEXED, block_id UNINDEXED, session_id UNINDEXED, kind UNINDEXED, tokens, tokenize='unicode61 remove_diacritics 2')",
    );
    memoryFtsReadyDbs.add(db as unknown as object);
    return true;
  } catch {
    return false;
  }
}

export function syncMemoryFtsRow(
  indexId: string,
  blockId: string,
  sessionId: string,
  kind: 'content' | 'trigger',
  text: string,
  opts?: { isNew?: boolean; extraPrefix?: string },
): void {
  const db = getDb();
  if (!ensureMemoryIndexSchema(db) || !db.runRaw) return;
  try {
    const source = opts?.extraPrefix ? `${opts.extraPrefix}\n${text}` : text;
    const tokens = tokenizeForIndex(source, kind === 'trigger' ? 240 : 1600);
    if (!opts?.isNew) {
      db.runRaw('DELETE FROM memory_fts WHERE index_id = ?', indexId);
    }
    if (tokens) {
      db.runRaw(
        'INSERT INTO memory_fts (index_id, block_id, session_id, kind, tokens) VALUES (?, ?, ?, ?, ?)',
        indexId,
        blockId,
        sessionId,
        kind,
        tokens,
      );
    }
  } catch (err) {
    console.warn('[memory-index] FTS5 同步失败：', errorMessage(err));
  }
}

export function deleteMemoryFtsByIndexId(indexId: string): void {
  const db = getDb();
  if (!ensureMemoryIndexSchema(db) || !db.runRaw) return;
  try {
    db.runRaw('DELETE FROM memory_fts WHERE index_id = ?', indexId);
  } catch { /* ignore */ }
}

export function deleteMemoryFtsByBlockAndKind(blockId: string, kind?: MemoryIndexKind): void {
  const db = getDb();
  if (!ensureMemoryIndexSchema(db) || !db.runRaw) return;
  try {
    if (kind) {
      db.runRaw('DELETE FROM memory_fts WHERE block_id = ? AND kind = ?', blockId, kind);
    } else {
      db.runRaw('DELETE FROM memory_fts WHERE block_id = ?', blockId);
    }
  } catch { /* ignore */ }
}

/* ---------- In-Memory Entity Dictionary Cache (for <1ms entity detection + IDF breaker) ---------- */

export interface EntityDictStats {
  totalSessions: number;
  /** Map of normalized entity -> number of distinct active sessions containing it */
  sessionDfByEntity: Map<string, number>;
  /** Entities sorted longest-first for greedy substring matching */
  entitiesByLenDesc: string[];
}

let cachedEntityDictDb: object | null = null;
let cachedEntityDict: EntityDictStats | null = null;

export function invalidateEntityDictionary(): void {
  cachedEntityDictDb = null;
  cachedEntityDict = null;
}

export function getEntityDictionary(): EntityDictStats {
  const db = getDb();
  const ref = db as unknown as object;
  if (cachedEntityDict && cachedEntityDictDb === ref) return cachedEntityDict;

  const sessionSetByEntity = new Map<string, Set<string>>();
  const allActiveSessions = new Set<string>();

  if (db.kind === 'sqlite' && db.queryRaw) {
    const sessRows = db.queryRaw('SELECT DISTINCT sessionId FROM blocks WHERE isActive = 1') as Array<{ sessionId: string }>;
    for (const r of sessRows) if (r.sessionId) allActiveSessions.add(r.sessionId);

    const entRows = db.queryRaw(
      "SELECT text, sessionId FROM memoryIndex WHERE kind = 'entity' AND isActive = 1",
    ) as Array<{ text: string; sessionId: string }>;
    for (const r of entRows) {
      if (!r.text || !r.sessionId) continue;
      let s = sessionSetByEntity.get(r.text);
      if (!s) {
        s = new Set<string>();
        sessionSetByEntity.set(r.text, s);
      }
      s.add(r.sessionId);
    }
  } else {
    const blocks = (db.all('blocks') as Array<Record<string, unknown>>) || [];
    for (const b of blocks) {
      if (b.isActive !== 0 && b.isActive !== false && b.sessionId) allActiveSessions.add(String(b.sessionId));
    }
    const rows = (db.all('memoryIndex') as Array<Record<string, unknown>>) || [];
    for (const r of rows) {
      if (r.kind !== 'entity' || r.isActive === 0 || r.isActive === false) continue;
      const text = String(r.text || '');
      const sid = String(r.sessionId || '');
      if (!text || !sid) continue;
      let s = sessionSetByEntity.get(text);
      if (!s) {
        s = new Set<string>();
        sessionSetByEntity.set(text, s);
      }
      s.add(sid);
    }
  }

  const sessionDfByEntity = new Map<string, number>();
  for (const [ent, set] of sessionSetByEntity.entries()) {
    sessionDfByEntity.set(ent, set.size);
  }
  const entitiesByLenDesc = [...sessionDfByEntity.keys()].sort((a, b) => b.length - a.length);

  cachedEntityDictDb = ref;
  cachedEntityDict = {
    totalSessions: Math.max(allActiveSessions.size, 1),
    sessionDfByEntity,
    entitiesByLenDesc,
  };
  return cachedEntityDict;
}

/* ---------- Phase 1 Sync Write-Through: Content Slicing for Blocks ---------- */

/** Replace `kind='content'` slices for a single Block (preserves `trigger` & `entity` rows untouched). */
export function indexBlockContent(
  session: SessionTree,
  block: BlockRecord,
  nodeById?: Map<string, ChatNode>,
): boolean {
  const db = getDb();
  ensureMemoryIndexSchema(db);
  const map = nodeById || new Map((session.nodes || []).map((n) => [n.id, n]));
  const uNode = block.userNodeId ? map.get(block.userNodeId) : undefined;
  const aNode = block.assistantNodeId ? map.get(block.assistantNodeId) : undefined;
  const uText = uNode ? String(uNode.content || '').trim() : '';
  const aText = aNode ? String(aNode.content || '').trim() : '';
  const firstImg = extractNodeFirstImage(uNode);

  const parts: Array<{ id: string; prefix: string; text: string }> = [];
  let cntIdx = 0;
  if (uText) {
    for (const ch of chunkTextWithMeta(uText)) {
      parts.push({
        id: `cnt:${block.id}:${cntIdx++}`,
        prefix: buildContextualPrefix({ title: session.title || '', section: ch.section, sourceCreatedAt: block.createdAt }),
        text: ch.content,
      });
    }
  }
  if (aText) {
    for (const ch of chunkTextWithMeta(aText)) {
      parts.push({
        id: `cnt:${block.id}:${cntIdx++}`,
        prefix: buildContextualPrefix({ title: session.title || '', section: ch.section, sourceCreatedAt: block.createdAt }),
        text: ch.content,
      });
    }
  }
  if (firstImg) {
    parts.push({
      id: `img:${block.id}:0`,
      prefix: buildContextualPrefix({ title: session.title || '', section: '图片附件', sourceCreatedAt: block.createdAt }),
      text: `[图片] ${firstImg.name}${uText ? ` · ${uText.slice(0, 120)}` : ''}`,
    });
  }

  // Compare with existing content rows for this block to skip redundant vector drops
  let existingRows: Array<{ id: string; text: string; isActive: number | boolean; vec: unknown }> = [];
  if (db.kind === 'sqlite' && db.queryRaw) {
    existingRows = db.queryRaw(
      "SELECT id, text, isActive, vec FROM memoryIndex WHERE blockId = ? AND kind = 'content' ORDER BY id ASC",
      block.id,
    ) as Array<{ id: string; text: string; isActive: number | boolean; vec: unknown }>;
  } else {
    existingRows = ((db.all('memoryIndex', { blockId: block.id }) as Array<Record<string, unknown>>) || [])
      .filter((r) => r.kind === 'content')
      .map((r) => ({
        id: String(r.id),
        text: String(r.text || ''),
        isActive: r.isActive === 0 || r.isActive === false ? 0 : 1,
        vec: r.vec ?? null,
      }))
      .sort((a, b) => a.id.localeCompare(b.id));
  }

  const partsSorted = [...parts].sort((a, b) => a.id.localeCompare(b.id));
  const unchanged = existingRows.length === partsSorted.length
    && partsSorted.every((p, i) => existingRows[i].id === p.id && existingRows[i].text === p.text);

  if (unchanged) {
    const desiredActive = block.isActive ? 1 : 0;
    const activeMismatch = existingRows.some((r) => (r.isActive === 0 || r.isActive === false ? 0 : 1) !== desiredActive);
    if (activeMismatch) {
      if (db.kind === 'sqlite' && db.runRaw) {
        db.runRaw("UPDATE memoryIndex SET isActive = ? WHERE blockId = ? AND kind = 'content'", desiredActive, block.id);
      } else {
        for (const r of existingRows) db.update('memoryIndex', { id: r.id }, { isActive: desiredActive });
      }
      vectorSlab.setBlockActive(block.id, block.isActive, block.isActive && !block.supersededBy);
    }
    return false;
  }

  // Replace content rows for this block
  if (existingRows.length) {
    if (db.kind === 'sqlite' && db.runRaw) {
      db.runRaw("DELETE FROM memoryIndex WHERE blockId = ? AND kind = 'content'", block.id);
    } else {
      for (const r of existingRows) db.delete('memoryIndex', { id: r.id });
    }
    deleteMemoryFtsByBlockAndKind(block.id, 'content');
    vectorSlab.removeByBlockId(block.id, 'content');
  }

  for (let i = 0; i < parts.length; i += 1) {
    const id = parts[i].id;
    db.upsert('memoryIndex', {
      id,
      blockId: block.id,
      sessionId: session.id,
      kind: 'content',
      text: parts[i].text,
      isActive: block.isActive ? 1 : 0,
      vec: null,
      createdAt: block.createdAt,
    });
    syncMemoryFtsRow(id, block.id, session.id, 'content', parts[i].text, {
      isNew: true,
      extraPrefix: parts[i].prefix,
    });
  }
  return parts.length > 0;
}

/**
 * Index an inline user image directly into `memoryIndex(kind='content')` + Int8 `vectorSlab`
 * when a multimodal VL embedding model is configured — allows hosts to strip heavy base64
 * image bytes from `nodes.files` while still preserving full cross-modal visual recall.
 */
export async function indexBlockVisualVector(opts: {
  sessionId: string;
  blockId: string;
  image: string;
  imageName?: string;
  caption?: string;
  createdAt?: number;
}): Promise<boolean> {
  if (!opts.sessionId || !opts.blockId || !opts.image) return false;
  if (!embeddingConfigured() || !isMultimodalEmbeddingModel()) return false;
  const modelKey = activeEmbeddingKey();
  if (!modelKey) return false;
  try {
    const res = await embedInputs([{ image: opts.image }]);
    const vec = res.vectors[0];
    if (!vec || !vec.length) return false;
    const packed = packInt8Vec(vec);
    const db = getDb();
    ensureMemoryIndexSchema(db);
    const id = `img:${opts.blockId}:0`;
    const label = `[图片] ${String(opts.imageName || 'image').slice(0, 80)}${opts.caption ? ` · ${opts.caption.slice(0, 120)}` : ''}`;
    const createdAt = opts.createdAt || Date.now();
    db.upsert('memoryIndex', {
      id,
      blockId: opts.blockId,
      sessionId: opts.sessionId,
      kind: 'content',
      text: label,
      isActive: 1,
      vec: packed.blob,
      createdAt,
    });
    syncMemoryFtsRow(id, opts.blockId, opts.sessionId, 'content', label, { isNew: false });
    vectorSlab.upsertSlot({
      indexId: id,
      blockId: opts.blockId,
      sessionId: opts.sessionId,
      kind: 'content',
      createdAt,
      isActive: true,
      modelKey,
      i8: packed.i8,
      scale: packed.scale,
    });
    return true;
  } catch (err) {
    console.warn('[memory-index] 多模态图片向量化跳过：', errorMessage(err));
    return false;
  }
}

/** Sync branch activity across `blocks`, `memoryIndex`, and `vectorSlab` with ZERO vector recompute. */
export function syncSessionActiveState(sessionId: string): void {
  const proj = syncSessionBlocks(sessionId);
  if (!proj) return;
  const db = getDb();
  for (const blk of proj.blocks) {
    const contentActive = blk.isActive ? 1 : 0;
    const triggerActive = blk.isActive && !blk.supersededBy ? 1 : 0;
    if (db.kind === 'sqlite' && db.runRaw) {
      db.runRaw(
        "UPDATE memoryIndex SET isActive = ? WHERE blockId = ? AND kind IN ('content', 'entity')",
        contentActive,
        blk.id,
      );
      db.runRaw(
        "UPDATE memoryIndex SET isActive = ? WHERE blockId = ? AND kind = 'trigger'",
        triggerActive,
        blk.id,
      );
    } else {
      const rows = (db.all('memoryIndex', { blockId: blk.id }) as Array<Record<string, unknown>>) || [];
      for (const r of rows) {
        const next = r.kind === 'trigger' ? triggerActive : contentActive;
        db.update('memoryIndex', { id: String(r.id) }, { isActive: next });
      }
    }
    vectorSlab.setBlockActive(blk.id, blk.isActive, blk.isActive && !blk.supersededBy);
  }
  invalidateEntityDictionary();
}

export function indexSessionAll(session: SessionTree): { blocks: number; updated: number } {
  const proj = syncSessionBlocks(session.id);
  if (!proj) return { blocks: 0, updated: 0 };
  const nodeById = new Map((session.nodes || []).map((n) => [n.id, n]));
  let updated = 0;
  for (const blk of proj.blocks) {
    if (indexBlockContent(session, blk, nodeById)) updated += 1;
  }
  syncSessionActiveState(session.id);
  return { blocks: proj.blocks.length, updated };
}

/* ---------- Vector Backfill Pass (Single-BLOB Int8 + meta.vec_model tracking) ---------- */

let backfillRunning = false;
let backfillTimer: ReturnType<typeof setTimeout> | null = null;

export function cancelScheduledVectorBackfill(): void {
  if (backfillTimer) {
    clearTimeout(backfillTimer);
    backfillTimer = null;
  }
}

export function scheduleVectorBackfill(delayMs = 500): void {
  if (!embeddingConfigured() || backfillRunning || backfillTimer) return;
  backfillTimer = setTimeout(() => {
    backfillTimer = null;
    void runVectorBackfillPass();
  }, delayMs);
  backfillTimer.unref?.();
}

export async function runVectorBackfillPass(opts?: {
  drainAll?: boolean;
  batchSize?: number;
}): Promise<{ embedded: number; remaining: number }> {
  if (!embeddingConfigured()) return { embedded: 0, remaining: 0 };
  const modelKey = activeEmbeddingKey();
  if (!modelKey) return { embedded: 0, remaining: 0 };
  if (backfillRunning) return { embedded: 0, remaining: 0 };

  backfillRunning = true;
  let embedded = 0;
  let remainingAfter = 0;
  const batchSize = Math.max(4, Math.min(64, opts?.batchSize ?? 32));
  const maxPerPass = opts?.drainAll ? 100_000 : 128;

  try {
    const db = getDb();
    ensureMemoryIndexSchema(db);
    const storedModel = getStoredVecModel();
    if (storedModel !== modelKey) {
      // Model switched (or first vectorization): reset old vectors so every row matches the active model
      if (storedModel) {
        if (db.kind === 'sqlite' && db.runRaw) {
          db.runRaw("UPDATE memoryIndex SET vec = NULL WHERE kind IN ('content', 'trigger')");
        } else {
          const all = (db.all('memoryIndex') as Array<Record<string, unknown>>) || [];
          for (const r of all) {
            if (r.kind === 'content' || r.kind === 'trigger') db.update('memoryIndex', { id: String(r.id) }, { vec: null });
          }
        }
        vectorSlab.reset();
      }
      setStoredVecModel(modelKey);
    }

    while (embedded < maxPerPass) {
      let pending: Array<{
        id: string;
        blockId: string;
        sessionId: string;
        kind: 'content' | 'trigger';
        text: string;
        isActive: number | boolean;
        createdAt: number;
      }> = [];

      if (db.kind === 'sqlite' && db.queryRaw) {
        pending = db.queryRaw(
          "SELECT id, blockId, sessionId, kind, text, isActive, createdAt FROM memoryIndex WHERE kind IN ('content', 'trigger') AND vec IS NULL ORDER BY createdAt DESC LIMIT ?",
          batchSize,
        ) as typeof pending;
      } else {
        const all = (db.all('memoryIndex') as Array<Record<string, unknown>>) || [];
        pending = all
          .filter((r) => (r.kind === 'content' || r.kind === 'trigger') && !r.vec)
          .sort((a, b) => Number(b.createdAt || 0) - Number(a.createdAt || 0))
          .slice(0, batchSize)
          .map((r) => ({
            id: String(r.id),
            blockId: String(r.blockId),
            sessionId: String(r.sessionId),
            kind: (r.kind === 'trigger' ? 'trigger' : 'content') as 'content' | 'trigger',
            text: String(r.text || ''),
            isActive: r.isActive === 0 || r.isActive === false ? 0 : 1,
            createdAt: Number(r.createdAt || 0) || 0,
          }));
      }

      if (!pending.length) break;
      const vlMode = isMultimodalEmbeddingModel();
      const inputs: EmbedInput[] = pending.map((p) => {
        if (vlMode && p.id.startsWith('img:')) {
          const blk = getBlock(p.blockId);
          const sess = blk ? getSession(blk.sessionId) : null;
          const uNode = blk?.userNodeId && sess
            ? (sess.nodes || []).find((n) => n.id === blk.userNodeId)
            : null;
          const img = extractNodeFirstImage(uNode);
          if (img) return { image: img.image };
        }
        return p.text || ' ';
      });
      const res = await embedInputs(inputs);
      db.transaction(() => {
        for (let i = 0; i < pending.length; i += 1) {
          const row = pending[i];
          const packed = packInt8Vec(res.vectors[i]);
          db.update('memoryIndex', { id: row.id }, { vec: packed.blob });
          vectorSlab.upsertSlot({
            indexId: row.id,
            blockId: row.blockId,
            sessionId: row.sessionId,
            kind: row.kind,
            createdAt: row.createdAt,
            isActive: row.isActive !== 0 && row.isActive !== false,
            modelKey,
            i8: packed.i8,
            scale: packed.scale,
          });
        }
      });
      embedded += pending.length;
      if (!opts?.drainAll && embedded >= maxPerPass) break;
    }

    remainingAfter = countPendingVectors();
    return { embedded, remaining: remainingAfter };
  } catch (err) {
    console.warn('[memory-index] 后台向量回填失败：', errorMessage(err));
    remainingAfter = countPendingVectors();
    return { embedded, remaining: remainingAfter };
  } finally {
    backfillRunning = false;
    // Reset backfillRunning BEFORE rescheduling so the self-continuation isn't dropped by the re-entrancy guard.
    if (embedded > 0 && remainingAfter > 0 && !opts?.drainAll) {
      scheduleVectorBackfill(1500);
    }
  }
}

function countPendingVectors(): number {
  const db = getDb();
  if (db.kind === 'sqlite' && db.queryRaw) {
    const rows = db.queryRaw(
      "SELECT COUNT(*) AS n FROM memoryIndex WHERE kind IN ('content', 'trigger') AND vec IS NULL",
    ) as Array<{ n: number }>;
    return Number(rows[0]?.n || 0);
  }
  return ((db.all('memoryIndex') as Array<Record<string, unknown>>) || [])
    .filter((r) => (r.kind === 'content' || r.kind === 'trigger') && !r.vec).length;
}

/* ---------- Full Backfill, Status & Host Hook Wiring ---------- */

export function backfillSearchIndex({ forceRebuild = false }: { forceRebuild?: boolean } = {}) {
  const db = getDb();
  ensureBlockStoreSchema(db);
  ensureMemoryIndexSchema(db);

  if (forceRebuild) {
    db.transaction(() => {
      if (db.kind === 'sqlite' && db.runRaw) {
        db.runRaw("DELETE FROM memoryIndex WHERE kind = 'content'");
        db.runRaw("DELETE FROM memory_fts WHERE kind = 'content'");
      } else {
        const all = (db.all('memoryIndex') as Array<Record<string, unknown>>) || [];
        for (const r of all) if (r.kind === 'content') db.delete('memoryIndex', { id: String(r.id) });
      }
      vectorSlab.contentSlab.reset();
    });
  }

  const sessions = exportSessions();
  let totalBlocks = 0;
  let updatedBlocks = 0;
  db.transaction(() => {
    for (const s of sessions) {
      const r = indexSessionAll(s);
      totalBlocks += r.blocks;
      updatedBlocks += r.updated;
    }
  });
  backfillAttachmentFts({ forceRebuild });
  invalidateEntityDictionary();
  if (embeddingConfigured()) scheduleVectorBackfill(300);
  return {
    sessions: sessions.length,
    blocks: totalBlocks,
    updatedBlocks,
    ...getSearchIndexStatus(),
  };
}

export function getSearchIndexStatus() {
  const db = getDb();
  ensureMemoryIndexSchema(db);
  let totalBlocks = 0;
  let pendingExtractBlocks = 0;
  let contentRows = 0;
  let triggerRows = 0;
  let entityRows = 0;
  let embeddedRows = 0;
  let attachmentRows = 0;

  if (db.kind === 'sqlite' && db.queryRaw) {
    const bStats = db.queryRaw(
      'SELECT COUNT(*) AS total, SUM(CASE WHEN indexed = 0 AND isActive = 1 AND assistantNodeId IS NOT NULL THEN 1 ELSE 0 END) AS pending FROM blocks',
    ) as Array<{ total: number; pending: number }>;
    totalBlocks = Number(bStats[0]?.total || 0);
    pendingExtractBlocks = Number(bStats[0]?.pending || 0);

    const iStats = db.queryRaw(
      "SELECT kind, COUNT(*) AS cnt, SUM(CASE WHEN vec IS NOT NULL THEN 1 ELSE 0 END) AS emb FROM memoryIndex GROUP BY kind",
    ) as Array<{ kind: string; cnt: number; emb: number }>;
    for (const r of iStats) {
      if (r.kind === 'content') { contentRows = Number(r.cnt || 0); embeddedRows += Number(r.emb || 0); }
      else if (r.kind === 'trigger') { triggerRows = Number(r.cnt || 0); embeddedRows += Number(r.emb || 0); }
      else if (r.kind === 'entity') { entityRows = Number(r.cnt || 0); }
    }
    const aStats = db.queryRaw('SELECT COUNT(*) AS cnt FROM blockAttachments') as Array<{ cnt: number }>;
    attachmentRows = Number(aStats[0]?.cnt || 0);
  } else {
    const blocks = (db.all('blocks') as Array<Record<string, unknown>>) || [];
    totalBlocks = blocks.length;
    pendingExtractBlocks = blocks.filter((b) => Number(b.indexed || 0) === 0 && b.isActive !== 0 && b.isActive !== false && !!b.assistantNodeId).length;
    const rows = (db.all('memoryIndex') as Array<Record<string, unknown>>) || [];
    for (const r of rows) {
      if (r.kind === 'content') { contentRows += 1; if (r.vec) embeddedRows += 1; }
      else if (r.kind === 'trigger') { triggerRows += 1; if (r.vec) embeddedRows += 1; }
      else if (r.kind === 'entity') { entityRows += 1; }
    }
    attachmentRows = ((db.all('blockAttachments') as unknown[]) || []).length;
  }

  const embedReady = embeddingConfigured();
  const embedCfg = getEmbeddingConfig();
  const vectorableRows = contentRows + triggerRows;
  const rerankReady = rerankConfigured();
  const rerankCfg = getRerankConfig();
  return {
    totalBlocks,
    pendingExtractBlocks,
    totalChunks: contentRows,
    contentRows,
    triggerRows,
    entityRows,
    attachmentRows,
    embeddedChunks: embeddedRows,
    pendingVectors: Math.max(0, vectorableRows - embeddedRows),
    embeddingConfigured: embedReady,
    embeddingModel: embedReady ? activeEmbeddingKey() : '',
    embeddingDimension: embedCfg.dimension || 0,
    multimodalEmbedding: embedReady && isMultimodalEmbeddingModel(embedCfg.model),
    rerankConfigured: rerankReady,
    rerankModel: rerankReady ? rerankCfg.model : '',
    rerankKeyReused: !!rerankCfg.keyReused,
    multimodalRerank: rerankReady && isMultimodalRerankModel(rerankCfg.model),
    mode: embedReady ? (rerankReady ? 'hybrid+rerank' : 'hybrid') : 'fts',
    slab: vectorSlab.getStats(),
  };
}

let onBlockCompletedHook: ((sessionId: string) => void) | null = null;

/** Internal registration so `struct-extractor.ts` avoids circular import with `search-index.ts`. */
export function registerBlockCompletedHook(fn: ((sessionId: string) => void) | null): void {
  onBlockCompletedHook = fn;
}

/** Wire write-through session hooks once per host and perform incremental initial backfill. */
export function initSearchIndex(): void {
  const host = getMemoryHost();
  if (wiredHosts.has(host as unknown as object)) return;
  wiredHosts.add(host as unknown as object);

  ensureBlockStoreSchema();
  ensureMemoryIndexSchema();
  ensureFeedbackSchema();

  onSessionChange((evt) => {
    try {
      if (evt.type === 'node_upsert') {
        const sess = getSession(evt.sessionId);
        if (!sess) return;
        const proj = syncSessionBlocks(evt.sessionId);
        if (!proj) return;
        const bid = proj.nodeToBlockId.get(evt.node.id);
        const blk = bid ? getBlock(bid) : null;
        if (blk) {
          indexBlockContent(sess, blk);
          if (embeddingConfigured()) scheduleVectorBackfill(400);
          if (evt.node.role === 'assistant' && blk.assistantNodeId && onBlockCompletedHook) {
            onBlockCompletedHook(evt.sessionId);
          }
        }
      } else if (evt.type === 'branch_changed') {
        syncSessionActiveState(evt.sessionId);
      } else if (evt.type === 'nodes_removed') {
        removeNodesCascade(evt.sessionId, evt.nodeIds);
        deleteFeedbackForUserNodes(evt.nodeIds);
        invalidateEntityDictionary();
      } else if (evt.type === 'session_deleted') {
        removeSessionCascade(evt.sessionId);
        deleteFeedbackForSession(evt.sessionId);
        invalidateEntityDictionary();
      } else if (evt.type === 'title_updated') {
        const sess = getSession(evt.sessionId);
        if (sess) indexSessionAll(sess);
      } else if (evt.type === 'sessions_imported') {
        backfillSearchIndex();
      }
    } catch (err) {
      console.warn('[memory-index] 会话变更同步失败：', errorMessage(err));
    }
  });

  onSessionDrop((sessionId) => {
    try {
      removeSessionCascade(sessionId);
      deleteFeedbackForSession(sessionId);
      invalidateEntityDictionary();
    } catch (err) {
      console.warn('[memory-index] 会话淘汰清理失败：', errorMessage(err));
    }
  });

  onSurfaceChange((evt) => {
    try {
      if (evt.type === 'surface_upsert') {
        const sf = evt.surface;
        if (!sf || !sf.sessionId || !sf.anchorNodeId) return;
        if (sf.status === 'active') {
          saveBlockAttachment({
            id: `att-sf-${sf.id}`,
            sessionId: sf.sessionId,
            blockId: sf.anchorNodeId,
            kind: 'surface',
            title: String(sf.title || '工作台快照').slice(0, 140),
            payload: {
              surfaceId: sf.id,
              title: sf.title || '',
              revision: sf.revision ?? 0,
              data: sf.data ?? null,
              computed: sf.computed ?? null,
            },
            createdAt: Date.parse(String(sf.updatedAt || '')) || Date.now(),
          });
        }
      }
    } catch (err) {
      console.warn('[memory-index] 工作台附件同步失败：', errorMessage(err));
    }
  });

  backfillSearchIndex();
}
