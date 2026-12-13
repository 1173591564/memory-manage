/**
 * Layer 0 Continual Learning Store: Exposure Snapshots, MemRL Utility Q,
 * Query-Conditioned Prototypes, Bounded Trigger Gap-Filling, and Tool-Rescue FN Probe
 * (CONTRACT-V2.1-LEARNING §2 & §4).
 */
import { getDb } from './host.js';
import { errorMessage } from './errors.js';
import {
  activeEmbeddingKey,
  cosineInt8Pair,
  packInt8Vec,
  unpackInt8Vec,
} from './embeddings.js';
import {
  deleteMemoryFtsByIndexId,
  ensureMemoryIndexSchema,
  invalidateEntityDictionary,
  syncMemoryFtsRow,
} from './search-index.js';
import { vectorSlab } from './vector-slab.js';
import type { MemoryDb } from './host.js';
import type {
  FeedbackLabel,
  FeedbackReason,
  MemoryFeedbackRecord,
  RecallExposureSnapshot,
} from './types.js';

export const FEATURE_DIM = 16;
const MAX_UNLABELED_EXPOSURES = 500;
const MAX_USER_TRIGGERS_PER_BLOCK = 2;
const TRIGGER_GAP_THRESHOLD = 0.62;
const TIME_DECAY_DAYS = 90;

const feedbackSchemaReadyDbs = new WeakSet<object>();
let onLabeledListener: ((labeledDelta: number) => void) | null = null;

/** Register a listener invoked whenever an explicit/FN label changes (used by neural-ranker debouncer). */
export function setFeedbackLabeledListener(fn: ((labeledDelta: number) => void) | null): void {
  onLabeledListener = fn;
}

export function ensureFeedbackSchema(db: MemoryDb = getDb()): boolean {
  if (db.kind !== 'sqlite' || !db.exec) return false;
  if (feedbackSchemaReadyDbs.has(db as unknown as object)) return true;
  try {
    db.exec(`
      CREATE TABLE IF NOT EXISTS memoryFeedback (
        id TEXT PRIMARY KEY,
        userNodeId TEXT NOT NULL,
        sessionId TEXT NOT NULL,
        blockId TEXT NOT NULL,
        queryText TEXT NOT NULL,
        qVec BLOB,
        featuresJson TEXT NOT NULL,
        baseScore REAL NOT NULL,
        label INTEGER,
        reason TEXT DEFAULT '',
        wasMissed INTEGER DEFAULT 0,
        createdAt INTEGER NOT NULL,
        labeledAt INTEGER DEFAULT 0
      );
      CREATE INDEX IF NOT EXISTS idx_memoryFeedback_userNode ON memoryFeedback(userNodeId);
      CREATE INDEX IF NOT EXISTS idx_memoryFeedback_block ON memoryFeedback(blockId);
      CREATE INDEX IF NOT EXISTS idx_memoryFeedback_session ON memoryFeedback(sessionId);
      CREATE INDEX IF NOT EXISTS idx_memoryFeedback_labeledAt ON memoryFeedback(labeledAt);
    `);
    feedbackSchemaReadyDbs.add(db as unknown as object);
    return true;
  } catch (err) {
    console.warn('[feedback-store] ensureFeedbackSchema 失败：', errorMessage(err));
    return false;
  }
}

export function makeFeedbackId(userNodeId: string, blockId: string): string {
  return `${userNodeId}::${blockId}`;
}

function encodeVecForDb(db: MemoryDb, blob: Uint8Array | null): unknown {
  if (!blob) return null;
  if (db.kind === 'sqlite') return blob;
  return { __b64: Buffer.from(blob.buffer, blob.byteOffset, blob.byteLength).toString('base64') };
}

function decodeVecBytes(raw: unknown): Uint8Array | null {
  if (!raw) return null;
  if (raw instanceof Uint8Array) return raw;
  if (ArrayBuffer.isView(raw)) return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  if (typeof raw === 'string') return new Uint8Array(Buffer.from(raw, 'base64'));
  if (typeof raw === 'object' && raw !== null && '__b64' in raw && typeof (raw as { __b64?: unknown }).__b64 === 'string') {
    return new Uint8Array(Buffer.from((raw as { __b64: string }).__b64, 'base64'));
  }
  return null;
}

function parseFeaturesJson(raw: unknown): number[] {
  const out = new Array<number>(FEATURE_DIM).fill(0);
  let arr: unknown[] | null = null;
  if (Array.isArray(raw)) arr = raw;
  else if (typeof raw === 'string' && raw.trim()) {
    try {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) arr = parsed;
    } catch { /* ignore */ }
  }
  if (!arr) return out;
  for (let i = 0; i < Math.min(FEATURE_DIM, arr.length); i += 1) {
    const n = Number(arr[i]);
    out[i] = Number.isFinite(n) ? n : 0;
  }
  return out;
}

function parseLabel(raw: unknown): FeedbackLabel | null {
  if (raw === null || raw === undefined || raw === '') return null;
  const n = Number(raw);
  if (n === 1 || n === -1 || n === 2) return n;
  return null;
}

function parseReason(raw: unknown): FeedbackReason {
  const s = String(raw || '').trim();
  if (s === 'irrelevant' || s === 'outdated' || s === 'tool_rescue') return s;
  return '';
}

function rowToFeedbackRecord(r: Record<string, unknown>): MemoryFeedbackRecord {
  return {
    id: String(r.id || ''),
    userNodeId: String(r.userNodeId || ''),
    sessionId: String(r.sessionId || ''),
    blockId: String(r.blockId || ''),
    queryText: String(r.queryText || ''),
    qVec: decodeVecBytes(r.qVec),
    features: parseFeaturesJson(r.featuresJson),
    baseScore: Number(r.baseScore || 0) || 0,
    label: parseLabel(r.label),
    reason: parseReason(r.reason),
    wasMissed: r.wasMissed === 1 || r.wasMissed === true,
    createdAt: Number(r.createdAt || 0) || 0,
    labeledAt: Number(r.labeledAt || 0) || 0,
  };
}

function setBlockActiveForFeedback(blockId: string, active: boolean): void {
  const db = getDb();
  const flag = active ? 1 : 0;
  try {
    db.update('blocks', { id: blockId }, { isActive: flag });
  } catch { /* ignore if block row absent */ }
  if (db.kind === 'sqlite' && db.runRaw) {
    try {
      db.runRaw('UPDATE memoryIndex SET isActive = ? WHERE blockId = ?', flag, blockId);
    } catch { /* ignore */ }
  } else {
    const rows = (db.all('memoryIndex', { blockId }) as Array<Record<string, unknown>>) || [];
    for (const r of rows) {
      db.update('memoryIndex', { id: String(r.id) }, { isActive: flag });
    }
  }
  vectorSlab.setBlockActive(blockId, active, active);
  invalidateEntityDictionary();
}

function countUserTriggersForBlock(blockId: string): number {
  const db = getDb();
  if (db.kind === 'sqlite' && db.queryRaw) {
    const rows = db.queryRaw(
      "SELECT COUNT(*) AS cnt FROM memoryIndex WHERE blockId = ? AND kind = 'trigger' AND id LIKE 'trig:fb:%'",
      blockId,
    ) as Array<{ cnt: number }>;
    return Number(rows?.[0]?.cnt || 0);
  }
  const rows = (db.all('memoryIndex', { blockId }) as Array<Record<string, unknown>>) || [];
  return rows.filter((r) => r.kind === 'trigger' && String(r.id || '').startsWith('trig:fb:')).length;
}

function upsertUserLearnedTrigger(opts: {
  userNodeId: string;
  sessionId: string;
  blockId: string;
  queryText: string;
  qVecBlob: Uint8Array | null;
}): boolean {
  const cleanQuery = String(opts.queryText || '').trim().slice(0, 260);
  if (cleanQuery.length < 6) return false;
  const triggerId = `trig:fb:${opts.userNodeId}:${opts.blockId}`;
  const db = getDb();
  ensureMemoryIndexSchema(db);
  const existing = db.get('memoryIndex', { id: triggerId }) as Record<string, unknown> | null;
  if (!existing && countUserTriggersForBlock(opts.blockId) >= MAX_USER_TRIGGERS_PER_BLOCK) {
    return false;
  }
  const blk = db.get('blocks', { id: opts.blockId }) as Record<string, unknown> | null;
  const blockSessionId = blk?.sessionId ? String(blk.sessionId) : opts.sessionId;
  const now = Date.now();
  db.upsert('memoryIndex', {
    id: triggerId,
    blockId: opts.blockId,
    sessionId: blockSessionId,
    kind: 'trigger',
    text: cleanQuery,
    isActive: 1,
    vec: encodeVecForDb(db, opts.qVecBlob),
    createdAt: now,
  });
  syncMemoryFtsRow(triggerId, opts.blockId, blockSessionId, 'trigger', cleanQuery, { isNew: !existing });
  if (opts.qVecBlob) {
    const unpacked = unpackInt8Vec(opts.qVecBlob);
    const modelKey = activeEmbeddingKey();
    if (unpacked && modelKey) {
      vectorSlab.upsertSlot({
        indexId: triggerId,
        blockId: opts.blockId,
        sessionId: blockSessionId,
        kind: 'trigger',
        createdAt: now,
        isActive: true,
        modelKey,
        i8: unpacked.i8,
        scale: unpacked.scale,
      });
    }
  }
  return true;
}

function removeUserLearnedTrigger(userNodeId: string, blockId: string): void {
  const triggerId = `trig:fb:${userNodeId}:${blockId}`;
  const db = getDb();
  try {
    db.delete('memoryIndex', { id: triggerId });
  } catch { /* ignore */ }
  deleteMemoryFtsByIndexId(triggerId);
  vectorSlab.removeSlot(triggerId, 'trigger');
}

function pruneOldUnlabeledExposures(): void {
  const db = getDb();
  if (db.kind === 'sqlite' && db.runRaw) {
    try {
      db.runRaw(
        `DELETE FROM memoryFeedback
         WHERE label IS NULL
           AND id NOT IN (
             SELECT id FROM memoryFeedback WHERE label IS NULL ORDER BY createdAt DESC LIMIT ?
           )`,
        MAX_UNLABELED_EXPOSURES,
      );
    } catch { /* ignore */ }
    return;
  }
  const unlabeled = ((db.all('memoryFeedback') as Array<Record<string, unknown>>) || [])
    .filter((r) => r.label === null || r.label === undefined)
    .sort((a, b) => Number(b.createdAt || 0) - Number(a.createdAt || 0));
  for (let i = MAX_UNLABELED_EXPOSURES; i < unlabeled.length; i += 1) {
    db.delete('memoryFeedback', { id: String(unlabeled[i].id) });
  }
}

/**
 * Persist frozen recall-time 16-dim exposure snapshots (`label = NULL`) for a turn.
 * Never overwrites existing labeled rows (e.g. during regeneration).
 */
export function recordTurnExposures(opts: {
  userNodeId: string;
  sessionId: string;
  queryText: string;
  queryVec?: Float32Array | null;
  snapshots: RecallExposureSnapshot[];
  nowMs?: number;
}): number {
  if (!opts.userNodeId || !opts.snapshots?.length) return 0;
  const db = getDb();
  ensureFeedbackSchema(db);
  const now = opts.nowMs ?? Date.now();
  const qVecBlob = opts.queryVec && opts.queryVec.length ? packInt8Vec(opts.queryVec).blob : null;
  const dbVec = encodeVecForDb(db, qVecBlob);
  const cleanQuery = String(opts.queryText || '').trim().slice(0, 600);
  let written = 0;

  for (const snap of opts.snapshots) {
    if (!snap.blockId) continue;
    const id = makeFeedbackId(opts.userNodeId, snap.blockId);
    const existing = db.get('memoryFeedback', { id }) as Record<string, unknown> | null;
    if (existing && parseLabel(existing.label) !== null) {
      continue; // preserve already labeled record
    }
    const feats = parseFeaturesJson(snap.features);
    db.upsert('memoryFeedback', {
      id,
      userNodeId: opts.userNodeId,
      sessionId: opts.sessionId,
      blockId: snap.blockId,
      queryText: cleanQuery,
      qVec: dbVec,
      featuresJson: JSON.stringify(feats),
      baseScore: Number(snap.baseScore || 0) || 0,
      label: null,
      reason: '',
      wasMissed: 0,
      createdAt: now,
      labeledAt: 0,
    });
    written += 1;
  }

  if (written > 0) pruneOldUnlabeledExposures();
  return written;
}

/**
 * Record explicit user feedback (`1` = useful, `-1` = useless, `0` = undo) on a recalled block.
 * Executes Layer 0 fast-path mutations synchronously (<5ms) and notifies the debounced learner.
 */
export function recordFeedback(opts: {
  userNodeId: string;
  sessionId?: string;
  blockId: string;
  label: 1 | -1 | 0;
  reason?: '' | 'irrelevant' | 'outdated';
  queryText?: string;
  queryVec?: Float32Array | null;
  features?: number[];
  baseScore?: number;
  nowMs?: number;
}): {
  record: MemoryFeedbackRecord;
  triggerAdded: boolean;
  blockDeactivated: boolean;
  blockReactivated: boolean;
} {
  const db = getDb();
  ensureFeedbackSchema(db);
  const now = opts.nowMs ?? Date.now();
  const id = makeFeedbackId(opts.userNodeId, opts.blockId);
  const existingRow = db.get('memoryFeedback', { id }) as Record<string, unknown> | null;
  const existing = existingRow ? rowToFeedbackRecord(existingRow) : null;

  const qVecBlob = existing?.qVec
    || (opts.queryVec && opts.queryVec.length ? packInt8Vec(opts.queryVec).blob : null);
  const features = existing?.features
    ? existing.features
    : parseFeaturesJson(opts.features);
  const queryText = existing?.queryText || String(opts.queryText || '').trim().slice(0, 600);
  const sessionId = existing?.sessionId || String(opts.sessionId || '');
  const baseScore = existing ? existing.baseScore : (Number(opts.baseScore ?? 0.5) || 0.5);
  const wasOutdated = existing?.reason === 'outdated';

  let triggerAdded = false;
  let blockDeactivated = false;
  let blockReactivated = false;

  let nextLabel: FeedbackLabel | null = null;
  let nextReason: FeedbackReason = '';
  let nextLabeledAt = 0;

  if (opts.label === 0) {
    // Undo: revert outdated deactivation & user-learned trigger
    removeUserLearnedTrigger(opts.userNodeId, opts.blockId);
    if (wasOutdated) {
      setBlockActiveForFeedback(opts.blockId, true);
      blockReactivated = true;
    }
    nextLabel = null;
    nextReason = '';
    nextLabeledAt = 0;
  } else if (opts.label === 1) {
    if (wasOutdated) {
      setBlockActiveForFeedback(opts.blockId, true);
      blockReactivated = true;
    }
    nextLabel = 1;
    nextReason = '';
    nextLabeledAt = now;
    // Bounded Trigger gap-filling: only when Trigger channel missed this block
    const triggerSim = features[0] || 0;
    if (triggerSim < TRIGGER_GAP_THRESHOLD && queryText.length >= 6) {
      triggerAdded = upsertUserLearnedTrigger({
        userNodeId: opts.userNodeId,
        sessionId,
        blockId: opts.blockId,
        queryText,
        qVecBlob,
      });
    }
  } else {
    // label === -1
    removeUserLearnedTrigger(opts.userNodeId, opts.blockId);
    const reason: FeedbackReason = opts.reason === 'outdated' ? 'outdated' : 'irrelevant';
    nextLabel = -1;
    nextReason = reason;
    nextLabeledAt = now;
    if (reason === 'outdated') {
      setBlockActiveForFeedback(opts.blockId, false);
      blockDeactivated = true;
    } else if (wasOutdated) {
      setBlockActiveForFeedback(opts.blockId, true);
      blockReactivated = true;
    }
  }

  db.upsert('memoryFeedback', {
    id,
    userNodeId: opts.userNodeId,
    sessionId,
    blockId: opts.blockId,
    queryText,
    qVec: encodeVecForDb(db, qVecBlob),
    featuresJson: JSON.stringify(features),
    baseScore,
    label: nextLabel,
    reason: nextReason,
    wasMissed: existing?.wasMissed ? 1 : 0,
    createdAt: existing?.createdAt || now,
    labeledAt: nextLabeledAt,
  });

  const savedRow = db.get('memoryFeedback', { id }) as Record<string, unknown>;
  const record = rowToFeedbackRecord(savedRow);

  // Trigger debounced retraining listener when ranking labels change
  if (nextReason !== 'outdated') {
    onLabeledListener?.(nextLabel === null ? 0 : 1);
  }

  return { record, triggerAdded, blockDeactivated, blockReactivated };
}

/**
 * FN Probe: record a block missed by auto-recall that was rescued by main LLM's `MEMORY_TOOLS`.
 * Never overwrites an explicit human 👍/👎 label.
 */
export function recordToolRescueFn(opts: {
  userNodeId: string;
  sessionId: string;
  blockId: string;
  queryText: string;
  queryVec?: Float32Array | null;
  features?: number[];
  baseScore?: number;
  nowMs?: number;
}): MemoryFeedbackRecord | null {
  if (!opts.userNodeId || !opts.blockId) return null;
  const db = getDb();
  ensureFeedbackSchema(db);
  const now = opts.nowMs ?? Date.now();
  const id = makeFeedbackId(opts.userNodeId, opts.blockId);
  const existingRow = db.get('memoryFeedback', { id }) as Record<string, unknown> | null;
  const existing = existingRow ? rowToFeedbackRecord(existingRow) : null;
  if (existing && (existing.label === 1 || existing.label === -1)) {
    return existing; // Explicit human decision wins
  }

  const qVecBlob = existing?.qVec
    || (opts.queryVec && opts.queryVec.length ? packInt8Vec(opts.queryVec).blob : null);
  const features = opts.features?.length
    ? parseFeaturesJson(opts.features)
    : (existing?.features || new Array<number>(FEATURE_DIM).fill(0));
  const cleanQuery = String(opts.queryText || existing?.queryText || '').trim().slice(0, 600);
  const baseScore = Number(opts.baseScore ?? existing?.baseScore ?? 0.25) || 0.25;

  db.upsert('memoryFeedback', {
    id,
    userNodeId: opts.userNodeId,
    sessionId: opts.sessionId,
    blockId: opts.blockId,
    queryText: cleanQuery,
    qVec: encodeVecForDb(db, qVecBlob),
    featuresJson: JSON.stringify(features),
    baseScore,
    label: 2,
    reason: 'tool_rescue',
    wasMissed: 1,
    createdAt: existing?.createdAt || now,
    labeledAt: now,
  });

  // Bounded trigger gap-filling for genuine missed recall
  if (cleanQuery.length >= 6) {
    upsertUserLearnedTrigger({
      userNodeId: opts.userNodeId,
      sessionId: opts.sessionId,
      blockId: opts.blockId,
      queryText: cleanQuery,
      qVecBlob,
    });
  }

  onLabeledListener?.(1);
  const saved = db.get('memoryFeedback', { id }) as Record<string, unknown> | null;
  return saved ? rowToFeedbackRecord(saved) : null;
}

export interface BlockFeedbackSignal {
  utilityQ: number;
  protoContrast: number;
  simPosProto: number;
  simNegProto: number;
  posCount: number;
  negCount: number;
}

/**
 * Layer 0 Fast Signal Computation (<0.5ms for candidate pool):
 *   - MemRL time-decayed block utility Q(b) in [-1, 1]
 *   - Query-conditioned positive/negative prototype similarity contrast in [-1, 1]
 */
export function computeBlockFeedbackSignals(
  blockIds: readonly string[],
  queryVec?: Float32Array | null,
  nowMs = Date.now(),
): Map<string, BlockFeedbackSignal> {
  const out = new Map<string, BlockFeedbackSignal>();
  const uniq = [...new Set(blockIds.filter(Boolean))];
  if (!uniq.length) return out;

  const db = getDb();
  ensureFeedbackSchema(db);
  const rowsByBlock = new Map<string, MemoryFeedbackRecord[]>();

  if (db.kind === 'sqlite' && db.queryRaw) {
    for (let i = 0; i < uniq.length; i += 200) {
      const slice = uniq.slice(i, i + 200);
      const ph = slice.map(() => '?').join(',');
      const rows = db.queryRaw(
        `SELECT * FROM memoryFeedback
         WHERE blockId IN (${ph})
           AND label IS NOT NULL
           AND reason != 'outdated'
         ORDER BY labeledAt ASC`,
        ...slice,
      ) as Array<Record<string, unknown>>;
      for (const r of rows) {
        const rec = rowToFeedbackRecord(r);
        let list = rowsByBlock.get(rec.blockId);
        if (!list) {
          list = [];
          rowsByBlock.set(rec.blockId, list);
        }
        list.push(rec);
      }
    }
  } else {
    const want = new Set(uniq);
    const all = ((db.all('memoryFeedback') as Array<Record<string, unknown>>) || [])
      .map(rowToFeedbackRecord)
      .filter((r) => want.has(r.blockId) && r.label !== null && r.reason !== 'outdated')
      .sort((a, b) => a.labeledAt - b.labeledAt);
    for (const rec of all) {
      let list = rowsByBlock.get(rec.blockId);
      if (!list) {
        list = [];
        rowsByBlock.set(rec.blockId, list);
      }
      list.push(rec);
    }
  }

  const qPacked = queryVec && queryVec.length ? packInt8Vec(queryVec) : null;
  const qPair = qPacked ? { i8: qPacked.i8, scale: qPacked.scale } : null;
  const dayMs = 86_400_000;

  for (const bid of uniq) {
    const recs = rowsByBlock.get(bid);
    if (!recs?.length) {
      out.set(bid, { utilityQ: 0, protoContrast: 0, simPosProto: 0, simNegProto: 0, posCount: 0, negCount: 0 });
      continue;
    }

    let qVal = 0;
    let simPos = 0;
    let simNeg = 0;
    let posCount = 0;
    let negCount = 0;

    for (const rec of recs) {
      const ts = rec.labeledAt || rec.createdAt || nowMs;
      const ageDays = Math.max(0, (nowMs - ts) / dayMs);
      const decay = Math.exp(-ageDays / TIME_DECAY_DAYS);
      const isPos = rec.label === 1 || rec.label === 2;
      const reward = rec.label === 1 ? 1.0 : (rec.label === 2 ? 0.8 : -1.0);
      const lr = 0.35 * decay;
      qVal = qVal + lr * (reward - qVal);

      if (isPos) posCount += 1;
      else negCount += 1;

      if (qPair && rec.qVec) {
        const unpacked = unpackInt8Vec(rec.qVec, qPair.i8.length);
        if (unpacked) {
          const sim = Math.max(0, cosineInt8Pair(qPair, unpacked)) * (0.5 + 0.5 * decay);
          if (isPos) {
            if (sim > simPos) simPos = sim;
          } else if (sim > simNeg) {
            simNeg = sim;
          }
        }
      }
    }

    const utilityQ = Math.max(-1, Math.min(1, qVal));
    const protoContrast = Math.max(-1, Math.min(1, simPos - simNeg));
    out.set(bid, { utilityQ, protoContrast, simPosProto: simPos, simNegProto: simNeg, posCount, negCount });
  }
  return out;
}

/** Query feedback records for a session so UI restores 👍/👎/outdated/tool-rescue state across reloads. */
export function listFeedbackForSession(sessionId: string): MemoryFeedbackRecord[] {
  if (!sessionId) return [];
  const db = getDb();
  ensureFeedbackSchema(db);
  if (db.kind === 'sqlite' && db.queryRaw) {
    const rows = db.queryRaw(
      'SELECT * FROM memoryFeedback WHERE sessionId = ? AND label IS NOT NULL ORDER BY createdAt ASC',
      sessionId,
    ) as Array<Record<string, unknown>>;
    return rows.map(rowToFeedbackRecord);
  }
  return ((db.all('memoryFeedback', { sessionId }) as Array<Record<string, unknown>>) || [])
    .map(rowToFeedbackRecord)
    .filter((r) => r.label !== null)
    .sort((a, b) => a.createdAt - b.createdAt);
}

/** Load all training-eligible labeled records + aggregate statistics for the learner & dashboard. */
export function loadFeedbackDataset(): {
  trainable: MemoryFeedbackRecord[];
  counts: {
    labeledCount: number;
    posCount: number;
    negCount: number;
    outdatedCount: number;
    toolRescueCount: number;
    totalExposures: number;
    distinctTurns: number;
    rescueTurns: number;
  };
} {
  const db = getDb();
  ensureFeedbackSchema(db);
  let all: MemoryFeedbackRecord[];
  if (db.kind === 'sqlite' && db.queryRaw) {
    const rows = db.queryRaw('SELECT * FROM memoryFeedback ORDER BY labeledAt ASC, createdAt ASC') as Array<Record<string, unknown>>;
    all = rows.map(rowToFeedbackRecord);
  } else {
    all = ((db.all('memoryFeedback') as Array<Record<string, unknown>>) || [])
      .map(rowToFeedbackRecord)
      .sort((a, b) => (a.labeledAt - b.labeledAt) || (a.createdAt - b.createdAt));
  }

  const trainable: MemoryFeedbackRecord[] = [];
  let posCount = 0;
  let negCount = 0;
  let outdatedCount = 0;
  let toolRescueCount = 0;
  const allTurns = new Set<string>();
  const rescueTurns = new Set<string>();

  for (const r of all) {
    if (r.userNodeId) allTurns.add(r.userNodeId);
    if (r.wasMissed && r.userNodeId) rescueTurns.add(r.userNodeId);
    if (r.label === null) continue;
    if (r.reason === 'outdated') {
      outdatedCount += 1;
      continue; // Outdated blocks are deactivated directly and excluded from ranking loss
    }
    if (r.label === 1) posCount += 1;
    else if (r.label === 2) toolRescueCount += 1;
    else if (r.label === -1) negCount += 1;
    trainable.push(r);
  }

  return {
    trainable,
    counts: {
      labeledCount: trainable.length,
      posCount,
      negCount,
      outdatedCount,
      toolRescueCount,
      totalExposures: all.length,
      distinctTurns: allTurns.size,
      rescueTurns: rescueTurns.size,
    },
  };
}

export function deleteFeedbackForSession(sessionId: string): void {
  if (!sessionId) return;
  const db = getDb();
  ensureFeedbackSchema(db);
  try {
    db.delete('memoryFeedback', { sessionId });
  } catch { /* ignore */ }
}

export function deleteFeedbackForUserNodes(userNodeIds: readonly string[]): void {
  if (!userNodeIds.length) return;
  const db = getDb();
  ensureFeedbackSchema(db);
  for (const uid of userNodeIds) {
    try {
      db.delete('memoryFeedback', { userNodeId: uid });
    } catch { /* ignore */ }
  }
}
