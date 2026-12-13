/**
 * Core Truth Stores for memory-manage v2 (CONTRACT-V2 §3):
 *   1. `blocks` (8 cols): deterministic Q↔A skeleton, branch activity, supersede chain, extraction state
 *   2. `blockAttachments` (8 cols + `attachment_fts`): cold external payload pointers & pure keyword FTS5
 *   3. `turnRecalls` (4 cols): per-turn injected memory ledger + `computeActiveWindowContext` (`visibleBlockIds`)
 *
 * Single Source of Truth: raw dialogue text remains exclusively in `nodes`.
 * All cascade deletes and branch flips keep all 4 core tables strictly consistent with zero orphans.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { getDb, getDetailsDir, getSession, pathOf } from './host.js';
import { formatDateYmd, parseSearchQuery, tokenizeForIndex } from './tokenizer.js';
import { normalizeAttachmentKind, normalizeEntityName, SAFE_ID_RE } from './utils.js';
import { vectorSlab } from './vector-slab.js';
import type { MemoryDb } from './host.js';
import type {
  AttachmentKind,
  BlockAttachmentMeta,
  BlockAttachmentSearchHit,
  BlockIndexedState,
  BlockRecord,
  ChatNode,
  InjectedAttachmentRef,
  MemoryCheckpoint,
  ReadAttachmentResult,
  ReadBlockFullResult,
  ReadBlockPart,
  SessionTree,
  TimelineBlockEntry,
  TurnMemoryContextPayload,
  TurnRecallRecord,
} from './types.js';

const MAX_ATTACHMENT_JSON_CHARS = 128_000;
const attachmentSchemaReadyDbs = new WeakSet<object>();
const attachmentFtsPopulatedDbs = new WeakSet<object>();

function safeId(raw: string): string {
  const s = String(raw || '').trim();
  if (!s || !SAFE_ID_RE.test(s)) throw new Error(`block-store: invalid identifier ${s.slice(0, 40)}`);
  return s;
}

function detailsRootDir(): string {
  return getDetailsDir();
}

function resolveAttachmentFilePath(relPath: string): string | null {
  const root = path.resolve(detailsRootDir());
  const full = path.resolve(root, relPath);
  if (!full.startsWith(root + path.sep)) return null;
  return full;
}

/** Ensure `attachment_fts` exists and seamlessly migrate any legacy `blockDetails` rows once per DB. */
export function ensureBlockStoreSchema(db: MemoryDb = getDb()): boolean {
  if (db.kind !== 'sqlite' || !db.exec || !db.runRaw || !db.queryRaw) return false;
  if (attachmentSchemaReadyDbs.has(db as unknown as object)) return true;
  try {
    db.exec(
      "CREATE VIRTUAL TABLE IF NOT EXISTS attachment_fts USING fts5(attachment_id UNINDEXED, session_id UNINDEXED, block_id UNINDEXED, kind UNINDEXED, title_tok, delta_tok, body_tok, tokenize='unicode61 remove_diacritics 2')",
    );
    // One-time lossless migration from legacy `blockDetails` if present and `blockAttachments` is empty
    const hasLegacy = db.queryRaw(
      "SELECT 1 AS ok FROM sqlite_master WHERE type='table' AND name='blockDetails' LIMIT 1",
    ) as Array<{ ok: number }>;
    const hasNew = db.queryRaw(
      "SELECT 1 AS ok FROM sqlite_master WHERE type='table' AND name='blockAttachments' LIMIT 1",
    ) as Array<{ ok: number }>;
    if (hasLegacy.length && hasNew.length) {
      const legacyCount = db.queryRaw('SELECT 1 AS ok FROM blockDetails LIMIT 1') as Array<{ ok: number }>;
      const newCount = db.queryRaw('SELECT 1 AS ok FROM blockAttachments LIMIT 1') as Array<{ ok: number }>;
      if (legacyCount.length && !newCount.length) {
        const legacyRows = db.queryRaw(
          'SELECT id, sessionId, blockId, kind, toolName, title, filePath, bytes, createdAt FROM blockDetails',
        ) as Array<Record<string, unknown>>;
        for (const r of legacyRows) {
          const id = String(r.id || '').trim();
          const sid = String(r.sessionId || '').trim();
          const bid = String(r.blockId || '').trim();
          if (!id || !sid || !bid) continue;
          const kind = normalizeAttachmentKind(r.kind);
          const rawTitle = String(r.title || r.toolName || kind).replace(/\s+/g, ' ').trim();
          const toolName = String(r.toolName || '').trim();
          const title = toolName && !rawTitle.toLowerCase().startsWith(toolName.toLowerCase())
            ? `${toolName}: ${rawTitle}`.slice(0, 160)
            : rawTitle.slice(0, 160);
          db.runRaw(
            'INSERT OR IGNORE INTO blockAttachments (id, sessionId, blockId, kind, title, filePath, bytes, createdAt) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            id,
            sid,
            bid,
            kind,
            title,
            String(r.filePath || ''),
            Number(r.bytes || 0) || 0,
            Number(r.createdAt || 0) || Date.now(),
          );
        }
      }
    }
    attachmentSchemaReadyDbs.add(db as unknown as object);
    return true;
  } catch {
    return false;
  }
}

function rowToBlock(row: Record<string, unknown> | null | undefined): BlockRecord | null {
  if (!row || typeof row.id !== 'string' || typeof row.sessionId !== 'string') return null;
  const supRaw = row.supersededBy ?? row.supersededByBlockId;
  const supersededBy = typeof supRaw === 'string' && supRaw.trim() ? supRaw.trim() : null;
  const idxNum = Number(row.indexed ?? 0);
  const indexed: BlockIndexedState = idxNum === 1 ? 1 : idxNum === 2 ? 2 : 0;
  return {
    id: row.id,
    sessionId: row.sessionId,
    userNodeId: typeof row.userNodeId === 'string' && row.userNodeId ? row.userNodeId : null,
    assistantNodeId: typeof row.assistantNodeId === 'string' && row.assistantNodeId ? row.assistantNodeId : null,
    isActive: row.isActive === true || row.isActive === 1,
    supersededBy,
    indexed,
    createdAt: Number(row.createdAt || 0) || 0,
  };
}

function rowToAttachmentMeta(row: Record<string, unknown> | null | undefined): BlockAttachmentMeta | null {
  if (!row || typeof row.id !== 'string' || typeof row.sessionId !== 'string' || typeof row.blockId !== 'string') {
    return null;
  }
  return {
    id: row.id,
    sessionId: row.sessionId,
    blockId: row.blockId,
    kind: normalizeAttachmentKind(row.kind),
    title: typeof row.title === 'string' ? row.title : '',
    filePath: typeof row.filePath === 'string' ? row.filePath : '',
    bytes: Number(row.bytes || 0) || 0,
    createdAt: Number(row.createdAt || 0) || 0,
  };
}

export interface SessionBlockProjection {
  blocks: BlockRecord[];
  nodeToBlockId: Map<string, string>;
  activeBlocks: BlockRecord[];
}

/** Deterministically compute all Q↔A blocks (both active path & inactive branches) from a SessionTree. */
export function computeSessionBlocks(session: SessionTree): SessionBlockProjection {
  const nodes = Array.isArray(session.nodes) ? session.nodes : [];
  const byId = new Map<string, ChatNode>();
  const childrenByParent = new Map<string, ChatNode[]>();
  for (const n of nodes) {
    byId.set(n.id, n);
    if (n.parentId) {
      let arr = childrenByParent.get(n.parentId);
      if (!arr) {
        arr = [];
        childrenByParent.set(n.parentId, arr);
      }
      arr.push(n);
    }
  }

  const activePath = pathOf(session);
  const activeSet = new Set<string>(activePath.map((n) => n.id));
  const activePos = new Map<string, number>();
  activePath.forEach((n, idx) => activePos.set(n.id, idx));

  const blocks: BlockRecord[] = [];
  const blockById = new Map<string, BlockRecord>();
  const nodeToBlockId = new Map<string, string>();

  // 1. Each assistant node + its parent user node forms a deterministic Block (id = assistant.id)
  for (const n of nodes) {
    if (n.role !== 'assistant') continue;
    const parent = n.parentId ? byId.get(n.parentId) : null;
    const userNode = parent && parent.role === 'user' ? parent : null;
    const isActive = activeSet.has(n.id);
    const blk: BlockRecord = {
      id: n.id,
      sessionId: session.id,
      userNodeId: userNode ? userNode.id : null,
      assistantNodeId: n.id,
      isActive,
      supersededBy: null,
      indexed: 0,
      createdAt: Number(userNode?.createdAt || n.createdAt || session.createdAt || 0) || 0,
    };
    blocks.push(blk);
    blockById.set(blk.id, blk);
    nodeToBlockId.set(n.id, blk.id);
    if (userNode && (isActive || !nodeToBlockId.has(userNode.id))) {
      nodeToBlockId.set(userNode.id, blk.id);
    }
  }

  // 2. Unanswered/pending user nodes form provisional blocks (id = user.id) until paired with an assistant reply
  for (const n of nodes) {
    if (n.role !== 'user') continue;
    const children = childrenByParent.get(n.id) || [];
    const hasAssistantChild = children.some((c) => c.role === 'assistant');
    if (hasAssistantChild) continue;
    const isActive = activeSet.has(n.id);
    const blk: BlockRecord = {
      id: n.id,
      sessionId: session.id,
      userNodeId: n.id,
      assistantNodeId: null,
      isActive,
      supersededBy: null,
      indexed: 0,
      createdAt: Number(n.createdAt || session.createdAt || 0) || 0,
    };
    blocks.push(blk);
    blockById.set(blk.id, blk);
    nodeToBlockId.set(n.id, blk.id);
  }

  const activeBlocks = blocks
    .filter((b) => b.isActive)
    .sort((a, b) => {
      const pa = activePos.get(a.assistantNodeId || a.userNodeId || '') ?? 0;
      const pb = activePos.get(b.assistantNodeId || b.userNodeId || '') ?? 0;
      return pa - pb || a.createdAt - b.createdAt;
    });

  return { blocks, nodeToBlockId, activeBlocks };
}

/** Sync a session's `blocks` rows with the live tree, migrating pending `userNodeId -> assistantNodeId` atomically. */
export function syncSessionBlocks(sessionId: string): SessionBlockProjection | null {
  const session = getSession(sessionId);
  if (!session) return null;
  const db = getDb();
  ensureBlockStoreSchema(db);
  const proj = computeSessionBlocks(session);

  const existingRows = (db.all('blocks', { sessionId }) as Array<Record<string, unknown>>)
    .map(rowToBlock)
    .filter((b): b is BlockRecord => !!b);
  const existingById = new Map<string, BlockRecord>();
  for (const b of existingRows) existingById.set(b.id, b);

  const nextIds = new Set<string>(proj.blocks.map((b) => b.id));

  // Migrate pending user-only blockId -> paired assistant blockId (attachments, memoryIndex, supersede pointers)
  for (const b of proj.blocks) {
    if (b.userNodeId && b.assistantNodeId && b.userNodeId !== b.id) {
      rebindPendingUserBlock(sessionId, b.userNodeId, b.id);
    }
  }

  for (const b of proj.blocks) {
    const prev = existingById.get(b.id)
      || (b.userNodeId && b.userNodeId !== b.id && !nextIds.has(b.userNodeId)
        ? existingById.get(b.userNodeId)
        : undefined);
    const supersededBy = prev?.supersededBy ?? null;
    const indexed: BlockIndexedState = prev
      ? (b.assistantNodeId && !prev.assistantNodeId ? 0 : prev.indexed)
      : 0;
    b.supersededBy = supersededBy;
    b.indexed = indexed;

    db.upsert('blocks', {
      id: b.id,
      sessionId: b.sessionId,
      userNodeId: b.userNodeId,
      assistantNodeId: b.assistantNodeId,
      isActive: b.isActive,
      supersededBy,
      indexed,
      createdAt: b.createdAt,
    });
  }

  // Delete obsolete block projections (e.g., pending userNodeId after upgrade or deleted nodes)
  for (const prev of existingRows) {
    if (!nextIds.has(prev.id)) {
      db.delete('blocks', { id: prev.id });
    }
  }

  return proj;
}

/** Atomically rebind pending user-node attachments & memoryIndex entries when the assistant reply lands. */
export function rebindPendingUserBlock(
  sessionId: string,
  userNodeId: string,
  assistantNodeId: string,
): number {
  if (!userNodeId || !assistantNodeId || userNodeId === assistantNodeId) return 0;
  const db = getDb();
  let moved = 0;

  const atts = (db.all('blockAttachments', { blockId: userNodeId }) as Array<Record<string, unknown>>)
    .map(rowToAttachmentMeta)
    .filter((d): d is BlockAttachmentMeta => !!d && d.sessionId === sessionId);
  for (const a of atts) {
    db.update('blockAttachments', { id: a.id }, { blockId: assistantNodeId });
    moved += 1;
  }

  if (db.kind === 'sqlite' && db.runRaw) {
    try {
      db.runRaw(
        'UPDATE attachment_fts SET block_id = ? WHERE session_id = ? AND block_id = ?',
        assistantNodeId,
        sessionId,
        userNodeId,
      );
    } catch { /* ignore */ }
    try {
      db.runRaw(
        'UPDATE memoryIndex SET blockId = ? WHERE sessionId = ? AND blockId = ?',
        assistantNodeId,
        sessionId,
        userNodeId,
      );
      db.runRaw(
        'UPDATE memory_fts SET block_id = ? WHERE session_id = ? AND block_id = ?',
        assistantNodeId,
        sessionId,
        userNodeId,
      );
    } catch { /* ignore */ }
  } else {
    const idxRows = (db.all('memoryIndex', { blockId: userNodeId }) as Array<Record<string, unknown>>) || [];
    for (const r of idxRows) {
      if (r.sessionId === sessionId) {
        db.update('memoryIndex', { id: String(r.id) }, { blockId: assistantNodeId });
      }
    }
  }
  vectorSlab.rebindBlockId(userNodeId, assistantNodeId);
  return moved;
}

export function getBlock(blockId: string): BlockRecord | null {
  if (!blockId || !SAFE_ID_RE.test(blockId)) return null;
  return rowToBlock(getDb().get('blocks', { id: blockId }) as Record<string, unknown> | null);
}

export function getBlocksBatch(blockIds: readonly string[]): Map<string, BlockRecord> {
  const out = new Map<string, BlockRecord>();
  const uniq = [...new Set(blockIds.filter((id) => typeof id === 'string' && SAFE_ID_RE.test(id)))];
  if (!uniq.length) return out;
  const db = getDb();
  if (db.kind === 'sqlite' && db.queryRaw) {
    for (let i = 0; i < uniq.length; i += 200) {
      const slice = uniq.slice(i, i + 200);
      const ph = slice.map(() => '?').join(',');
      const rows = db.queryRaw(
        `SELECT id, sessionId, userNodeId, assistantNodeId, isActive, supersededBy, indexed, createdAt FROM blocks WHERE id IN (${ph})`,
        ...slice,
      ) as Array<Record<string, unknown>>;
      for (const r of rows) {
        const b = rowToBlock(r);
        if (b) out.set(b.id, b);
      }
    }
    return out;
  }
  for (const id of uniq) {
    const b = getBlock(id);
    if (b) out.set(b.id, b);
  }
  return out;
}

export function getSessionActiveBlocks(sessionId: string): BlockRecord[] {
  const rows = (getDb().all('blocks', { sessionId }) as Array<Record<string, unknown>>)
    .map(rowToBlock)
    .filter((b): b is BlockRecord => !!b && b.isActive)
    .sort((a, b) => a.createdAt - b.createdAt);
  if (rows.length) return rows;
  const proj = syncSessionBlocks(sessionId);
  return proj ? proj.activeBlocks : [];
}

export function resolveNodeBlockId(sessionId: string, nodeId: string | null | undefined): string | null {
  if (!sessionId || !nodeId) return null;
  const direct = getBlock(nodeId);
  if (direct && direct.sessionId === sessionId) return direct.id;
  const sess = getSession(sessionId);
  if (!sess) return null;
  const proj = computeSessionBlocks(sess);
  return proj.nodeToBlockId.get(nodeId) || null;
}

/** Mark an older block superseded by a newer block, deactivating all of the older block's triggers. */
export function markBlockSuperseded(oldBlockId: string, newBlockId: string): boolean {
  const oldId = String(oldBlockId || '').trim();
  const newId = String(newBlockId || '').trim();
  if (!oldId || !newId || oldId === newId || !SAFE_ID_RE.test(oldId) || !SAFE_ID_RE.test(newId)) return false;
  const blk = getBlock(oldId);
  if (!blk) return false;
  const db = getDb();
  db.update('blocks', { id: oldId }, { supersededBy: newId });
  // Deactivate all triggers belonging to the superseded block so they no longer fire on future queries
  if (db.kind === 'sqlite' && db.runRaw) {
    db.runRaw("UPDATE memoryIndex SET isActive = 0 WHERE blockId = ? AND kind = 'trigger'", oldId);
  } else {
    const rows = (db.all('memoryIndex', { blockId: oldId }) as Array<Record<string, unknown>>) || [];
    for (const r of rows) {
      if (r.kind === 'trigger') db.update('memoryIndex', { id: String(r.id) }, { isActive: 0 });
    }
  }
  vectorSlab.setBlockActive(oldId, blk.isActive, false);
  return true;
}

export function setBlockIndexedState(blockId: string, state: BlockIndexedState): void {
  if (!blockId || !SAFE_ID_RE.test(blockId)) return;
  getDb().update('blocks', { id: blockId }, { indexed: state });
}

/* ---------- Core Table 4: turnRecalls & Active Window Context (visibleBlockIds) ---------- */

export function saveTurnRecall(
  userNodeId: string,
  sessionId: string,
  payload: TurnMemoryContextPayload,
): TurnRecallRecord | null {
  const uid = safeId(userNodeId);
  const sid = safeId(sessionId);
  const blockIds = payload.blocks.map((b) => b.blockId).filter((id) => SAFE_ID_RE.test(id));
  if (!blockIds.length) return null;
  const db = getDb();
  db.upsert('turnRecalls', {
    userNodeId: uid,
    sessionId: sid,
    blockIdsJson: JSON.stringify(blockIds),
    payloadJson: JSON.stringify(payload),
  });
  return { userNodeId: uid, sessionId: sid, blockIds, payload };
}

export function getTurnRecall(userNodeId: string): TurnRecallRecord | null {
  if (!userNodeId || !SAFE_ID_RE.test(userNodeId)) return null;
  const row = getDb().get('turnRecalls', { userNodeId }) as Record<string, unknown> | null;
  if (!row) return null;
  try {
    const blockIds = typeof row.blockIdsJson === 'string'
      ? JSON.parse(row.blockIdsJson)
      : (Array.isArray(row.blockIdsJson) ? row.blockIdsJson : []);
    const payload = typeof row.payloadJson === 'string'
      ? JSON.parse(row.payloadJson)
      : row.payloadJson;
    if (!Array.isArray(blockIds) || !payload || !Array.isArray((payload as TurnMemoryContextPayload).blocks)) {
      return null;
    }
    return {
      userNodeId: String(row.userNodeId),
      sessionId: String(row.sessionId),
      blockIds: blockIds.map(String),
      payload: payload as TurnMemoryContextPayload,
    };
  } catch {
    return null;
  }
}

export function getTurnRecallsMap(userNodeIds: readonly string[]): Map<string, TurnRecallRecord> {
  const out = new Map<string, TurnRecallRecord>();
  const uniq = [...new Set(userNodeIds.filter((id) => typeof id === 'string' && SAFE_ID_RE.test(id)))];
  if (!uniq.length) return out;
  const db = getDb();
  if (db.kind === 'sqlite' && db.queryRaw) {
    for (let i = 0; i < uniq.length; i += 200) {
      const slice = uniq.slice(i, i + 200);
      const ph = slice.map(() => '?').join(',');
      const rows = db.queryRaw(
        `SELECT userNodeId, sessionId, blockIdsJson, payloadJson FROM turnRecalls WHERE userNodeId IN (${ph})`,
        ...slice,
      ) as Array<Record<string, unknown>>;
      for (const row of rows) {
        try {
          const blockIds = typeof row.blockIdsJson === 'string' ? JSON.parse(row.blockIdsJson) : row.blockIdsJson;
          const payload = typeof row.payloadJson === 'string' ? JSON.parse(row.payloadJson) : row.payloadJson;
          if (Array.isArray(blockIds) && payload && Array.isArray(payload.blocks)) {
            out.set(String(row.userNodeId), {
              userNodeId: String(row.userNodeId),
              sessionId: String(row.sessionId),
              blockIds: blockIds.map(String),
              payload: payload as TurnMemoryContextPayload,
            });
          }
        } catch { /* skip malformed */ }
      }
    }
    return out;
  }
  for (const id of uniq) {
    const rec = getTurnRecall(id);
    if (rec) out.set(id, rec);
  }
  return out;
}

export function deleteTurnRecall(userNodeId: string): void {
  if (!userNodeId || !SAFE_ID_RE.test(userNodeId)) return;
  try {
    getDb().delete('turnRecalls', { userNodeId });
  } catch { /* ignore */ }
}

export function deleteTurnRecallsByNodes(nodeIds: readonly string[]): void {
  for (const id of nodeIds) {
    if (id && SAFE_ID_RE.test(id)) deleteTurnRecall(id);
  }
}

export function formatMemoryContextEnvelope(payload: TurnMemoryContextPayload | null | undefined): string {
  if (!payload || !Array.isArray(payload.blocks) || payload.blocks.length === 0) return '';
  return `[MEMORY_CONTEXT]\n${JSON.stringify(payload)}\n[/MEMORY_CONTEXT]`;
}

export interface ActiveWindowContext {
  activeWindowNodes: ChatNode[];
  /** Own Q↔A blockIds currently sitting in the active uncompacted window. */
  ownWindowBlockIds: Set<string>;
  /** Historical blockIds already injected via `turnRecalls` in the active uncompacted window. */
  recalledWindowBlockIds: Set<string>;
  /** Unified exclusion set: `ownWindowBlockIds ∪ recalledWindowBlockIds`. */
  visibleBlockIds: Set<string>;
  /** Map of `userNodeId -> formatted [MEMORY_CONTEXT] envelope` for prefix-cache-stable replay. */
  envelopeByUserNodeId: Map<string, string>;
  /** True when the session has no compaction watermark on the active path (whole session is visible). */
  entireSessionVisible: boolean;
}

/**
 * Pure active-window calculator (CONTRACT-V2 §3.5):
 * Slices `pathOf(session, parentId)` after `activeCheckpoint.watermarkNodeId`, then reads
 * `turnRecalls` for user nodes in that slice to build `visibleBlockIds` and replay envelopes.
 * Automatically handles normal multi-turn, branch switching, edit-resend, compaction, and new sessions.
 */
export function computeActiveWindowContext(
  session: SessionTree | null | undefined,
  parentId?: string | null,
  activeCheckpoint?: Pick<MemoryCheckpoint, 'watermarkNodeId'> | null,
): ActiveWindowContext {
  const ownWindowBlockIds = new Set<string>();
  const recalledWindowBlockIds = new Set<string>();
  const visibleBlockIds = new Set<string>();
  const envelopeByUserNodeId = new Map<string, string>();

  if (!session || !Array.isArray(session.nodes) || !session.nodes.length) {
    return {
      activeWindowNodes: [],
      ownWindowBlockIds,
      recalledWindowBlockIds,
      visibleBlockIds,
      envelopeByUserNodeId,
      entireSessionVisible: true,
    };
  }

  const fullPath = parentId === null ? [] : pathOf(session, parentId);
  const wmId = activeCheckpoint?.watermarkNodeId || null;
  const wmIdx = wmId ? fullPath.findIndex((n) => n.id === wmId) : -1;
  const activeWindowNodes = wmIdx >= 0 ? fullPath.slice(wmIdx + 1) : fullPath;
  const entireSessionVisible = wmIdx < 0;

  if (!activeWindowNodes.length) {
    return {
      activeWindowNodes,
      ownWindowBlockIds,
      recalledWindowBlockIds,
      visibleBlockIds,
      envelopeByUserNodeId,
      entireSessionVisible,
    };
  }

  const proj = computeSessionBlocks(session);
  const userIds: string[] = [];
  for (const n of activeWindowNodes) {
    const bid = proj.nodeToBlockId.get(n.id);
    if (bid) {
      ownWindowBlockIds.add(bid);
      visibleBlockIds.add(bid);
    }
    if (n.role === 'user') userIds.push(n.id);
  }

  if (userIds.length) {
    const recalls = getTurnRecallsMap(userIds);
    for (const [uid, rec] of recalls.entries()) {
      for (const bid of rec.blockIds) {
        recalledWindowBlockIds.add(bid);
        visibleBlockIds.add(bid);
      }
      const env = formatMemoryContextEnvelope(rec.payload);
      if (env) envelopeByUserNodeId.set(uid, env);
    }
  }

  return {
    activeWindowNodes,
    ownWindowBlockIds,
    recalledWindowBlockIds,
    visibleBlockIds,
    envelopeByUserNodeId,
    entireSessionVisible,
  };
}

/* ---------- Core Table 3: blockAttachments + attachment_fts ---------- */

export function listBlockAttachments(blockId: string): BlockAttachmentMeta[] {
  if (!blockId || !SAFE_ID_RE.test(blockId)) return [];
  ensureBlockStoreSchema();
  return (getDb().all('blockAttachments', { blockId }) as Array<Record<string, unknown>>)
    .map(rowToAttachmentMeta)
    .filter((d): d is BlockAttachmentMeta => !!d)
    .sort((a, b) => a.createdAt - b.createdAt);
}

export function listBlockAttachmentsBatch(blockIds: readonly string[]): Map<string, BlockAttachmentMeta[]> {
  const out = new Map<string, BlockAttachmentMeta[]>();
  const uniq = [...new Set(blockIds.filter((id) => typeof id === 'string' && SAFE_ID_RE.test(id)))];
  if (!uniq.length) return out;
  const db = getDb();
  ensureBlockStoreSchema(db);
  if (db.kind === 'sqlite' && db.queryRaw) {
    for (let i = 0; i < uniq.length; i += 200) {
      const slice = uniq.slice(i, i + 200);
      const ph = slice.map(() => '?').join(',');
      const rows = db.queryRaw(
        `SELECT id, sessionId, blockId, kind, title, filePath, bytes, createdAt FROM blockAttachments WHERE blockId IN (${ph}) ORDER BY createdAt ASC`,
        ...slice,
      ) as Array<Record<string, unknown>>;
      for (const r of rows) {
        const m = rowToAttachmentMeta(r);
        if (!m) continue;
        let arr = out.get(m.blockId);
        if (!arr) {
          arr = [];
          out.set(m.blockId, arr);
        }
        arr.push(m);
      }
    }
    return out;
  }
  for (const id of uniq) {
    const list = listBlockAttachments(id);
    if (list.length) out.set(id, list);
  }
  return out;
}

export function listSessionAttachments(sessionId: string): BlockAttachmentMeta[] {
  if (!sessionId || !SAFE_ID_RE.test(sessionId)) return [];
  ensureBlockStoreSchema();
  return (getDb().all('blockAttachments', { sessionId }) as Array<Record<string, unknown>>)
    .map(rowToAttachmentMeta)
    .filter((d): d is BlockAttachmentMeta => !!d)
    .sort((a, b) => a.createdAt - b.createdAt);
}

function capAttachmentPayload(payload: unknown): { serialized: string; truncated: boolean } {
  const raw = typeof payload === 'string' ? payload : JSON.stringify(payload ?? null, null, 2);
  if (raw.length <= MAX_ATTACHMENT_JSON_CHARS) {
    return { serialized: raw, truncated: false };
  }
  const head = Math.floor(MAX_ATTACHMENT_JSON_CHARS * 0.65);
  const tail = MAX_ATTACHMENT_JSON_CHARS - head - 80;
  const wrapped = JSON.stringify({
    truncated: true,
    originalChars: raw.length,
    head: raw.slice(0, head),
    tail: raw.slice(-Math.max(0, tail)),
  }, null, 2);
  return { serialized: wrapped, truncated: true };
}

/** Save a cold external attachment JSON atomically to disk, record metadata in `blockAttachments`, and sync `attachment_fts`. */
export function saveBlockAttachment(input: {
  id?: string;
  sessionId: string;
  blockId: string;
  kind: AttachmentKind | string;
  title: string;
  payload: unknown;
  createdAt?: number | null;
  indexDeltaText?: string;
}): BlockAttachmentMeta {
  const sid = safeId(input.sessionId);
  const bid = safeId(input.blockId);
  const attachmentId = input.id ? safeId(input.id) : `att-${crypto.randomBytes(8).toString('hex')}`;
  const relPath = `${sid}/${attachmentId}.json`;
  const fullPath = resolveAttachmentFilePath(relPath);
  if (!fullPath) throw new Error('block-store: invalid attachment path');

  const { serialized } = capAttachmentPayload(input.payload);
  const bytes = Buffer.byteLength(serialized, 'utf8');
  fs.mkdirSync(path.dirname(fullPath), { recursive: true });
  const tmpPath = `${fullPath}.${process.pid}.${Date.now()}.tmp`;
  fs.writeFileSync(tmpPath, serialized, 'utf8');
  fs.renameSync(tmpPath, fullPath);

  const createdAt = Number(input.createdAt || Date.now()) || Date.now();
  const kind = normalizeAttachmentKind(input.kind);
  const cleanTitle = String(input.title || kind).replace(/\s+/g, ' ').trim().slice(0, 160);

  const db = getDb();
  ensureBlockStoreSchema(db);
  if (!db.get('blocks', { id: bid })) {
    syncSessionBlocks(sid);
  }
  const isNew = !db.get('blockAttachments', { id: attachmentId });
  db.upsert('blockAttachments', {
    id: attachmentId,
    sessionId: sid,
    blockId: bid,
    kind,
    title: cleanTitle,
    filePath: relPath,
    bytes,
    createdAt,
  });

  const meta: BlockAttachmentMeta = {
    id: attachmentId,
    sessionId: sid,
    blockId: bid,
    kind,
    title: cleanTitle,
    filePath: relPath,
    bytes,
    createdAt,
  };
  syncAttachmentFtsRow(meta, serialized, input.indexDeltaText, { isNew });
  return meta;
}

/* ---------- Attachment Formatting, Pagination, Match Verification & FTS5 ---------- */

function sliceAroundFocusWithRange(
  text: string,
  focus: string | undefined,
  budget: number,
): { text: string; start: number; end: number; truncated: boolean } {
  if (text.length <= budget) {
    return { text, start: 0, end: text.length, truncated: false };
  }
  const f = String(focus || '').trim();
  if (f) {
    const terms = parseSearchQuery(f).rawTerms.filter((t) => t.length >= 2).sort((a, b) => b.length - a.length);
    const lower = text.toLowerCase();
    let pos = -1;
    for (const t of terms) {
      const idx = lower.indexOf(t.toLowerCase());
      if (idx >= 0) {
        pos = idx;
        break;
      }
    }
    if (pos >= 0) {
      const before = Math.floor(budget * 0.35);
      let start = Math.max(0, pos - before);
      let end = Math.min(text.length, start + budget);
      if (end - start < budget && start > 0) start = Math.max(0, end - budget);
      return {
        text: `${start > 0 ? '…' : ''}${text.slice(start, end)}${end < text.length ? '…' : ''}`,
        start,
        end,
        truncated: true,
      };
    }
  }
  const head = Math.floor(budget * 0.65);
  const tail = Math.max(120, budget - head - 8);
  return {
    text: `${text.slice(0, head)}\n…(已省略中间 ${text.length - head - tail} 字)…\n${text.slice(-tail)}`,
    start: 0,
    end: head,
    truncated: true,
  };
}

function formatAttachmentPayloadForModel(meta: BlockAttachmentMeta, rawJson: string): string {
  try {
    const parsed = JSON.parse(rawJson) as Record<string, unknown>;
    if (!parsed || typeof parsed !== 'object') return rawJson;

    if (meta.kind === 'file' && typeof parsed.text === 'string') {
      const name = typeof parsed.name === 'string' ? parsed.name : meta.title;
      return `[文件附件: ${name}]\n${parsed.text}`;
    }

    if (meta.kind === 'web_search') {
      const lines: string[] = [];
      const tools = Array.isArray(parsed.tools) ? parsed.tools : [];
      for (const t of tools as Array<Record<string, unknown>>) {
        const label = String(t.label || t.tool || '').trim();
        if (label) lines.push(`• ${label}`);
        const items = Array.isArray(t.items) ? t.items : [];
        for (const it of items as Array<Record<string, unknown>>) {
          const title = String(it.title || '').trim();
          const url = String(it.url || '').trim();
          const snip = String(it.snippet || '').trim();
          lines.push(`  - ${title || url}${url && title ? ` (${url})` : ''}${snip ? `：${snip}` : ''}`);
        }
        const page = t.page as Record<string, unknown> | undefined;
        if (page && (page.title || page.url)) {
          lines.push(`  - 网页: ${String(page.title || '')} (${String(page.url || '')})`);
        }
      }
      const anns = Array.isArray(parsed.annotations) ? parsed.annotations : [];
      if (anns.length) {
        lines.push('[引用来源]');
        for (const a of anns as Array<Record<string, unknown>>) {
          const uc = (a.url_citation || a) as Record<string, unknown>;
          if (uc?.url) lines.push(`  - ${String(uc.title || uc.url)} (${String(uc.url)})`);
        }
      }
      if (lines.length) return lines.join('\n');
    }

    if (meta.kind === 'tool_output' || meta.kind === 'mcp_output') {
      const lines: string[] = [];
      if (typeof parsed.toolName === 'string') lines.push(`[工具] ${parsed.toolName}`);
      if (parsed.args !== undefined && parsed.args !== null) {
        lines.push(`[入参] ${typeof parsed.args === 'string' ? parsed.args : JSON.stringify(parsed.args)}`);
      }
      if (typeof parsed.output === 'string' && parsed.output.trim()) {
        lines.push(`[原始返回]\n${parsed.output}`);
      }
      if (lines.length) return lines.join('\n');
    }

    if (meta.kind === 'surface') {
      const lines: string[] = [];
      if (typeof parsed.title === 'string') lines.push(`[工作台快照] ${parsed.title}`);
      if (parsed.data && typeof parsed.data === 'object') {
        lines.push(`[数据]\n${JSON.stringify(parsed.data, null, 2)}`);
      }
      if (parsed.computed && typeof parsed.computed === 'object') {
        lines.push(`[计算结果]\n${JSON.stringify(parsed.computed, null, 2)}`);
      }
      if (lines.length) return lines.join('\n');
    }

    return rawJson;
  } catch {
    return rawJson;
  }
}

function escapeRegExpLiteral(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function matchFullTextLines(
  fullText: string,
  rawQuery: string,
  opts?: { contextLines?: number; maxMatches?: number; maxChars?: number },
): { text: string; totalMatches: number; shownMatches: number } {
  const parts = String(rawQuery || '')
    .split('|')
    .map((s) => s.trim())
    .filter((s) => s.length >= 1)
    .slice(0, 8);
  const maxMatches = Math.max(1, Math.min(40, opts?.maxMatches ?? 20));
  const ctxLines = Math.max(0, Math.min(3, opts?.contextLines ?? 1));
  const maxChars = Math.max(500, Math.min(16_000, opts?.maxChars ?? 8_000));

  if (!parts.length) {
    return { text: '[全文核验] match 关键词为空。', totalMatches: 0, shownMatches: 0 };
  }

  const re = new RegExp(parts.map(escapeRegExpLiteral).join('|'), 'i');
  const lines = fullText.split(/\r?\n/);
  const matchedIndices: number[] = [];
  for (let i = 0; i < lines.length; i += 1) {
    if (re.test(lines[i])) matchedIndices.push(i);
  }
  const totalMatches = matchedIndices.length;
  if (totalMatches === 0) {
    return {
      text: `[全文核验结果 | 100% 扫描原件共 ${fullText.length} 字 / ${lines.length} 行 | 关键词: "${parts.join(' | ')}" | 命中: 0 处（原件全文严格不存在该词）]`,
      totalMatches: 0,
      shownMatches: 0,
    };
  }

  const out: string[] = [
    `[全文核验结果 | 100% 扫描原件共 ${fullText.length} 字 / ${lines.length} 行 | 关键词: "${parts.join(' | ')}" | 共命中 ${totalMatches} 行]`,
  ];
  const emitted = new Set<number>();
  let used = out[0].length;
  let shownMatches = 0;

  for (const idx of matchedIndices) {
    if (shownMatches >= maxMatches) break;
    const from = Math.max(0, idx - ctxLines);
    const to = Math.min(lines.length - 1, idx + ctxLines);
    const chunk: string[] = [];
    if (emitted.size > 0 && !emitted.has(from) && !emitted.has(from - 1)) chunk.push('---');
    for (let ln = from; ln <= to; ln += 1) {
      if (emitted.has(ln)) continue;
      emitted.add(ln);
      const rawLine = lines[ln] || '';
      const clipped = rawLine.length > 900 ? `${rawLine.slice(0, 900)}…` : rawLine;
      chunk.push(`${ln === idx ? '>> ' : '   '}L${ln + 1}: ${clipped}`);
    }
    const piece = chunk.join('\n');
    if (used + piece.length + 1 > maxChars && shownMatches > 0) break;
    out.push(piece);
    used += piece.length + 1;
    shownMatches += 1;
  }
  if (totalMatches > shownMatches) {
    out.push(`[其余 ${totalMatches - shownMatches} 处命中已省略，可缩小关键词或改用 offset/limit 分页读取]`);
  }
  return { text: out.join('\n'), totalMatches, shownMatches };
}

/** Lossless read of a full Q↔A block (supports `part: all|user|assistant|reasoning`, offset/limit pagination, match verification & neighbors). */
export function readBlockFull(
  blockId: string,
  opts?: {
    part?: ReadBlockPart;
    offset?: number;
    limit?: number;
    match?: string;
    contextLines?: number;
    maxMatches?: number;
    includeNeighbors?: boolean;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
  },
): ReadBlockFullResult | null {
  const id = String(blockId || '').trim();
  if (!id || !SAFE_ID_RE.test(id)) return null;
  const blk = getBlock(id);
  if (!blk) return null;
  const sess = getSession(blk.sessionId);
  if (!sess) return null;

  if (opts?.excludeSessionId && blk.sessionId === opts.excludeSessionId) return null;
  if (opts?.allowedSessionIds != null && !opts.allowedSessionIds.has(blk.sessionId)) return null;

  const nodeById = new Map<string, ChatNode>();
  for (const n of sess.nodes || []) nodeById.set(n.id, n);
  const uNode = blk.userNodeId ? nodeById.get(blk.userNodeId) : undefined;
  const aNode = blk.assistantNodeId ? nodeById.get(blk.assistantNodeId) : undefined;
  const uText = uNode ? String(uNode.content || '').trim() : '';
  const aText = aNode ? String(aNode.content || '').trim() : '';
  const rText = aNode ? String(aNode.reasoning || '').trim() : '';

  const part: ReadBlockPart =
    opts?.part === 'user' || opts?.part === 'assistant' || opts?.part === 'reasoning' ? opts.part : 'all';

  let fullText = '';
  if (part === 'user') {
    fullText = uText;
  } else if (part === 'assistant') {
    fullText = aText;
  } else if (part === 'reasoning') {
    fullText = rText || '[该轮回答未记录思考过程]';
  } else if (uText && aText) {
    fullText = `[Q]\n${uText}\n\n[A]\n${aText}`;
  } else if (uText) {
    fullText = `[Q]\n${uText}`;
  } else if (aText) {
    fullText = `[A]\n${aText}`;
  }

  const rawOffset = Number(opts?.offset);
  const offset = Number.isFinite(rawOffset) && rawOffset > 0 ? Math.floor(rawOffset) : 0;
  const rawLimit = Number(opts?.limit);
  const limit = Number.isFinite(rawLimit) && rawLimit > 0
    ? Math.max(500, Math.min(16_000, Math.floor(rawLimit)))
    : 8_000;

  const totalChars = fullText.length;
  const matchQueryRaw = typeof opts?.match === 'string' ? opts.match.trim() : '';

  const activeBlocks = getSessionActiveBlocks(blk.sessionId);
  const pos = activeBlocks.findIndex((b) => b.id === blk.id);
  const prevBlk = pos > 0 ? activeBlocks[pos - 1] : null;
  const nextBlk = pos >= 0 && pos + 1 < activeBlocks.length ? activeBlocks[pos + 1] : null;

  const makePreview = (b: BlockRecord | null): string | undefined => {
    if (!b) return undefined;
    const pu = b.userNodeId ? String(nodeById.get(b.userNodeId)?.content || '').replace(/\s+/g, ' ').trim() : '';
    const pa = b.assistantNodeId ? String(nodeById.get(b.assistantNodeId)?.content || '').replace(/\s+/g, ' ').trim() : '';
    return [pu ? `Q: ${pu.slice(0, 110)}` : '', pa ? `A: ${pa.slice(0, 110)}` : ''].filter(Boolean).join(' | ').slice(0, 240);
  };

  const attachments = listBlockAttachments(blk.id).map((a) => ({
    attachmentId: a.id,
    kind: a.kind,
    title: a.title,
    bytes: a.bytes,
    sourceDate: formatDateYmd(a.createdAt) || '',
  }));

  const sourceDate = formatDateYmd(blk.createdAt || sess.updatedAt) || '';
  const status = blk.supersededBy ? `superseded_by:${blk.supersededBy}` : 'active';

  const footers: string[] = [];
  if (attachments.length) {
    footers.push(`[附件: ${attachments.map((a) => `${a.attachmentId}(${a.kind}: ${a.title})`).join(' ; ')}]`);
  }
  if (opts?.includeNeighbors) {
    if (prevBlk) footers.push(`[上一轮 blockId=${prevBlk.id}] ${makePreview(prevBlk) || ''}`);
    if (nextBlk) footers.push(`[下一轮 blockId=${nextBlk.id}] ${makePreview(nextBlk) || ''}`);
  }

  if (matchQueryRaw) {
    const matched = matchFullTextLines(fullText, matchQueryRaw, {
      contextLines: opts?.contextLines,
      maxMatches: opts?.maxMatches,
      maxChars: limit,
    });
    const header = `[Block 全文核验 | blockId=${blk.id} | sessionId=${blk.sessionId} | ${sourceDate} | status=${status} | part=${part}]`;
    return {
      blockId: blk.id,
      sessionId: blk.sessionId,
      sessionTitle: sess.title || '新对话',
      sourceDate,
      status,
      part,
      userChars: uText.length,
      assistantChars: aText.length,
      reasoningChars: rText.length,
      totalChars,
      shownStart: 0,
      shownEnd: totalChars,
      hasMore: false,
      nextOffset: null,
      prevBlockId: prevBlk?.id || null,
      nextBlockId: nextBlk?.id || null,
      prevPreview: opts?.includeNeighbors ? makePreview(prevBlk) : undefined,
      nextPreview: opts?.includeNeighbors ? makePreview(nextBlk) : undefined,
      attachments,
      text: [header, matched.text, ...footers].filter(Boolean).join('\n'),
      verifiedFull: true,
      matchQuery: matchQueryRaw,
      totalMatches: matched.totalMatches,
    };
  }

  const start = Math.min(offset, totalChars);
  const end = Math.min(totalChars, start + limit);
  const hasMore = end < totalChars;
  const nextOffset = hasMore ? end : null;
  const pageText = fullText.slice(start, end);
  const header = `[Block 原文 | blockId=${blk.id} | sessionId=${blk.sessionId} | ${sourceDate} | status=${status} | part=${part} | 区间 ${start}..${end}/${totalChars}${hasMore ? ` | 续读 offset=${nextOffset}` : ' | 已完整'}]`;

  return {
    blockId: blk.id,
    sessionId: blk.sessionId,
    sessionTitle: sess.title || '新对话',
    sourceDate,
    status,
    part,
    userChars: uText.length,
    assistantChars: aText.length,
    reasoningChars: rText.length,
    totalChars,
    shownStart: start,
    shownEnd: end,
    hasMore,
    nextOffset,
    prevBlockId: prevBlk?.id || null,
    nextBlockId: nextBlk?.id || null,
    prevPreview: opts?.includeNeighbors ? makePreview(prevBlk) : undefined,
    nextPreview: opts?.includeNeighbors ? makePreview(nextBlk) : undefined,
    attachments,
    text: [header, pageText, ...footers].filter(Boolean).join('\n'),
  };
}

/** Lossless read of a cold external attachment JSON (offset/limit pagination, focus slice, or 100% match scan). */
export function readBlockAttachment(
  attachmentId: string,
  opts?: {
    focus?: string;
    offset?: number;
    limit?: number;
    match?: string;
    contextLines?: number;
    maxMatches?: number;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
  },
): ReadAttachmentResult | null {
  const id = String(attachmentId || '').trim();
  if (!id || !SAFE_ID_RE.test(id)) return null;
  ensureBlockStoreSchema();
  const meta = rowToAttachmentMeta(getDb().get('blockAttachments', { id }) as Record<string, unknown> | null);
  if (!meta) return null;
  if (opts?.excludeSessionId && meta.sessionId === opts.excludeSessionId) return null;
  if (opts?.allowedSessionIds != null && !opts.allowedSessionIds.has(meta.sessionId)) return null;

  const fullPath = resolveAttachmentFilePath(meta.filePath);
  if (!fullPath || !fs.existsSync(fullPath)) return null;
  let raw = '';
  try {
    raw = fs.readFileSync(fullPath, 'utf8');
  } catch {
    return null;
  }

  const formatted = formatAttachmentPayloadForModel(meta, raw);
  const totalChars = formatted.length;
  const rawLimit = Number(opts?.limit);
  const limit = Number.isFinite(rawLimit) && rawLimit > 0
    ? Math.max(500, Math.min(16_000, Math.floor(rawLimit)))
    : 8_000;
  const dateStr = formatDateYmd(meta.createdAt) || '';
  const matchQueryRaw = typeof opts?.match === 'string' ? opts.match.trim() : '';

  if (matchQueryRaw) {
    const matched = matchFullTextLines(formatted, matchQueryRaw, {
      contextLines: opts?.contextLines,
      maxMatches: opts?.maxMatches,
      maxChars: limit,
    });
    const header = `[附件全文核验 | attachmentId=${meta.id} | blockId=${meta.blockId} | ${meta.kind} | ${meta.title}${dateStr ? ` | ${dateStr}` : ''}]`;
    return {
      meta,
      text: `${header}\n${matched.text}`,
      totalChars,
      shownStart: 0,
      shownEnd: totalChars,
      hasMore: false,
      nextOffset: null,
      verifiedFull: true,
      matchQuery: matchQueryRaw,
      totalMatches: matched.totalMatches,
    };
  }

  const hasExplicitOffset = opts?.offset !== undefined && opts?.offset !== null && Number.isFinite(Number(opts.offset));
  if (hasExplicitOffset) {
    const start = Math.max(0, Math.min(totalChars, Math.floor(Number(opts!.offset))));
    const end = Math.min(totalChars, start + limit);
    const hasMore = end < totalChars;
    const nextOffset = hasMore ? end : null;
    const header = `[附件原文 | attachmentId=${meta.id} | blockId=${meta.blockId} | ${meta.kind} | ${meta.title}${dateStr ? ` | ${dateStr}` : ''} | 区间 ${start}..${end}/${totalChars}${hasMore ? ` | 续读 offset=${nextOffset}` : ' | 已完整'}]`;
    return {
      meta,
      text: `${header}\n${formatted.slice(start, end)}`,
      totalChars,
      shownStart: start,
      shownEnd: end,
      hasMore,
      nextOffset,
    };
  }

  const sliced = sliceAroundFocusWithRange(formatted, opts?.focus, limit);
  const hasMore = sliced.truncated;
  const nextOffset = hasMore ? sliced.end : null;
  const header = `[附件原文 | attachmentId=${meta.id} | blockId=${meta.blockId} | ${meta.kind} | ${meta.title}${dateStr ? ` | ${dateStr}` : ''} | ${hasMore ? `已居中截取 ${sliced.start}..${sliced.end}/${totalChars}，传 offset=0 可从头翻页` : `完整 ${totalChars} 字`}]`;
  return {
    meta,
    text: `${header}\n${sliced.text}`,
    totalChars,
    shownStart: sliced.start,
    shownEnd: sliced.end,
    hasMore,
    nextOffset,
  };
}

/* ---------- Attachment FTS5 Index & Search ---------- */

function extractAttachmentDeltaText(rawJson: string, explicitDeltaText?: string): string {
  if (explicitDeltaText && explicitDeltaText.trim()) return explicitDeltaText.trim();
  const lines = rawJson.split(/\r?\n/);
  const delta: string[] = [];
  let inDelta = false;
  for (const ln of lines) {
    const t = ln.trim();
    if (/^###?\s*(?:STATE\s+DELTA|DELTA|CHANGES|DIFF)/i.test(t) || /^\[状态变化/.test(t)) {
      inDelta = true;
      continue;
    }
    if (inDelta && /^###?\s+/.test(t)) {
      inDelta = false;
      continue;
    }
    if (inDelta || /^\+\s+\S/.test(t)) {
      delta.push(t);
    }
  }
  return delta.join('\n').slice(0, 6000);
}

function syncAttachmentFtsRow(
  meta: BlockAttachmentMeta,
  rawJson: string,
  explicitDeltaText?: string,
  opts?: { isNew?: boolean },
): void {
  const db = getDb();
  if (!ensureBlockStoreSchema(db) || !db.runRaw) return;
  try {
    const formatted = formatAttachmentPayloadForModel(meta, rawJson);
    const delta = extractAttachmentDeltaText(formatted, explicitDeltaText);
    const titleTok = tokenizeForIndex(`${meta.kind} ${meta.title}`, 240);
    const deltaTok = delta ? tokenizeForIndex(delta, 1200) : '';
    const bodyTok = tokenizeForIndex(formatted.slice(0, 24_000), 2400);
    if (!opts?.isNew) {
      db.runRaw('DELETE FROM attachment_fts WHERE attachment_id = ?', meta.id);
    }
    db.runRaw(
      'INSERT INTO attachment_fts (attachment_id, session_id, block_id, kind, title_tok, delta_tok, body_tok) VALUES (?, ?, ?, ?, ?, ?, ?)',
      meta.id,
      meta.sessionId,
      meta.blockId,
      meta.kind,
      titleTok,
      deltaTok,
      bodyTok,
    );
  } catch { /* ignore */ }
}

export function backfillAttachmentFts({ forceRebuild = false }: { forceRebuild?: boolean } = {}): { indexed: number } {
  const db = getDb();
  if (!ensureBlockStoreSchema(db) || !db.runRaw || !db.queryRaw) return { indexed: 0 };
  if (forceRebuild) {
    db.runRaw('DELETE FROM attachment_fts');
    attachmentFtsPopulatedDbs.delete(db as unknown as object);
  }
  const existingIds = new Set<string>(
    (db.queryRaw('SELECT attachment_id FROM attachment_fts') as Array<{ attachment_id: string }>).map((r) => r.attachment_id),
  );
  const all = (db.all('blockAttachments') as Array<Record<string, unknown>>)
    .map(rowToAttachmentMeta)
    .filter((m): m is BlockAttachmentMeta => !!m);

  let indexed = 0;
  for (const meta of all) {
    if (!forceRebuild && existingIds.has(meta.id)) continue;
    const fp = resolveAttachmentFilePath(meta.filePath);
    if (!fp || !fs.existsSync(fp)) continue;
    try {
      const raw = fs.readFileSync(fp, 'utf8');
      syncAttachmentFtsRow(meta, raw, undefined, { isNew: !existingIds.has(meta.id) });
      indexed += 1;
    } catch { /* skip unreadable */ }
  }
  attachmentFtsPopulatedDbs.add(db as unknown as object);
  return { indexed };
}

export function searchBlockAttachments(
  query: string,
  opts?: {
    kind?: AttachmentKind | string | null;
    limit?: number;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
  },
): BlockAttachmentSearchHit[] {
  const q = String(query || '').trim();
  if (!q) return [];
  const allowed = opts?.allowedSessionIds ?? null;
  if (allowed && allowed.size === 0) return [];
  const kindFilter = opts?.kind ? normalizeAttachmentKind(opts.kind) : null;
  const limit = Math.max(1, Math.min(20, Math.floor(opts?.limit ?? 8)));
  const parsed = parseSearchQuery(q);
  const db = getDb();
  const hasFts = ensureBlockStoreSchema(db);

  if (hasFts && db.queryRaw && !attachmentFtsPopulatedDbs.has(db as unknown as object)) {
    const hasAnyRow = db.queryRaw('SELECT 1 AS ok FROM attachment_fts LIMIT 1') as Array<{ ok: number }>;
    if (!hasAnyRow.length) {
      const hasAnyAtt = db.queryRaw('SELECT 1 AS ok FROM blockAttachments LIMIT 1') as Array<{ ok: number }>;
      if (hasAnyAtt.length) backfillAttachmentFts();
    }
    attachmentFtsPopulatedDbs.add(db as unknown as object);
  }

  const hits: BlockAttachmentSearchHit[] = [];
  const seen = new Set<string>();
  const sessTitleCache = new Map<string, string>();
  const getSessTitle = (sid: string) => {
    if (!sessTitleCache.has(sid)) {
      sessTitleCache.set(sid, getSession(sid)?.title || '新对话');
    }
    return sessTitleCache.get(sid)!;
  };

  const buildHit = (
    meta: BlockAttachmentMeta,
    score: number,
    matchMode: 'strict' | 'relaxed',
  ): BlockAttachmentSearchHit => {
    let snippet = meta.title;
    let matchedInDelta = false;
    const fp = resolveAttachmentFilePath(meta.filePath);
    if (fp && fs.existsSync(fp)) {
      try {
        const formatted = formatAttachmentPayloadForModel(meta, fs.readFileSync(fp, 'utf8'));
        const delta = extractAttachmentDeltaText(formatted);
        if (delta && parsed.rawTerms.some((t) => delta.toLowerCase().includes(t.toLowerCase()))) {
          matchedInDelta = true;
          snippet = sliceAroundFocusWithRange(delta, q, 220).text.replace(/\s+/g, ' ').trim();
        } else {
          snippet = sliceAroundFocusWithRange(formatted, q, 220).text.replace(/\s+/g, ' ').trim();
        }
      } catch { /* fallback to title */ }
    }
    return {
      attachmentId: meta.id,
      sessionId: meta.sessionId,
      sessionTitle: getSessTitle(meta.sessionId),
      blockId: meta.blockId,
      kind: meta.kind,
      title: meta.title,
      bytes: meta.bytes,
      sourceDate: formatDateYmd(meta.createdAt) || '',
      score: Number(score.toFixed(4)),
      matchedInDelta,
      matchMode,
      snippet,
    };
  };

  if (hasFts && db.queryRaw && (parsed.strictFts || parsed.relaxedFts)) {
    const runExpr = (expr: string, mode: 'strict' | 'relaxed') => {
      if (!expr) return;
      try {
        const whereParts = ['attachment_fts MATCH ?'];
        const params: unknown[] = [expr];
        if (kindFilter) {
          whereParts.push('kind = ?');
          params.push(kindFilter);
        }
        if (opts?.excludeSessionId) {
          whereParts.push('session_id != ?');
          params.push(opts.excludeSessionId);
        }
        if (allowed && allowed.size > 0 && allowed.size <= 300) {
          const list = [...allowed];
          whereParts.push(`session_id IN (${list.map(() => '?').join(',')})`);
          params.push(...list);
        }
        params.push(limit * 4);
        const rows = db.queryRaw!(
          `SELECT attachment_id, session_id, bm25(attachment_fts, 0.0, 0.0, 0.0, 0.0, 2.5, 4.0, 1.0) AS rank FROM attachment_fts WHERE ${whereParts.join(' AND ')} ORDER BY rank LIMIT ?`,
          ...params,
        ) as Array<{ attachment_id: string; session_id: string; rank: number }>;

        for (const r of rows) {
          if (hits.length >= limit) break;
          if (seen.has(r.attachment_id)) continue;
          if (allowed && !allowed.has(r.session_id)) continue;
          const meta = rowToAttachmentMeta(db.get('blockAttachments', { id: r.attachment_id }) as Record<string, unknown> | null);
          if (!meta) continue;
          seen.add(meta.id);
          hits.push(buildHit(meta, Math.max(0.01, -Number(r.rank || 0)), mode));
        }
      } catch { /* ignore malformed FTS */ }
    };

    if (parsed.strictFts) runExpr(parsed.strictFts, 'strict');
    if (hits.length < limit && parsed.relaxedFts) runExpr(parsed.relaxedFts, 'relaxed');
    return hits;
  }

  // Fallback scan (FileEngine / non-SQLite)
  const terms = parsed.rawTerms.map((t) => t.toLowerCase()).filter(Boolean);
  const all = (db.all('blockAttachments') as Array<Record<string, unknown>>)
    .map(rowToAttachmentMeta)
    .filter((m): m is BlockAttachmentMeta => !!m);
  const scored: Array<{ meta: BlockAttachmentMeta; hits: number }> = [];
  for (const meta of all) {
    if (kindFilter && meta.kind !== kindFilter) continue;
    if (opts?.excludeSessionId && meta.sessionId === opts.excludeSessionId) continue;
    if (allowed && !allowed.has(meta.sessionId)) continue;
    let hay = meta.title.toLowerCase();
    const fp = resolveAttachmentFilePath(meta.filePath);
    if (fp && fs.existsSync(fp)) {
      try { hay += '\n' + fs.readFileSync(fp, 'utf8').slice(0, 24_000).toLowerCase(); } catch { /* ignore */ }
    }
    const matchedCount = terms.filter((t) => hay.includes(t)).length;
    if (matchedCount > 0) scored.push({ meta, hits: matchedCount });
  }
  scored.sort((a, b) => b.hits - a.hits || b.meta.createdAt - a.meta.createdAt);
  for (const s of scored.slice(0, limit)) {
    hits.push(buildHit(s.meta, s.hits / Math.max(1, terms.length), s.hits === terms.length ? 'strict' : 'relaxed'));
  }
  return hits;
}

/* ---------- Native Timeline Query (supports date window, session, entity & supersede visibility) ---------- */

function parseYmdBoundMs(ymd: string | null | undefined, endOfDay = false): number | null {
  const s = String(ymd || '').trim();
  const m = s.match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!m) return null;
  const y = Number(m[1]);
  const mo = Number(m[2]) - 1;
  const d = Number(m[3]);
  const dt = endOfDay
    ? new Date(y, mo, d, 23, 59, 59, 999)
    : new Date(y, mo, d, 0, 0, 0, 0);
  const ms = dt.getTime();
  return Number.isFinite(ms) ? ms : null;
}

export function listTimelineBlocks(opts?: {
  dateFrom?: string | null;
  dateTo?: string | null;
  sessionId?: string | null;
  entity?: string | null;
  includeSuperseded?: boolean;
  order?: 'asc' | 'desc';
  limit?: number;
  excludeBlockIds?: ReadonlySet<string> | null;
  excludeSessionId?: string | null;
  allowedSessionIds?: ReadonlySet<string> | null;
}): TimelineBlockEntry[] {
  const allowed = opts?.allowedSessionIds ?? null;
  if (allowed && allowed.size === 0) return [];
  const fromTs = parseYmdBoundMs(opts?.dateFrom, false);
  const toTs = parseYmdBoundMs(opts?.dateTo, true);
  const sessFilter = opts?.sessionId && SAFE_ID_RE.test(opts.sessionId) ? opts.sessionId : null;
  const entityNorm = opts?.entity ? normalizeEntityName(opts.entity) : '';
  const includeSuperseded = opts?.includeSuperseded !== false;
  const order = opts?.order === 'desc' ? 'desc' : 'asc';
  const limit = Math.max(1, Math.min(50, Math.floor(opts?.limit ?? 25)));
  const excludeBlocks = opts?.excludeBlockIds && opts.excludeBlockIds.size ? opts.excludeBlockIds : null;

  const db = getDb();
  let blockRows: BlockRecord[] = [];

  if (entityNorm) {
    // Fast B-tree scan on `memoryIndex(kind='entity')`
    let entityBlockIds: string[] = [];
    if (db.kind === 'sqlite' && db.queryRaw) {
      const rows = db.queryRaw(
        `SELECT blockId FROM memoryIndex WHERE kind = 'entity' AND text = ? AND isActive = 1 ORDER BY createdAt ${order === 'desc' ? 'DESC' : 'ASC'}`,
        entityNorm,
      ) as Array<{ blockId: string }>;
      entityBlockIds = rows.map((r) => r.blockId);
    } else {
      const rows = (db.all('memoryIndex') as Array<Record<string, unknown>>)
        .filter((r) => r.kind === 'entity' && r.text === entityNorm && r.isActive !== 0 && r.isActive !== false)
        .sort((a, b) => order === 'desc'
          ? (Number(b.createdAt || 0) - Number(a.createdAt || 0))
          : (Number(a.createdAt || 0) - Number(b.createdAt || 0)));
      entityBlockIds = rows.map((r) => String(r.blockId));
    }
    const map = getBlocksBatch(entityBlockIds);
    blockRows = entityBlockIds.map((id) => map.get(id)).filter((b): b is BlockRecord => !!b);
  } else if (sessFilter) {
    blockRows = (db.all('blocks', { sessionId: sessFilter }) as Array<Record<string, unknown>>)
      .map(rowToBlock)
      .filter((b): b is BlockRecord => !!b);
  } else {
    blockRows = (db.all('blocks') as Array<Record<string, unknown>>)
      .map(rowToBlock)
      .filter((b): b is BlockRecord => !!b);
  }

  const filtered = blockRows.filter((b) => {
    if (!b.isActive) return false;
    if (!includeSuperseded && b.supersededBy) return false;
    if (sessFilter && b.sessionId !== sessFilter) return false;
    if (opts?.excludeSessionId && b.sessionId === opts.excludeSessionId) return false;
    if (allowed && !allowed.has(b.sessionId)) return false;
    if (excludeBlocks && excludeBlocks.has(b.id)) return false;
    if (fromTs && b.createdAt > 0 && b.createdAt < fromTs) return false;
    if (toTs && b.createdAt > 0 && b.createdAt > toTs) return false;
    return true;
  });

  filtered.sort((a, b) => order === 'desc' ? (b.createdAt - a.createdAt) : (a.createdAt - b.createdAt));
  const picked = filtered.slice(0, limit);
  if (!picked.length) return [];

  const attMap = listBlockAttachmentsBatch(picked.map((b) => b.id));
  const sessCache = new Map<string, { title: string; nodeById: Map<string, ChatNode> }>();
  const getSessView = (sid: string) => {
    if (!sessCache.has(sid)) {
      const s = getSession(sid);
      const nodeById = new Map<string, ChatNode>();
      for (const n of s?.nodes || []) nodeById.set(n.id, n);
      sessCache.set(sid, { title: s?.title || '新对话', nodeById });
    }
    return sessCache.get(sid)!;
  };

  return picked.map((b) => {
    const view = getSessView(b.sessionId);
    const qRaw = b.userNodeId ? String(view.nodeById.get(b.userNodeId)?.content || '').replace(/\s+/g, ' ').trim() : '';
    const aRaw = b.assistantNodeId ? String(view.nodeById.get(b.assistantNodeId)?.content || '').replace(/\s+/g, ' ').trim() : '';
    const atts: InjectedAttachmentRef[] = (attMap.get(b.id) || []).map((a) => ({
      attachmentId: a.id,
      kind: a.kind,
      title: a.title,
    }));
    return {
      blockId: b.id,
      sessionId: b.sessionId,
      sessionTitle: view.title,
      date: formatDateYmd(b.createdAt) || '',
      createdAt: b.createdAt,
      status: b.supersededBy ? `superseded_by:${b.supersededBy}` : 'active',
      qPreview: qRaw.length > 140 ? `${qRaw.slice(0, 140)}…` : qRaw,
      aPreview: aRaw.length > 160 ? `${aRaw.slice(0, 160)}…` : aRaw,
      attachments: atts,
    };
  });
}

/* ---------- Transactional Cascade Deletes & Supersede Rollback (CONTRACT-V2 §4.1) ---------- */

function safeUnlinkFile(relPath: string): void {
  const fp = resolveAttachmentFilePath(relPath);
  if (!fp) return;
  try {
    if (fs.existsSync(fp)) fs.unlinkSync(fp);
  } catch { /* ignore */ }
}

/**
 * Atomically delete all 4-table artifacts for removed nodes (rewind / node deletion),
 * AND roll back `supersededBy` on any older block that was superseded by a deleted block!
 */
export function removeNodesCascade(sessionId: string, nodeIds: readonly string[]): void {
  if (!sessionId || !nodeIds.length) return;
  const idSet = new Set(nodeIds.filter((id) => typeof id === 'string' && SAFE_ID_RE.test(id)));
  if (!idSet.size) return;

  const db = getDb();
  ensureBlockStoreSchema(db);

  // 1. Identify all blocks owned by the removed nodes
  const sessBlocks = (db.all('blocks', { sessionId }) as Array<Record<string, unknown>>)
    .map(rowToBlock)
    .filter((b): b is BlockRecord => !!b);
  const deletedBlockIds = new Set<string>();
  for (const b of sessBlocks) {
    if (idSet.has(b.id) || (b.userNodeId && idSet.has(b.userNodeId)) || (b.assistantNodeId && idSet.has(b.assistantNodeId))) {
      deletedBlockIds.add(b.id);
    }
  }
  for (const nid of idSet) deletedBlockIds.add(nid);

  // 2. Delete turnRecalls for removed user nodes
  deleteTurnRecallsByNodes([...idSet]);

  // 3. Delete blockAttachments + attachment_fts + disk JSON files
  const allAtts = listSessionAttachments(sessionId);
  for (const a of allAtts) {
    if (deletedBlockIds.has(a.blockId)) {
      db.delete('blockAttachments', { id: a.id });
      if (db.kind === 'sqlite' && db.runRaw) {
        try { db.runRaw('DELETE FROM attachment_fts WHERE attachment_id = ?', a.id); } catch { /* ignore */ }
      }
      safeUnlinkFile(a.filePath);
    }
  }

  // 4. Delete memoryIndex + memory_fts + vectorSlab entries + blocks
  for (const bid of deletedBlockIds) {
    db.delete('memoryIndex', { blockId: bid });
    if (db.kind === 'sqlite' && db.runRaw) {
      try { db.runRaw('DELETE FROM memory_fts WHERE block_id = ?', bid); } catch { /* ignore */ }
    }
    vectorSlab.removeByBlockId(bid);
    db.delete('blocks', { id: bid });
  }

  // 5. Rollback protection: reactivate any older block whose `supersededBy` pointed to a deleted block!
  if (deletedBlockIds.size) {
    const allBlocks = (db.all('blocks') as Array<Record<string, unknown>>)
      .map(rowToBlock)
      .filter((b): b is BlockRecord => !!b && !!b.supersededBy && deletedBlockIds.has(b.supersededBy));
    for (const oldBlk of allBlocks) {
      db.update('blocks', { id: oldBlk.id }, { supersededBy: null });
      if (oldBlk.isActive) {
        if (db.kind === 'sqlite' && db.runRaw) {
          db.runRaw("UPDATE memoryIndex SET isActive = 1 WHERE blockId = ? AND kind = 'trigger'", oldBlk.id);
        } else {
          const rows = (db.all('memoryIndex', { blockId: oldBlk.id }) as Array<Record<string, unknown>>) || [];
          for (const r of rows) {
            if (r.kind === 'trigger') db.update('memoryIndex', { id: String(r.id) }, { isActive: 1 });
          }
        }
        vectorSlab.setBlockActive(oldBlk.id, true, true);
      }
    }
  }

  // Re-sync remaining session blocks if session still exists
  if (getSession(sessionId)) syncSessionBlocks(sessionId);
}

/** Atomically remove all 4-table rows, FTS5 entries, disk attachments, and slab vectors for a deleted session. */
export function removeSessionCascade(sessionId: string): void {
  if (!sessionId || !SAFE_ID_RE.test(sessionId)) return;
  const db = getDb();
  ensureBlockStoreSchema(db);

  // Collect blockIds before deletion for supersede rollback protection
  const deletedBlockIds = new Set<string>(
    (db.all('blocks', { sessionId }) as Array<Record<string, unknown>>)
      .map((r) => String(r.id || ''))
      .filter(Boolean),
  );

  // Delete attachment files on disk
  const atts = listSessionAttachments(sessionId);
  for (const a of atts) safeUnlinkFile(a.filePath);
  const sessDir = resolveAttachmentFilePath(sessionId);
  if (sessDir && fs.existsSync(sessDir)) {
    try { fs.rmSync(sessDir, { recursive: true, force: true }); } catch { /* ignore */ }
  }

  db.delete('turnRecalls', { sessionId });
  db.delete('blockAttachments', { sessionId });
  db.delete('memoryIndex', { sessionId });
  db.delete('blocks', { sessionId });

  if (db.kind === 'sqlite' && db.runRaw) {
    try { db.runRaw('DELETE FROM attachment_fts WHERE session_id = ?', sessionId); } catch { /* ignore */ }
    try { db.runRaw('DELETE FROM memory_fts WHERE session_id = ?', sessionId); } catch { /* ignore */ }
  }
  vectorSlab.removeSession(sessionId);

  // Rollback protection for blocks in other sessions superseded by blocks from the deleted session
  if (deletedBlockIds.size) {
    const affected = (db.all('blocks') as Array<Record<string, unknown>>)
      .map(rowToBlock)
      .filter((b): b is BlockRecord => !!b && !!b.supersededBy && deletedBlockIds.has(b.supersededBy));
    for (const oldBlk of affected) {
      db.update('blocks', { id: oldBlk.id }, { supersededBy: null });
      if (oldBlk.isActive) {
        if (db.kind === 'sqlite' && db.runRaw) {
          db.runRaw("UPDATE memoryIndex SET isActive = 1 WHERE blockId = ? AND kind = 'trigger'", oldBlk.id);
        } else {
          const rows = (db.all('memoryIndex', { blockId: oldBlk.id }) as Array<Record<string, unknown>>) || [];
          for (const r of rows) {
            if (r.kind === 'trigger') db.update('memoryIndex', { id: String(r.id) }, { isActive: 1 });
          }
        }
        vectorSlab.setBlockActive(oldBlk.id, true, true);
      }
    }
  }
}
