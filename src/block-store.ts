/**
 * Retrieval v4 确定性 Block（Q↔A 问答对）投影与 Tier 3 外部细节冷库。
 *
 * 核心不变式：
 *   1. 最小语义单位 Block = 单轮 Q↔A：
 *      - 已配对问答对：blockId = assistantNodeId（同一 Q 下重生成 A1/A2 天然独立不碰撞）；
 *      - 待回复/孤立提问：blockId = userNodeId，待助手落盘后无缝切换至 assistantNodeId 并迁移其冷细节指针；
 *   2. 零正文冗余：blocks 表只存结构投影（userNodeId/assistantNodeId/turnIndex/isActive/detailSummary），原话唯一真相仍在 nodes；
 *   3. Tier 3 物理隔离：MCP/工具原始返回、120K 文本附件、搜索来源与工作台快照落盘至 DATA_DIR/details/<sessionId>/<detailId>.json，
 *      绝不加载进 sessions 内存树，绝不污染 searchChunks 向量池；
 *   4. 隐私零孤儿：删会话 / 容量淘汰 / 回退删节点同步清理 blockDetails 行与磁盘 JSON 文件。
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { getDetailsDir } from './host.js';
import { getDb } from './host.js';
import { getSession, pathOf } from './host.js';
import { formatDateYmd, parseSearchQuery, tokenizeForIndex } from './tokenizer.js';
import { SAFE_ID_RE, VALID_DETAIL_KINDS } from './utils.js';
import type {
  BlockDetailKind,
  BlockDetailMeta,
  BlockDetailSearchHit,
  BlockRecord,
  ChatNode,
  ReadBlockDetailResult,
  ReadBlockFullResult,
  SessionBlockIndexEntry,
  SessionTree,
} from './types.js';
import type { MemoryDb } from './host.js';

const MAX_DETAIL_JSON_CHARS = 128_000;
const detailFtsReadyDbs = new WeakSet<object>();
const detailFtsPopulatedDbs = new WeakSet<object>();

function ensureDetailFtsTable(db: MemoryDb): boolean {
  if (db.kind !== 'sqlite' || !db.exec || !db.runRaw || !db.queryRaw) return false;
  if (detailFtsReadyDbs.has(db as unknown as object)) return true;
  try {
    db.exec(
      "CREATE VIRTUAL TABLE IF NOT EXISTS detail_fts USING fts5(detail_id UNINDEXED, session_id UNINDEXED, block_id UNINDEXED, kind UNINDEXED, tool_name UNINDEXED, title_tok, delta_tok, body_tok, tokenize='unicode61 remove_diacritics 2')",
    );
    detailFtsReadyDbs.add(db as unknown as object);
    return true;
  } catch {
    return false;
  }
}

function detailsRootDir(): string {
  return getDetailsDir();
}

function safeId(raw: string): string {
  const s = String(raw || '').trim();
  if (!s || !SAFE_ID_RE.test(s)) throw new Error(`block-store: 非法标识符 ${s.slice(0, 40)}`);
  return s;
}

function resolveDetailFilePath(relPath: string): string | null {
  const root = path.resolve(detailsRootDir());
  const full = path.resolve(root, relPath);
  if (!full.startsWith(root + path.sep)) return null;
  return full;
}

function rowToBlock(row: Record<string, unknown> | null | undefined): BlockRecord | null {
  if (!row || typeof row.id !== 'string' || typeof row.sessionId !== 'string') return null;
  const utilityBias = typeof row.utilityBias === 'number' && Number.isFinite(row.utilityBias) ? row.utilityBias : 0;
  const utilityCount = typeof row.utilityCount === 'number' && Number.isFinite(row.utilityCount) ? Math.max(0, Math.floor(row.utilityCount)) : 0;
  const hubNoiseCount = typeof row.hubNoiseCount === 'number' && Number.isFinite(row.hubNoiseCount) ? Math.max(0, Math.floor(row.hubNoiseCount)) : 0;
  const lastHelpfulAt = typeof row.lastHelpfulAt === 'number' && Number.isFinite(row.lastHelpfulAt) && row.lastHelpfulAt > 0
    ? row.lastHelpfulAt
    : null;
  const supersededByBlockId = typeof row.supersededByBlockId === 'string' && row.supersededByBlockId.trim()
    ? row.supersededByBlockId.trim()
    : null;
  return {
    id: row.id,
    sessionId: row.sessionId,
    userNodeId: typeof row.userNodeId === 'string' && row.userNodeId ? row.userNodeId : null,
    assistantNodeId: typeof row.assistantNodeId === 'string' && row.assistantNodeId ? row.assistantNodeId : null,
    turnIndex: typeof row.turnIndex === 'number' && Number.isFinite(row.turnIndex) ? row.turnIndex : -1,
    isActive: row.isActive === true || row.isActive === 1,
    hasDetails: row.hasDetails === true || row.hasDetails === 1,
    detailSummary: typeof row.detailSummary === 'string' ? row.detailSummary : '',
    utilityBias,
    utilityCount,
    hubNoiseCount,
    lastHelpfulAt,
    supersededByBlockId,
    createdAt: Number(row.createdAt || 0) || 0,
    updatedAt: Number(row.updatedAt || 0) || 0,
  };
}

function rowToDetailMeta(row: Record<string, unknown> | null | undefined): BlockDetailMeta | null {
  if (!row || typeof row.id !== 'string' || typeof row.sessionId !== 'string' || typeof row.blockId !== 'string') {
    return null;
  }
  const kindRaw = String(row.kind || 'tool_call');
  const kind: BlockDetailKind = VALID_DETAIL_KINDS.has(kindRaw as BlockDetailKind)
    ? (kindRaw as BlockDetailKind)
    : 'tool_call';
  return {
    id: row.id,
    sessionId: row.sessionId,
    blockId: row.blockId,
    nodeId: typeof row.nodeId === 'string' && row.nodeId ? row.nodeId : null,
    kind,
    toolName: typeof row.toolName === 'string' ? row.toolName : kind,
    title: typeof row.title === 'string' ? row.title : '',
    filePath: typeof row.filePath === 'string' ? row.filePath : '',
    bytes: Number(row.bytes || 0) || 0,
    sourceCreatedAt: Number(row.sourceCreatedAt || row.createdAt || 0) || 0,
    createdAt: Number(row.createdAt || 0) || 0,
  };
}

export interface SessionBlockProjection {
  blocks: BlockRecord[];
  nodeToBlockId: Map<string, string>;
  nodeToTurnIndex: Map<string, number>;
  activeBlocks: BlockRecord[];
}

/** 从会话树纯内存算出全部确定性 Block（含活跃路径与非活跃重生成分支） */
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
  const nodeToTurnIndex = new Map<string, number>();

  // 1. 每个 assistant 节点与其父 user 节点天然构成一个确定性 Block（id = assistant.id）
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
      turnIndex: -1,
      isActive,
      hasDetails: false,
      detailSummary: '',
      createdAt: Number(userNode?.createdAt || n.createdAt || session.createdAt || 0) || 0,
      updatedAt: Number(n.createdAt || userNode?.createdAt || session.updatedAt || 0) || 0,
    };
    blocks.push(blk);
    blockById.set(blk.id, blk);
    nodeToBlockId.set(n.id, blk.id);
  }

  // 2. 处理所有 user 节点：若有活跃子 assistant，指向该活跃 Block；若无子 assistant（待回复/中止），自成 pending Block
  for (const n of nodes) {
    if (n.role !== 'user') continue;
    const kids = (childrenByParent.get(n.id) || []).filter((c) => c.role === 'assistant');
    const activeAssist = kids.find((c) => activeSet.has(c.id)) || null;
    if (activeAssist) {
      nodeToBlockId.set(n.id, activeAssist.id);
      continue;
    }
    const isActive = activeSet.has(n.id);
    if (isActive || kids.length === 0) {
      const blk: BlockRecord = {
        id: n.id,
        sessionId: session.id,
        userNodeId: n.id,
        assistantNodeId: null,
        turnIndex: -1,
        isActive,
        hasDetails: false,
        detailSummary: '',
        createdAt: Number(n.createdAt || session.createdAt || 0) || 0,
        updatedAt: Number(n.createdAt || session.updatedAt || 0) || 0,
      };
      blocks.push(blk);
      blockById.set(blk.id, blk);
      nodeToBlockId.set(n.id, blk.id);
    } else {
      // 非活跃分支上的旧提问且下挂非活跃回答：映射到其最新子回答 Block
      const latestKid = [...kids].sort((a, b) => (b.createdAt || 0) - (a.createdAt || 0))[0];
      nodeToBlockId.set(n.id, latestKid.id);
    }
  }

  // 3. 沿当前活跃路径赋予连续 0-based turnIndex
  const activeBlocks = blocks
    .filter((b) => b.isActive)
    .sort((a, b) => {
      const pa = activePos.get(a.userNodeId || a.assistantNodeId || '') ?? 0;
      const pb = activePos.get(b.userNodeId || b.assistantNodeId || '') ?? 0;
      return pa - pb;
    });

  activeBlocks.forEach((b, idx) => {
    b.turnIndex = idx;
    if (b.userNodeId) nodeToTurnIndex.set(b.userNodeId, idx);
    if (b.assistantNodeId) nodeToTurnIndex.set(b.assistantNodeId, idx);
  });
  for (const n of nodes) {
    if (!nodeToTurnIndex.has(n.id)) nodeToTurnIndex.set(n.id, -1);
  }

  return { blocks, nodeToBlockId, nodeToTurnIndex, activeBlocks };
}

function buildDetailSummary(metas: BlockDetailMeta[]): string {
  if (!metas.length) return '';
  const parts: string[] = [];
  for (const m of metas) {
    const label = m.kind === 'web_search'
      ? `联网(${m.title || m.toolName})`
      : m.kind === 'mcp_tool'
        ? `MCP:${m.toolName}(${m.title})`
        : m.kind === 'tool_call'
          ? `工具:${m.toolName}(${m.title})`
          : m.kind === 'attachment'
            ? `附件:${m.title}`
            : m.kind === 'surface'
              ? `工作台《${m.title}》`
              : `思考存档`;
    parts.push(label.replace(/\s+/g, ' ').trim());
  }
  return parts.join(' · ').slice(0, 160);
}

/** 同步某会话的全部 blocks 表行（并自动把待回复 userNode 上的冷细节迁移到新落盘的 assistant Block） */
export function syncSessionBlocks(sessionId: string): SessionBlockProjection | null {
  const sess = getSession(sessionId);
  if (!sess) return null;
  const proj = computeSessionBlocks(sess);
  const db = getDb();

  // 收集本会话现有冷细节并按 blockId 分组（顺便把旧 pending userNodeId 上的细节重绑到已配对的 assistant Block）
  const detailRows = (db.all('blockDetails', { sessionId }) as Array<Record<string, unknown>>)
    .map(rowToDetailMeta)
    .filter((x): x is BlockDetailMeta => !!x);

  const validBlockIds = new Set<string>(proj.blocks.map((b) => b.id));
  const detailsByBlock = new Map<string, BlockDetailMeta[]>();
  const rebindUpdates: Array<{ id: string; nextBlockId: string }> = [];

  for (const d of detailRows) {
    let targetBid = d.blockId;
    if (!validBlockIds.has(targetBid) && d.nodeId && proj.nodeToBlockId.has(d.nodeId)) {
      const remapped = proj.nodeToBlockId.get(d.nodeId)!;
      if (validBlockIds.has(remapped)) {
        targetBid = remapped;
        rebindUpdates.push({ id: d.id, nextBlockId: remapped });
      }
    }
    let list = detailsByBlock.get(targetBid);
    if (!list) {
      list = [];
      detailsByBlock.set(targetBid, list);
    }
    list.push({ ...d, blockId: targetBid });
  }

  for (const b of proj.blocks) {
    const list = detailsByBlock.get(b.id) || [];
    b.hasDetails = list.length > 0;
    b.detailSummary = buildDetailSummary(list);
  }

  const existingBlocks = (db.all('blocks', { sessionId }) as Array<Record<string, unknown>>)
    .map(rowToBlock)
    .filter((x): x is BlockRecord => !!x);
  // 保留并迁移既有动态效用/失活字段：避免每轮 syncSessionBlocks 的 upsert 洗掉历史学习结果
  const existingById = new Map<string, BlockRecord>();
  const pendingByUserNode = new Map<string, BlockRecord>();
  for (const old of existingBlocks) {
    existingById.set(old.id, old);
    if (!old.assistantNodeId && old.userNodeId && old.id === old.userNodeId) {
      pendingByUserNode.set(old.userNodeId, old);
    }
  }

  db.transaction(() => {
    for (const u of rebindUpdates) {
      db.update('blockDetails', { id: u.id }, { blockId: u.nextBlockId });
    }
    for (const old of existingBlocks) {
      if (!validBlockIds.has(old.id)) {
        db.delete('blocks', { id: old.id });
      }
    }
    for (const b of proj.blocks) {
      const prev = existingById.get(b.id)
        || (b.userNodeId ? pendingByUserNode.get(b.userNodeId) : undefined);
      const utilityBias = prev?.utilityBias ?? 0;
      const utilityCount = prev?.utilityCount ?? 0;
      const hubNoiseCount = prev?.hubNoiseCount ?? 0;
      const lastHelpfulAt = prev?.lastHelpfulAt ?? null;
      const supersededByBlockId = prev?.supersededByBlockId ?? null;
      b.utilityBias = utilityBias;
      b.utilityCount = utilityCount;
      b.hubNoiseCount = hubNoiseCount;
      b.lastHelpfulAt = lastHelpfulAt;
      b.supersededByBlockId = supersededByBlockId;
      db.upsert('blocks', {
        id: b.id,
        sessionId: b.sessionId,
        userNodeId: b.userNodeId,
        assistantNodeId: b.assistantNodeId,
        turnIndex: b.turnIndex,
        isActive: b.isActive,
        hasDetails: b.hasDetails,
        detailSummary: b.detailSummary || null,
        utilityBias,
        utilityCount,
        hubNoiseCount,
        lastHelpfulAt,
        supersededByBlockId,
        createdAt: b.createdAt,
        updatedAt: b.updatedAt,
      });
    }
  });

  return proj;
}

export interface BlockDynamicSignals {
  utilityBias: number;
  utilityCount: number;
  hubNoiseCount: number;
  lastHelpfulAt: number | null;
  supersededByBlockId: string | null;
}

/** 批量回表读取 Block 的动态效用偏置与失活版本链（单次 SQL WHERE id IN，零 N+1 开销） */
export function getBlockSignalsBatch(blockIds: string[]): Map<string, BlockDynamicSignals> {
  const out = new Map<string, BlockDynamicSignals>();
  const unique = [...new Set(blockIds.map((x) => String(x || '').trim()).filter(Boolean))];
  if (!unique.length) return out;
  const db = getDb();

  if (db.kind === 'sqlite' && db.queryRaw) {
    const batch = 200;
    for (let i = 0; i < unique.length; i += batch) {
      const slice = unique.slice(i, i + batch);
      const ph = slice.map(() => '?').join(', ');
      try {
        const rows = db.queryRaw(
          `SELECT id, utilityBias, utilityCount, hubNoiseCount, lastHelpfulAt, supersededByBlockId
           FROM blocks
           WHERE id IN (${ph})`,
          ...slice,
        ) as Array<Record<string, unknown>>;
        for (const r of rows) {
          const id = String(r.id || '');
          if (!id) continue;
          out.set(id, {
            utilityBias: typeof r.utilityBias === 'number' && Number.isFinite(r.utilityBias) ? r.utilityBias : 0,
            utilityCount: typeof r.utilityCount === 'number' && Number.isFinite(r.utilityCount) ? Math.max(0, Math.floor(r.utilityCount)) : 0,
            hubNoiseCount: typeof r.hubNoiseCount === 'number' && Number.isFinite(r.hubNoiseCount) ? Math.max(0, Math.floor(r.hubNoiseCount)) : 0,
            lastHelpfulAt: typeof r.lastHelpfulAt === 'number' && Number.isFinite(r.lastHelpfulAt) && r.lastHelpfulAt > 0 ? r.lastHelpfulAt : null,
            supersededByBlockId: typeof r.supersededByBlockId === 'string' && r.supersededByBlockId.trim() ? r.supersededByBlockId.trim() : null,
          });
        }
      } catch {
        // 兼容未升 v7 的只读老库
        return out;
      }
    }
    return out;
  }

  for (const id of unique) {
    const raw = db.get('blocks', { id }) as Record<string, unknown> | null;
    const b = rowToBlock(raw);
    if (!b) continue;
    out.set(id, {
      utilityBias: b.utilityBias ?? 0,
      utilityCount: b.utilityCount ?? 0,
      hubNoiseCount: b.hubNoiseCount ?? 0,
      lastHelpfulAt: b.lastHelpfulAt ?? null,
      supersededByBlockId: b.supersededByBlockId ?? null,
    });
  }
  return out;
}

/** 将某旧 Block 标记为已被新 Block 推翻/取代（版本链，绝不物理删除原话） */
export function markBlockSuperseded(oldBlockId: string | null | undefined, newBlockId: string | null | undefined): boolean {
  const oldId = String(oldBlockId || '').trim();
  const newId = String(newBlockId || '').trim();
  if (!oldId || !newId || oldId === newId) return false;
  if (!SAFE_ID_RE.test(oldId) || !SAFE_ID_RE.test(newId)) return false;
  const db = getDb();
  const existing = db.get('blocks', { id: oldId }) as Record<string, unknown> | null;
  if (!existing) return false;
  db.update('blocks', { id: oldId }, { supersededByBlockId: newId, updatedAt: Date.now() });
  return true;
}

/** 更新单个 Block 的在线效用偏置与噪音/失活信号 */
export function updateBlockUtility(
  blockId: string,
  patch: {
    utilityBias?: number;
    utilityCount?: number;
    hubNoiseCount?: number;
    lastHelpfulAt?: number | null;
    supersededByBlockId?: string | null;
  },
): boolean {
  const id = String(blockId || '').trim();
  if (!id || !SAFE_ID_RE.test(id)) return false;
  const db = getDb();
  const existing = db.get('blocks', { id }) as Record<string, unknown> | null;
  if (!existing) return false;
  const dbPatch: Record<string, unknown> = { updatedAt: Date.now() };
  if (typeof patch.utilityBias === 'number' && Number.isFinite(patch.utilityBias)) {
    dbPatch.utilityBias = Math.max(-1, Math.min(1, Number(patch.utilityBias.toFixed(4))));
  }
  if (typeof patch.utilityCount === 'number' && Number.isFinite(patch.utilityCount)) {
    dbPatch.utilityCount = Math.max(0, Math.floor(patch.utilityCount));
  }
  if (typeof patch.hubNoiseCount === 'number' && Number.isFinite(patch.hubNoiseCount)) {
    dbPatch.hubNoiseCount = Math.max(0, Math.floor(patch.hubNoiseCount));
  }
  if (patch.lastHelpfulAt !== undefined) {
    dbPatch.lastHelpfulAt = patch.lastHelpfulAt && patch.lastHelpfulAt > 0 ? Math.floor(patch.lastHelpfulAt) : null;
  }
  if (patch.supersededByBlockId !== undefined) {
    const sup = patch.supersededByBlockId ? String(patch.supersededByBlockId).trim() : null;
    dbPatch.supersededByBlockId = sup && sup !== id && SAFE_ID_RE.test(sup) ? sup : null;
  }
  db.update('blocks', { id }, dbPatch);
  return true;
}

/** 在助手回复落盘时，把 t0 阶段挂在 userNodeId 上的冷细节（如深度文本附件）确定性重绑到 assistant Block */
export function rebindPendingUserDetails(sessionId: string, userNodeId: string, assistantNodeId: string): number {
  const db = getDb();
  const rows = (db.all('blockDetails', { sessionId, blockId: userNodeId }) as Array<Record<string, unknown>>)
    .map(rowToDetailMeta)
    .filter((x): x is BlockDetailMeta => !!x);
  if (!rows.length) return 0;
  db.transaction(() => {
    for (const r of rows) {
      db.update('blockDetails', { id: r.id }, { blockId: assistantNodeId });
    }
  });
  refreshBlockDetailSummary(assistantNodeId);
  return rows.length;
}

function refreshBlockDetailSummary(blockId: string): void {
  const db = getDb();
  const blk = rowToBlock(db.get('blocks', { id: blockId }) as Record<string, unknown> | null);
  if (!blk) return;
  const metas = listBlockDetails(blockId);
  db.update('blocks', { id: blockId }, {
    hasDetails: metas.length > 0,
    detailSummary: buildDetailSummary(metas) || null,
  });
}

export function getBlock(blockId: string): BlockRecord | null {
  if (!blockId) return null;
  const row = getDb().get('blocks', { id: blockId }) as Record<string, unknown> | null;
  return rowToBlock(row);
}

export function getSessionActiveBlocks(sessionId: string): BlockRecord[] {
  const db = getDb();
  const rows = (db.all('blocks', { sessionId }) as Array<Record<string, unknown>>)
    .map(rowToBlock)
    .filter((b): b is BlockRecord => !!b && b.isActive)
    .sort((a, b) => (a.turnIndex - b.turnIndex) || (a.createdAt - b.createdAt));
  if (rows.length) return rows;
  const sess = getSession(sessionId);
  if (!sess || !sess.nodes.length) return [];
  const proj = syncSessionBlocks(sessionId);
  return proj ? proj.activeBlocks : [];
}

export function resolveNodeBlockId(sessionId: string, nodeId: string | null | undefined): string | null {
  if (!sessionId || !nodeId) return null;
  const active = getSessionActiveBlocks(sessionId);
  for (const b of active) {
    if (b.assistantNodeId === nodeId || b.userNodeId === nodeId || b.id === nodeId) return b.id;
  }
  const sess = getSession(sessionId);
  if (!sess) return null;
  return computeSessionBlocks(sess).nodeToBlockId.get(nodeId) || null;
}

export function listBlockDetails(blockId: string): BlockDetailMeta[] {
  if (!blockId) return [];
  return (getDb().all('blockDetails', { blockId }) as Array<Record<string, unknown>>)
    .map(rowToDetailMeta)
    .filter((x): x is BlockDetailMeta => !!x)
    .sort((a, b) => (a.createdAt - b.createdAt) || a.id.localeCompare(b.id));
}

export function listSessionDetails(sessionId: string): BlockDetailMeta[] {
  if (!sessionId) return [];
  return (getDb().all('blockDetails', { sessionId }) as Array<Record<string, unknown>>)
    .map(rowToDetailMeta)
    .filter((x): x is BlockDetailMeta => !!x)
    .sort((a, b) => (a.createdAt - b.createdAt) || a.id.localeCompare(b.id));
}

function capDetailPayload(payload: unknown): { serialized: string; truncated: boolean } {
  let raw = '';
  try {
    raw = JSON.stringify(payload, null, 2);
  } catch {
    raw = JSON.stringify({ text: String(payload ?? '') });
  }
  if (raw.length <= MAX_DETAIL_JSON_CHARS) {
    return { serialized: raw, truncated: false };
  }
  const head = Math.floor(MAX_DETAIL_JSON_CHARS * 0.58);
  const tail = Math.floor(MAX_DETAIL_JSON_CHARS * 0.35);
  const wrapped = JSON.stringify({
    truncated: true,
    originalChars: raw.length,
    head: raw.slice(0, head),
    tail: raw.slice(-tail),
  });
  return { serialized: wrapped, truncated: true };
}

/** 写入一条 Tier 3 外部细节冷文件（原子写盘 + 元数据入表 + 刷新所属 Block 摘要 + 零向量同步 detail_fts） */
export function saveBlockDetail(input: {
  id?: string;
  sessionId: string;
  blockId: string;
  nodeId?: string | null;
  kind: BlockDetailKind;
  toolName: string;
  title: string;
  payload: unknown;
  sourceCreatedAt?: number | null;
  indexDeltaText?: string;
}): BlockDetailMeta {
  const sid = safeId(input.sessionId);
  const detailId = input.id ? safeId(input.id) : `dt-${crypto.randomBytes(8).toString('hex')}`;
  const relPath = `${sid}/${detailId}.json`;
  const fullPath = resolveDetailFilePath(relPath);
  if (!fullPath) throw new Error('block-store: 非法细节文件路径');

  const { serialized } = capDetailPayload(input.payload);
  const bytes = Buffer.byteLength(serialized, 'utf8');
  fs.mkdirSync(path.dirname(fullPath), { recursive: true });
  const tmpPath = `${fullPath}.${process.pid}.${Date.now()}.tmp`;
  fs.writeFileSync(tmpPath, serialized, 'utf8');
  fs.renameSync(tmpPath, fullPath);

  const now = Date.now();
  const sourceCreatedAt = Number(input.sourceCreatedAt || now) || now;
  const cleanTitle = String(input.title || input.toolName || input.kind).replace(/\s+/g, ' ').trim().slice(0, 160);
  const cleanTool = String(input.toolName || input.kind).trim().slice(0, 80);

  const db = getDb();
  if (!db.get('blocks', { id: input.blockId })) {
    syncSessionBlocks(sid);
  }
  const isNew = !db.get('blockDetails', { id: detailId });
  db.upsert('blockDetails', {
    id: detailId,
    sessionId: sid,
    blockId: input.blockId,
    nodeId: input.nodeId ?? null,
    kind: input.kind,
    toolName: cleanTool,
    title: cleanTitle,
    filePath: relPath,
    bytes,
    sourceCreatedAt,
    createdAt: now,
  });
  refreshBlockDetailSummary(input.blockId);

  const meta: BlockDetailMeta = {
    id: detailId,
    sessionId: sid,
    blockId: input.blockId,
    nodeId: input.nodeId ?? null,
    kind: input.kind,
    toolName: cleanTool,
    title: cleanTitle,
    filePath: relPath,
    bytes,
    sourceCreatedAt,
    createdAt: now,
  };
  syncDetailFtsRow(meta, serialized, input.indexDeltaText, { isNew });
  return meta;
}

function sliceAroundFocusWithRange(
  text: string,
  focus: string | undefined,
  budget: number,
): { body: string; shownStart: number; shownEnd: number; hasMore: boolean; nextOffset: number | null } {
  const total = text.length;
  if (total <= budget) {
    return { body: text, shownStart: 0, shownEnd: total, hasMore: false, nextOffset: null };
  }
  const f = String(focus || '').trim();
  const tokens = f
    ? [...new Set([...parseSearchQuery(f).bm25Terms, ...f.split(/[\s,，、/;；]+/).filter((w) => w.length >= 2)])]
    : [];
  const lower = text.toLowerCase();
  const sorted = [...tokens].sort((a, b) => b.length - a.length);
  let pos = -1;
  for (const t of sorted) {
    if (t.length < 2) continue;
    const at = lower.indexOf(t.toLowerCase());
    if (at >= 0) {
      pos = at;
      break;
    }
  }
  if (pos >= 0) {
    const before = Math.floor(budget * 0.35);
    let start = Math.max(0, pos - before);
    let end = Math.min(total, start + budget);
    if (end - start < budget && start > 0) start = Math.max(0, end - budget);
    const body = `${start > 0 ? '…' : ''}${text.slice(start, end).trim()}${end < total ? '…' : ''}`;
    return {
      body,
      shownStart: start,
      shownEnd: end,
      hasMore: end < total || start > 0,
      nextOffset: end < total ? end : 0,
    };
  }
  const head = Math.floor(budget * 0.58);
  const tail = Math.max(120, budget - head - 5);
  return {
    body: `${text.slice(0, head).trim()}\n…\n${text.slice(-tail).trim()}`,
    shownStart: 0,
    shownEnd: head,
    hasMore: true,
    nextOffset: head,
  };
}

function formatDetailPayloadForModel(meta: BlockDetailMeta, rawJson: string): string {
  try {
    const data = JSON.parse(rawJson) as Record<string, unknown>;
    if (data.truncated === true && typeof data.head === 'string') {
      return `${data.head}\n…\n${String(data.tail || '')}`;
    }
    if (meta.kind === 'attachment' && typeof data.text === 'string') {
      return `文件名：${String(data.name || meta.title)}\n正文：\n${data.text}`;
    }
    if (meta.kind === 'web_search') {
      const lines: string[] = [];
      const tools = Array.isArray(data.tools) ? data.tools as Array<Record<string, unknown>> : [];
      for (const t of tools) {
        lines.push(`- 工具：${String(t.tool || 'search')} | ${String(t.label || '')}`);
        const items = Array.isArray(t.items) ? t.items as Array<Record<string, unknown>> : [];
        for (const it of items) {
          lines.push(`  · ${String(it.title || '')} | ${String(it.url || '')} | ${String(it.snippet || '').slice(0, 220)}`);
        }
        const page = t.page && typeof t.page === 'object' ? t.page as Record<string, unknown> : null;
        if (page) lines.push(`  · 读页：${String(page.title || '')} | ${String(page.url || '')}`);
      }
      const anns = Array.isArray(data.annotations) ? data.annotations as Array<Record<string, unknown>> : [];
      if (anns.length) {
        lines.push('引用来源：');
        for (const a of anns.slice(0, 12)) {
          const uc = (a.url_citation && typeof a.url_citation === 'object' ? a.url_citation : a) as Record<string, unknown>;
          if (uc.url || uc.title) lines.push(`  · ${String(uc.title || '')} | ${String(uc.url || '')}`);
        }
      }
      if (lines.length) return lines.join('\n');
    }
    if (meta.kind === 'mcp_tool' || meta.kind === 'tool_call') {
      const parts: string[] = [];
      if (data.toolName) parts.push(`工具名：${String(data.toolName)}`);
      if (data.args !== undefined) parts.push(`调用参数：${typeof data.args === 'string' ? data.args : JSON.stringify(data.args)}`);
      if (data.output !== undefined) parts.push(`原始返回：\n${typeof data.output === 'string' ? data.output : JSON.stringify(data.output, null, 2)}`);
      if (parts.length) return parts.join('\n');
    }
    if (meta.kind === 'surface') {
      const parts: string[] = [];
      parts.push(`工作台：《${String(data.title || meta.title)}》 (rev=${String(data.revision ?? 1)}, status=${String(data.status || 'active')})`);
      if (data.data !== undefined) parts.push(`数据状态：\n${JSON.stringify(data.data, null, 2)}`);
      if (Array.isArray(data.actions) && data.actions.length) {
        parts.push(`已提交动作：\n${JSON.stringify(data.actions.slice(-6), null, 2)}`);
      }
      return parts.join('\n');
    }
    if (data.format === 'git_a11y_v2' || (data.base_snapshot && Array.isArray(data.step_diffs))) {
      const lines: string[] = [];
      const metaHeader = [
        data.trajectory_id ? `trajectory=${String(data.trajectory_id)}` : '',
        data.page_title ? `page=${String(data.page_title)}` : '',
        data.url ? `url=${String(data.url)}` : '',
        data.step_range ? `steps=${String(data.step_range)}` : '',
        data.outcome ? `outcome=${String(data.outcome)}` : '',
      ].filter(Boolean);
      if (metaHeader.length) lines.push(metaHeader.join(' | '));

      if (typeof data.delta_summary === 'string' && data.delta_summary.trim()) {
        lines.push(`\n[State Transitions Summary]\n${data.delta_summary.trim()}`);
      }

      const diffs = Array.isArray(data.step_diffs) ? data.step_diffs as Array<Record<string, unknown>> : [];
      if (diffs.length) {
        lines.push('\n[Step Diffs]');
        for (const d of diffs) {
          if (!d || typeof d !== 'object') continue;
          const stepLabel = Array.isArray(d.steps) ? d.steps.join(',') : String(d.step ?? '?');
          const actLabel = String(d.grounded_action || d.action || '(observation)').trim();
          lines.push(`--- Step ${stepLabel} | ${actLabel} ---`);
          if (typeof d.thought === 'string' && d.thought.trim()) {
            lines.push(`Thought: ${d.thought.trim()}`);
          }
          if (typeof d.full_snapshot === 'string' && d.full_snapshot.trim()) {
            lines.push(`[Major View Change — Full Clean Snapshot]\n${d.full_snapshot.trim()}`);
            continue;
          }
          const changed = Array.isArray(d.changed) ? d.changed.map((x) => String(x)).filter(Boolean) : [];
          const added = Array.isArray(d.added) ? d.added.map((x) => String(x)).filter(Boolean) : [];
          const removedCount = Number(d.removed_count || 0) || 0;
          if (changed.length) {
            lines.push('~CHANGED:');
            lines.push(...changed);
          }
          if (added.length) {
            lines.push('+NEW:');
            lines.push(...added);
          }
          if (removedCount > 0) {
            lines.push(`(${removedCount} lines removed)`);
          }
        }
      }

      const base = data.base_snapshot;
      if (typeof base === 'string' && base.trim()) {
        lines.push(`\n[Base Snapshot (Initial Clean Page)]\n${base.trim()}`);
      } else if (base && typeof base === 'object') {
        const b = base as Record<string, unknown>;
        const bStep = Array.isArray(b.steps) ? b.steps.join(',') : String(b.step ?? '?');
        lines.push(`\n[Base Snapshot (Initial Clean Page, step ${bStep})]`);
        if (typeof b.url === 'string' && b.url.trim()) lines.push(`URL: ${b.url.trim()}`);
        if (typeof b.grounded_action === 'string' && b.grounded_action.trim()) {
          lines.push(`Action: ${b.grounded_action.trim()}`);
        }
        if (typeof b.thought === 'string' && b.thought.trim()) lines.push(`Thought: ${b.thought.trim()}`);
        const treeBody = b.pruned_tree ?? b.accessibility_tree ?? b.text ?? b.content;
        if (typeof treeBody === 'string' && treeBody.trim()) lines.push(treeBody.trim());
      }

      if (lines.length) return lines.join('\n');
    }
    if (Array.isArray(data.snapshots)) {
      const lines: string[] = [];
      const metaHeader = [
        data.trajectory_id ? `trajectory=${String(data.trajectory_id)}` : '',
        data.page_title ? `page=${String(data.page_title)}` : '',
        data.url ? `url=${String(data.url)}` : '',
        data.step_range ? `steps=${String(data.step_range)}` : '',
        data.outcome ? `outcome=${String(data.outcome)}` : '',
      ].filter(Boolean);
      if (metaHeader.length) lines.push(metaHeader.join(' | '));
      for (let i = 0; i < data.snapshots.length; i += 1) {
        const snap = data.snapshots[i] as Record<string, unknown>;
        if (!snap || typeof snap !== 'object') continue;
        const stepsStr = Array.isArray(snap.steps) ? snap.steps.join(',') : String(snap.steps ?? i);
        lines.push(`\n--- Snapshot #${i + 1} (steps: ${stepsStr}) ---`);
        if (snap.url) lines.push(`URL: ${String(snap.url)}`);
        if (Array.isArray(snap.actions) && snap.actions.length) {
          lines.push(`Actions: ${snap.actions.map((a) => String(a)).join(' ; ')}`);
        }
        if (snap.thought) lines.push(`Thought: ${String(snap.thought)}`);
        const bodyField = snap.accessibility_tree ?? snap.text ?? snap.content;
        if (typeof bodyField === 'string' && bodyField.trim()) {
          lines.push(bodyField);
        }
      }
      if (lines.length) return lines.join('\n');
    }
    if (data && typeof data === 'object' && !Array.isArray(data)) {
      const entries = Object.entries(data);
      const hasMultilineStr = entries.some(([, v]) => typeof v === 'string' && v.includes('\n'));
      if (hasMultilineStr) {
        const parts: string[] = [];
        for (const [k, v] of entries) {
          if (v === undefined || v === null || v === '') continue;
          if (typeof v === 'string') {
            parts.push(v.includes('\n') ? `${k}:\n${v}` : `${k}: ${v}`);
          } else {
            parts.push(`${k}: ${JSON.stringify(v)}`);
          }
        }
        if (parts.length) return parts.join('\n');
      }
    }
    return rawJson;
  } catch {
    return rawJson;
  }
}

function escapeRegExpLiteral(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function formatMatchedLine(line: string, re: RegExp, isMatch: boolean, maxLineChars = 900): string {
  if (line.length <= maxLineChars) return line;
  if (isMatch) {
    const m = re.exec(line);
    if (m) {
      const start = Math.max(0, m.index - Math.floor(maxLineChars * 0.35));
      const end = Math.min(line.length, start + maxLineChars);
      return `${start > 0 ? '…' : ''}${line.slice(start, end)}${end < line.length ? '…' : ''}`;
    }
  }
  return `${line.slice(0, maxLineChars)}…`;
}

function matchFullTextLines(
  text: string,
  rawQuery: string,
  opts?: { contextLines?: number; maxMatches?: number; maxChars?: number },
): { query: string; totalMatches: number; shownMatches: number; body: string } {
  const query = String(rawQuery || '').trim().slice(0, 160);
  const terms = [...new Set(query.split('|').map((t) => t.trim()).filter(Boolean))];
  const totalChars = text.length;
  if (!terms.length) {
    return {
      query,
      totalMatches: 0,
      shownMatches: 0,
      body: `[全文精确核验 · 100% 已扫描（共 ${totalChars} 字）| 空关键词]`,
    };
  }
  const re = new RegExp(terms.map(escapeRegExpLiteral).join('|'), 'i');
  const lines = text.split(/\r?\n/);
  const matchedIndices: number[] = [];
  for (let i = 0; i < lines.length; i += 1) {
    if (re.test(lines[i])) matchedIndices.push(i);
  }
  const totalMatches = matchedIndices.length;
  const maxMatches = Math.max(1, Math.min(50, Math.floor(Number(opts?.maxMatches ?? 25)) || 25));
  const ctx = Math.max(0, Math.min(5, Number.isFinite(Number(opts?.contextLines)) ? Math.floor(Number(opts!.contextLines)) : 2));
  const maxChars = Math.max(500, Math.min(16_000, Math.floor(Number(opts?.maxChars ?? 8000)) || 8000));

  if (totalMatches === 0) {
    const previewBudget = Math.min(600, Math.max(200, maxChars - 220));
    const headPreview = text.slice(0, previewBudget).trim();
    return {
      query,
      totalMatches: 0,
      shownMatches: 0,
      body: [
        `[全文精确核验 · 100% 已扫描（共 ${totalChars} 字 / ${lines.length} 行）| 匹配 "${query}": 0 处 — 原件全文确无该关键词]`,
        headPreview ? `[原件头部结构预览（确认文件归属）]\n${headPreview}${totalChars > previewBudget ? '\n…' : ''}` : '',
      ].filter(Boolean).join('\n'),
    };
  }

  const picked = matchedIndices.slice(0, maxMatches);
  const spans: Array<[number, number]> = [];
  for (const idx of picked) {
    const start = Math.max(0, idx - ctx);
    const end = Math.min(lines.length - 1, idx + ctx);
    const prev = spans[spans.length - 1];
    if (prev && start <= prev[1] + 1) {
      prev[1] = Math.max(prev[1], end);
    } else {
      spans.push([start, end]);
    }
  }

  const headerLine = `[全文精确核验 · 100% 已扫描（共 ${totalChars} 字 / ${lines.length} 行）| 匹配 "${query}": ${totalMatches} 处${totalMatches > picked.length ? `（展示前 ${picked.length} 处）` : '（已全部列出）'}]`;
  const outParts: string[] = [headerLine];
  let usedChars = headerLine.length;
  let shownMatches = 0;
  const matchedSet = new Set(matchedIndices);
  let truncatedOutput = false;

  for (const [s, e] of spans) {
    const blockLines: string[] = [`[行 ${s + 1}-${e + 1}]`];
    let blockMatches = 0;
    for (let i = s; i <= e; i += 1) {
      const isMatch = matchedSet.has(i);
      const mark = isMatch ? '>' : ' ';
      if (isMatch) blockMatches += 1;
      blockLines.push(`${mark}${i + 1}: ${formatMatchedLine(lines[i], re, isMatch)}`);
    }
    const piece = blockLines.join('\n');
    if (usedChars + piece.length + 2 > maxChars && outParts.length > 1) {
      truncatedOutput = true;
      break;
    }
    outParts.push(piece.length > maxChars - 120 ? `${piece.slice(0, maxChars - 120)}…` : piece);
    usedChars += piece.length + 1;
    shownMatches += blockMatches;
  }
  if (truncatedOutput) {
    outParts.push(`（更多命中超出单次展示上限 ${maxChars} 字；可缩小 match 关键词或配合 offset 分页查看）`);
  }

  return {
    query,
    totalMatches,
    shownMatches,
    body: outParts.join('\n'),
  };
}

/**
 * 按 blockId 无损分页读取单轮 Q↔A Block 的完整原文（逃生口：打破流前召回截断上限）。
 * 支持 part ('all' | 'user' | 'assistant')、offset/limit 精确翻页、前后相邻 Block 指针与挂载外部细节清单。
 */
export function readBlockFull(
  blockId: string,
  opts?: {
    part?: 'all' | 'user' | 'assistant';
    offset?: number;
    limit?: number;
    match?: string;
    contextLines?: number;
    maxMatches?: number;
    includeNeighbors?: boolean;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
    allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
  },
): ReadBlockFullResult | null {
  const id = String(blockId || '').trim();
  if (!id || !SAFE_ID_RE.test(id)) return null;
  const blk = getBlock(id);
  if (!blk) return null;
  const sess = getSession(blk.sessionId);
  if (!sess) return null;

  if (opts?.excludeSessionId && blk.sessionId === opts.excludeSessionId) {
    const allowedCur = opts.allowCurrentSessionNodeIds;
    const hitAllowed = Boolean(
      allowedCur
      && ((blk.userNodeId && allowedCur.has(blk.userNodeId)) || (blk.assistantNodeId && allowedCur.has(blk.assistantNodeId))),
    );
    if (!hitAllowed) return null;
  }
  if (opts?.allowedSessionIds != null && !opts.allowedSessionIds.has(blk.sessionId)) {
    return null;
  }

  const nodeById = new Map<string, ChatNode>();
  for (const n of sess.nodes || []) nodeById.set(n.id, n);
  const uNode = blk.userNodeId ? nodeById.get(blk.userNodeId) : undefined;
  const aNode = blk.assistantNodeId ? nodeById.get(blk.assistantNodeId) : undefined;
  const uText = uNode ? String(uNode.content || '').trim() : '';
  const aText = aNode ? String(aNode.content || '').trim() : '';

  const part: 'all' | 'user' | 'assistant' =
    opts?.part === 'user' || opts?.part === 'assistant' ? opts.part : 'all';

  let fullText = '';
  if (part === 'user') {
    fullText = uText;
  } else if (part === 'assistant') {
    fullText = aText;
  } else if (uText && aText) {
    fullText = `[用户提问]\n${uText}\n\n[助手回复]\n${aText}`;
  } else if (uText) {
    fullText = `[用户提问]\n${uText}`;
  } else if (aText) {
    fullText = `[助手回复]\n${aText}`;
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
  const prevBlockId = prevBlk ? prevBlk.id : null;
  const nextBlockId = nextBlk ? nextBlk.id : null;

  const makePreview = (b: BlockRecord | null): string | undefined => {
    if (!b) return undefined;
    const pu = b.userNodeId ? String(nodeById.get(b.userNodeId)?.content || '').replace(/\s+/g, ' ').trim() : '';
    const pa = b.assistantNodeId ? String(nodeById.get(b.assistantNodeId)?.content || '').replace(/\s+/g, ' ').trim() : '';
    const combined = [pu ? `Q: ${pu.slice(0, 110)}` : '', pa ? `A: ${pa.slice(0, 110)}` : ''].filter(Boolean).join(' | ');
    return combined.slice(0, 240);
  };
  const prevPreview = opts?.includeNeighbors ? makePreview(prevBlk) : undefined;
  const nextPreview = opts?.includeNeighbors ? makePreview(nextBlk) : undefined;

  const details = listBlockDetails(blk.id).map((d) => ({
    id: d.id,
    kind: d.kind,
    toolName: d.toolName,
    title: d.title,
    bytes: d.bytes,
    sourceDate: formatDateYmd(d.sourceCreatedAt || d.createdAt) || '',
  }));

  const sourceDate = formatDateYmd(blk.updatedAt || blk.createdAt || sess.updatedAt) || '';
  const turnTag = blk.turnIndex >= 0 ? `#${blk.turnIndex + 1}` : '?';

  const footers: string[] = [];
  if (details.length) {
    footers.push(`[挂载外部细节: ${details.map((d) => `detailId=${d.id}(${d.toolName}, ${d.bytes}B)`).join(' ; ')}]`);
  }
  if (prevBlockId || nextBlockId) {
    const navParts: string[] = [];
    if (prevBlockId) navParts.push(`prevBlockId=${prevBlockId}${prevPreview ? ` (${prevPreview})` : ''}`);
    if (nextBlockId) navParts.push(`nextBlockId=${nextBlockId}${nextPreview ? ` (${nextPreview})` : ''}`);
    footers.push(`[相邻轮次: ${navParts.join(' | ')}]`);
  }

  if (matchQueryRaw) {
    const matched = matchFullTextLines(fullText, matchQueryRaw, {
      contextLines: opts?.contextLines,
      maxMatches: opts?.maxMatches,
      maxChars: limit,
    });
    const header = `[历史问答 Block 全文核验 · ${sourceDate || '未知日期'} | sessionId=${blk.sessionId} | 《${sess.title || '新对话'}》 | turn=${turnTag} | blockId=${blk.id} | 已扫描 100%（共 ${totalChars} 字）]\n`;
    const text = `${header}${matched.body}${footers.length ? `\n${footers.join('\n')}` : ''}`;
    return {
      blockId: blk.id,
      sessionId: blk.sessionId,
      sessionTitle: sess.title || '新对话',
      turnIndex: blk.turnIndex,
      sourceDate,
      part,
      userChars: uText.length,
      assistantChars: aText.length,
      totalChars,
      shownStart: 0,
      shownEnd: totalChars,
      hasMore: false,
      nextOffset: null,
      prevBlockId,
      nextBlockId,
      ...(prevPreview !== undefined ? { prevPreview } : {}),
      ...(nextPreview !== undefined ? { nextPreview } : {}),
      details,
      text,
      verifiedFull: true,
      matchQuery: matched.query,
      totalMatches: matched.totalMatches,
    };
  }

  const shownStart = Math.min(offset, totalChars);
  const slice = fullText.slice(shownStart, shownStart + limit);
  const shownEnd = shownStart + slice.length;
  const hasMore = shownEnd < totalChars;
  const nextOffset = hasMore ? shownEnd : null;

  const progressTag = hasMore
    ? `展示 ${shownStart}-${shownEnd}/${totalChars} 字 | 剩余 ${totalChars - shownEnd} 字可传 offset=${nextOffset} 续读`
    : `展示 ${shownStart}-${shownEnd}/${totalChars} 字 | 已完整展示`;
  const header = `[历史问答 Block 原文 · ${sourceDate || '未知日期'} | sessionId=${blk.sessionId} | 《${sess.title || '新对话'}》 | turn=${turnTag} | blockId=${blk.id} | ${progressTag}]\n`;

  const text = `${header}${slice}${footers.length ? `\n${footers.join('\n')}` : ''}`;

  return {
    blockId: blk.id,
    sessionId: blk.sessionId,
    sessionTitle: sess.title || '新对话',
    turnIndex: blk.turnIndex,
    sourceDate,
    part,
    userChars: uText.length,
    assistantChars: aText.length,
    totalChars,
    shownStart,
    shownEnd,
    hasMore,
    nextOffset,
    prevBlockId,
    nextBlockId,
    ...(prevPreview !== undefined ? { prevPreview } : {}),
    ...(nextPreview !== undefined ? { nextPreview } : {}),
    details,
    text,
  };
}

/** 列出某条会话活跃路径上的全部 Block 轻量目录（不含完整正文，便于按需挑 blockId 精读） */
export function listSessionBlockIndex(
  sessionId: string,
  opts?: {
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
    allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
  },
): SessionBlockIndexEntry[] {
  const sid = String(sessionId || '').trim();
  if (!sid || !SAFE_ID_RE.test(sid)) return [];
  if (opts?.allowedSessionIds != null && !opts.allowedSessionIds.has(sid)) {
    return [];
  }
  const restrictCur = Boolean(opts?.excludeSessionId && sid === opts.excludeSessionId);
  const allowedCurNodes = restrictCur ? (opts?.allowCurrentSessionNodeIds || null) : null;
  if (restrictCur && (!allowedCurNodes || !allowedCurNodes.size)) return [];

  const sess = getSession(sid);
  if (!sess) return [];
  const nodeById = new Map<string, ChatNode>();
  for (const n of sess.nodes || []) nodeById.set(n.id, n);
  let activeBlocks = getSessionActiveBlocks(sid);
  if (restrictCur && allowedCurNodes) {
    activeBlocks = activeBlocks.filter(
      (b) => (b.userNodeId && allowedCurNodes.has(b.userNodeId)) || (b.assistantNodeId && allowedCurNodes.has(b.assistantNodeId)),
    );
  }
  return activeBlocks.map((b) => {
    const uRaw = b.userNodeId ? String(nodeById.get(b.userNodeId)?.content || '').trim() : '';
    const aRaw = b.assistantNodeId ? String(nodeById.get(b.assistantNodeId)?.content || '').trim() : '';
    const dets = b.hasDetails ? listBlockDetails(b.id) : [];
    return {
      blockId: b.id,
      turnIndex: b.turnIndex,
      sourceDate: formatDateYmd(b.updatedAt || b.createdAt || sess.updatedAt) || '',
      userChars: uRaw.length,
      assistantChars: aRaw.length,
      userPreview: uRaw.replace(/\s+/g, ' ').slice(0, 160),
      assistantPreview: aRaw.replace(/\s+/g, ' ').slice(0, 160),
      hasDetails: b.hasDetails,
      detailSummary: b.detailSummary || '',
      detailIds: dets.map((d) => d.id),
    };
  });
}

/** 懒加载并按 focus、精确 offset/limit 分页或 match 全文核验读取某条 Tier 3 外部细节（强制带历史快照非实时标签） */
export function readBlockDetail(
  detailId: string,
  opts?: {
    focus?: string;
    maxChars?: number;
    offset?: number;
    limit?: number;
    match?: string;
    contextLines?: number;
    maxMatches?: number;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
    allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
  },
): ReadBlockDetailResult | null {
  const id = String(detailId || '').trim();
  if (!id || !SAFE_ID_RE.test(id)) return null;
  const meta = rowToDetailMeta(getDb().get('blockDetails', { id }) as Record<string, unknown> | null);
  if (!meta) return null;

  if (opts?.excludeSessionId && meta.sessionId === opts.excludeSessionId) {
    const allowedCur = opts.allowCurrentSessionNodeIds;
    if (!allowedCur || !meta.nodeId || !allowedCur.has(meta.nodeId)) return null;
  }
  if (opts?.allowedSessionIds != null && !opts.allowedSessionIds.has(meta.sessionId)) {
    return null;
  }

  const fullPath = resolveDetailFilePath(meta.filePath);
  if (!fullPath || !fs.existsSync(fullPath)) return null;
  let rawJson = '';
  try {
    rawJson = fs.readFileSync(fullPath, 'utf8');
  } catch {
    return null;
  }

  const rawLimit = opts?.limit !== undefined ? Number(opts.limit) : Number(opts?.maxChars ?? 4000);
  const limit = Number.isFinite(rawLimit) && rawLimit > 0
    ? Math.max(400, Math.min(16_000, Math.floor(rawLimit)))
    : 4000;
  const dateYmd = formatDateYmd(meta.sourceCreatedAt || meta.createdAt) || '未知日期';
  const baseHeader = `[历史外部细节快照 · ${dateYmd} · 非实时 | detailId=${meta.id} | ${meta.toolName} | ${meta.title}`;
  const formatted = formatDetailPayloadForModel(meta, rawJson).trim();
  const totalChars = formatted.length;
  const matchQueryRaw = typeof opts?.match === 'string' ? opts.match.trim() : '';

  if (matchQueryRaw) {
    const matched = matchFullTextLines(formatted, matchQueryRaw, {
      contextLines: opts?.contextLines,
      maxMatches: opts?.maxMatches,
      maxChars: limit,
    });
    const header = `${baseHeader} | 全文核验 100%（共 ${totalChars} 字）]\n`;
    return {
      meta,
      text: header + matched.body,
      totalChars,
      shownStart: 0,
      shownEnd: totalChars,
      hasMore: false,
      nextOffset: null,
      verifiedFull: true,
      matchQuery: matched.query,
      totalMatches: matched.totalMatches,
    };
  }

  const hasExplicitOffset = opts?.offset !== undefined && Number.isFinite(Number(opts.offset));

  let body = '';
  let shownStart = 0;
  let shownEnd = totalChars;
  let hasMore = false;
  let nextOffset: number | null = null;

  if (hasExplicitOffset) {
    const offset = Math.max(0, Math.floor(Number(opts!.offset)));
    shownStart = Math.min(offset, totalChars);
    // 精确分页模式下，limit 直接对应原文字符步长，确保连续 offset=nextOffset 无缝拼回完整原文
    body = formatted.slice(shownStart, shownStart + limit);
    shownEnd = shownStart + body.length;
    hasMore = shownEnd < totalChars;
    nextOffset = hasMore ? shownEnd : null;
  } else {
    const bodyBudget = Math.max(200, limit - baseHeader.length - 64);
    const sliced = sliceAroundFocusWithRange(formatted, opts?.focus, bodyBudget);
    body = sliced.body;
    shownStart = sliced.shownStart;
    shownEnd = sliced.shownEnd;
    hasMore = sliced.hasMore;
    nextOffset = sliced.nextOffset;
  }

  const rangeTag = hasMore
    ? ` | 展示 ${shownStart}-${shownEnd}/${totalChars} 字（可用 offset=${nextOffset} 续读）`
    : ` | 展示 ${shownStart}-${shownEnd}/${totalChars} 字（已完整展示，无截断）`;
  const header = `${baseHeader}${rangeTag}]\n`;

  return {
    meta,
    text: header + body,
    totalChars,
    shownStart,
    shownEnd,
    hasMore,
    nextOffset,
  };
}

/** 隐私清理：删除整条会话的 blocks、blockDetails、detail_fts 及磁盘 details/<sessionId>/ 目录 */
export function removeSessionDetails(sessionId: string): void {
  const db = getDb();
  deleteDetailFtsBySessionId(sessionId);
  db.delete('blockDetails', { sessionId });
  db.delete('blocks', { sessionId });
  if (SAFE_ID_RE.test(sessionId)) {
    const dir = path.resolve(detailsRootDir(), sessionId);
    const root = path.resolve(detailsRootDir());
    if (dir.startsWith(root + path.sep)) {
      try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* ignore */ }
    }
  }
}

/** 隐私清理：删除被回退/移除节点关联的 blockDetails 行、detail_fts 行与磁盘 JSON 文件 */
export function removeNodeDetails(sessionId: string, nodeIds: string[]): void {
  if (!nodeIds.length) return;
  const doomed = new Set<string>(nodeIds);
  const db = getDb();
  const rows = (db.all('blockDetails', { sessionId }) as Array<Record<string, unknown>>)
    .map(rowToDetailMeta)
    .filter((x): x is BlockDetailMeta => !!x);

  const affectedBlocks = new Set<string>();
  for (const r of rows) {
    if (doomed.has(r.blockId) || (r.nodeId && doomed.has(r.nodeId))) {
      deleteDetailFtsByDetailId(r.id);
      db.delete('blockDetails', { id: r.id });
      const fp = resolveDetailFilePath(r.filePath);
      if (fp) {
        try { fs.rmSync(fp, { force: true }); } catch { /* ignore */ }
      }
      affectedBlocks.add(r.blockId);
    }
  }
  syncSessionBlocks(sessionId);
  for (const bid of affectedBlocks) refreshBlockDetailSummary(bid);
}

/* ---------------- Tier 3 纯关键词倒排索引（detail_fts，零向量池污染） ---------------- */

function extractDetailDeltaText(rawJson: string, explicitDeltaText?: string): string {
  if (typeof explicitDeltaText === 'string' && explicitDeltaText.trim()) {
    return explicitDeltaText.trim();
  }
  try {
    const data = JSON.parse(rawJson) as Record<string, unknown>;
    const parts: string[] = [];
    if (typeof data.delta_summary === 'string' && data.delta_summary.trim()) {
      parts.push(data.delta_summary.trim());
    }
    if (Array.isArray(data.step_diffs)) {
      for (const d of data.step_diffs as Array<Record<string, unknown>>) {
        if (!d || typeof d !== 'object') continue;
        if (typeof d.grounded_action === 'string' && d.grounded_action.trim()) parts.push(d.grounded_action.trim());
        else if (typeof d.action === 'string' && d.action.trim()) parts.push(d.action.trim());
        if (typeof d.highlight === 'string' && d.highlight.trim()) parts.push(d.highlight.trim());
        if (Array.isArray(d.changed)) {
          for (const c of d.changed) if (typeof c === 'string' && c.trim()) parts.push(c.trim());
        }
        if (Array.isArray(d.added)) {
          for (const a of d.added) if (typeof a === 'string' && a.trim()) parts.push(a.trim());
        }
      }
    }
    return parts.join('\n').slice(0, 12_000);
  } catch {
    return '';
  }
}

function dedupLinesForFts(text: string): string {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const key = rawLine.trim();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push(key);
  }
  return out.join('\n');
}

function extractDetailIndexParts(
  meta: BlockDetailMeta,
  rawJson: string,
  explicitDeltaText?: string,
): { titleText: string; deltaText: string; bodyText: string; titleTok: string; deltaTok: string; bodyTok: string } {
  const titleText = `${meta.title || ''} ${meta.toolName || ''}`.trim();
  const deltaText = extractDetailDeltaText(rawJson, explicitDeltaText);
  const formatted = formatDetailPayloadForModel(meta, rawJson).trim();
  const bodyText = dedupLinesForFts(formatted);
  return {
    titleText,
    deltaText,
    bodyText,
    titleTok: tokenizeForIndex(titleText, 240),
    deltaTok: deltaText ? tokenizeForIndex(deltaText, 1600) : '',
    bodyTok: bodyText ? tokenizeForIndex(bodyText, 4800) : '',
  };
}

function syncDetailFtsRow(
  meta: BlockDetailMeta,
  rawJson: string,
  explicitDeltaText?: string,
  opts?: { isNew?: boolean },
): void {
  const db = getDb();
  if (!ensureDetailFtsTable(db) || !db.runRaw) return;
  try {
    const parts = extractDetailIndexParts(meta, rawJson, explicitDeltaText);
    if (!opts?.isNew) {
      db.runRaw('DELETE FROM detail_fts WHERE detail_id = ?', meta.id);
    }
    db.runRaw(
      'INSERT INTO detail_fts (detail_id, session_id, block_id, kind, tool_name, title_tok, delta_tok, body_tok) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
      meta.id,
      meta.sessionId,
      meta.blockId,
      meta.kind,
      meta.toolName,
      parts.titleTok,
      parts.deltaTok,
      parts.bodyTok,
    );
    detailFtsPopulatedDbs.add(db as unknown as object);
  } catch {
    // FTS 同步失败不阻断冷文件写盘主流程
  }
}

function deleteDetailFtsByDetailId(detailId: string): void {
  const db = getDb();
  if (!ensureDetailFtsTable(db) || !db.runRaw) return;
  try {
    db.runRaw('DELETE FROM detail_fts WHERE detail_id = ?', detailId);
  } catch { /* ignore */ }
}

function deleteDetailFtsBySessionId(sessionId: string): void {
  const db = getDb();
  if (!ensureDetailFtsTable(db) || !db.runRaw) return;
  try {
    db.runRaw('DELETE FROM detail_fts WHERE session_id = ?', sessionId);
  } catch { /* ignore */ }
}

/** 补建或全量重建 Tier 3 冷箱纯关键词倒排表 detail_fts（零向量调用、不触碰 searchChunks） */
export function backfillDetailFts({ forceRebuild = false }: { forceRebuild?: boolean } = {}): {
  indexed: number;
  removed: number;
} {
  const db = getDb();
  if (!ensureDetailFtsTable(db) || !db.runRaw || !db.queryRaw) {
    return { indexed: 0, removed: 0 };
  }
  const metas = (db.all('blockDetails') as Array<Record<string, unknown>>)
    .map(rowToDetailMeta)
    .filter((x): x is BlockDetailMeta => !!x);
  const liveIds = new Set(metas.map((m) => m.id));
  let indexed = 0;
  let removed = 0;

  db.transaction(() => {
    const existingIds = new Set<string>();
    if (forceRebuild) {
      db.runRaw!('DELETE FROM detail_fts');
    } else {
      const ftsRows = db.queryRaw!('SELECT detail_id FROM detail_fts') as Array<{ detail_id: string }>;
      for (const r of ftsRows) {
        if (!r.detail_id) continue;
        if (!liveIds.has(r.detail_id)) {
          db.runRaw!('DELETE FROM detail_fts WHERE detail_id = ?', r.detail_id);
          removed += 1;
        } else {
          existingIds.add(r.detail_id);
        }
      }
    }

    for (const meta of metas) {
      if (!forceRebuild && existingIds.has(meta.id)) continue;
      const fullPath = resolveDetailFilePath(meta.filePath);
      if (!fullPath || !fs.existsSync(fullPath)) continue;
      let rawJson = '';
      try {
        rawJson = fs.readFileSync(fullPath, 'utf8');
      } catch {
        continue;
      }
      syncDetailFtsRow(meta, rawJson, undefined, { isNew: true });
      indexed += 1;
    }
  });

  return { indexed, removed };
}

function buildDetailSearchSnippet(
  meta: BlockDetailMeta,
  rawJson: string,
  terms: string[],
  matchedInDelta: boolean,
): string {
  const deltaText = matchedInDelta ? extractDetailDeltaText(rawJson) : '';
  const sourceText = deltaText || formatDetailPayloadForModel(meta, rawJson).trim();
  if (!sourceText) return '';
  const lines = sourceText.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const lowerTerms = terms.map((t) => t.toLowerCase()).filter((t) => t.length >= 2);
  if (lowerTerms.length) {
    const picked: string[] = [];
    for (let i = 0; i < lines.length; i += 1) {
      const low = lines[i].toLowerCase();
      if (lowerTerms.some((t) => low.includes(t))) {
        if (i > 0 && picked.length === 0) picked.push(lines[i - 1]);
        picked.push(lines[i]);
        if (i + 1 < lines.length && picked.join(' | ').length < 220) picked.push(lines[i + 1]);
        if (picked.join(' | ').length >= 260) break;
      }
    }
    if (picked.length) {
      const dedup = [...new Set(picked)];
      const joined = dedup.join(' | ');
      return joined.length > 280 ? `${joined.slice(0, 279)}…` : joined;
    }
  }
  const compact = lines.slice(0, 4).join(' | ');
  return compact.length > 280 ? `${compact.slice(0, 279)}…` : compact;
}

/**
 * 全库纯关键词反查 Tier 3 冷细节（SQLite 下走 detail_fts 三列加权 BM25：delta=4× / title=2.5× / body=1×；
 * 非 SQLite 文件引擎下自动降级为轻扫文件匹配；绝不污染向量池，严格遵守作用域隔离）。
 */
export function searchBlockDetails(
  query: string,
  opts?: {
    kind?: BlockDetailKind | null;
    limit?: number;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
    allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
  },
): BlockDetailSearchHit[] {
  const q = String(query || '').trim();
  if (!q) return [];
  if (opts?.allowedSessionIds != null && opts.allowedSessionIds.size === 0) return [];
  const limit = Math.max(1, Math.min(20, Math.floor(Number(opts?.limit ?? 8)) || 8));
  const parsed = parseSearchQuery(q);
  const terms = [...new Set([
    ...parsed.bm25Terms,
    ...q.split(/[\s,，、/;；|"'()（）]+/).map((s) => s.trim().toLowerCase()).filter((s) => s.length >= 2),
  ])];
  const contentTerms = parsed.bm25Terms.length
    ? [...new Set(parsed.bm25Terms.map((t) => t.toLowerCase()).filter(Boolean))]
    : terms;
  const totalTerms = contentTerms.length;
  const minRelaxedTerms = totalTerms >= 3 ? 2 : 1;
  if (!terms.length && !parsed.strictFts && !parsed.relaxedFts) return [];

  const countMatchedTerms = (haystackLower: string): number => {
    let cnt = 0;
    for (const t of contentTerms) {
      if (haystackLower.includes(t)) cnt += 1;
    }
    return cnt;
  };

  const isMetaAllowed = (meta: BlockDetailMeta): boolean => {
    if (opts?.kind && meta.kind !== opts.kind) return false;
    if (opts?.excludeSessionId && meta.sessionId === opts.excludeSessionId) {
      const allowedCur = opts.allowCurrentSessionNodeIds;
      if (!allowedCur || !meta.nodeId || !allowedCur.has(meta.nodeId)) return false;
    }
    if (opts?.allowedSessionIds != null && !opts.allowedSessionIds.has(meta.sessionId)) {
      return false;
    }
    return true;
  };

  const db = getDb();
  const sessTitleCache = new Map<string, string>();
  const getSessionTitle = (sid: string): string => {
    const cached = sessTitleCache.get(sid);
    if (cached !== undefined) return cached;
    const t = getSession(sid)?.title || '历史对话';
    sessTitleCache.set(sid, t);
    return t;
  };

  const readRawJson = (meta: BlockDetailMeta): string => {
    const fullPath = resolveDetailFilePath(meta.filePath);
    if (!fullPath || !fs.existsSync(fullPath)) return '';
    try { return fs.readFileSync(fullPath, 'utf8'); } catch { return ''; }
  };

  if (ensureDetailFtsTable(db) && db.queryRaw) {
    // 兼容存量老库：仅首次查询时用 O(1) LIMIT 1 检查 detail_fts 是否有数据，避免每次全表 count(*) 扫 FTS5
    if (!detailFtsPopulatedDbs.has(db as unknown as object)) {
      try {
        const hasFts = db.queryRaw('SELECT 1 AS ok FROM detail_fts LIMIT 1') as Array<{ ok: number }>;
        if (hasFts.length > 0) {
          detailFtsPopulatedDbs.add(db as unknown as object);
        } else {
          const hasBd = db.queryRaw('SELECT 1 AS ok FROM blockDetails LIMIT 1') as Array<{ ok: number }>;
          if (hasBd.length > 0) {
            backfillDetailFts();
            detailFtsPopulatedDbs.add(db as unknown as object);
          }
        }
      } catch { /* ignore */ }
    }

    const queryFtsRows = (expr: string, fetchLimit: number) => {
      if (!expr) return [] as Array<{ detail_id: string; session_id: string; kind: string; rank: number }>;
      try {
        return db.queryRaw!(
          'SELECT detail_id, session_id, kind, bm25(detail_fts, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 4.0, 1.0) AS rank FROM detail_fts WHERE detail_fts MATCH ? ORDER BY rank ASC LIMIT ?',
          expr,
          fetchLimit,
        ) as Array<{ detail_id: string; session_id: string; kind: string; rank: number }>;
      } catch {
        return [];
      }
    };

    const isFtsRowAllowed = (r: { session_id?: string; kind?: string }): boolean => {
      if (opts?.kind && r.kind !== opts.kind) return false;
      const sid = String(r.session_id || '');
      if (opts?.allowedSessionIds != null && !opts.allowedSessionIds.has(sid)) {
        return false;
      }
      if (opts?.excludeSessionId && sid === opts.excludeSessionId && !opts.allowCurrentSessionNodeIds?.size) {
        return false;
      }
      return true;
    };

    const hasSubsetScope = Boolean(opts?.allowedSessionIds && opts.allowedSessionIds.size > 0);
    const fetchCap = hasSubsetScope ? Math.max(limit * 10, 120) : Math.max(limit * 4, 40);
    const strictReadCap = Math.min(fetchCap, Math.max(limit + 6, Math.ceil(limit * 1.75)));
    const strictRows = parsed.strictFts ? queryFtsRows(parsed.strictFts, fetchCap) : [];
    const strictIds = new Set<string>();
    const strictHits: BlockDetailSearchHit[] = [];

    for (const r of strictRows) {
      if (!r.detail_id || strictIds.has(r.detail_id)) continue;
      if (!isFtsRowAllowed(r)) continue;
      const meta = rowToDetailMeta(db.get('blockDetails', { id: r.detail_id }) as Record<string, unknown> | null);
      if (!meta || !isMetaAllowed(meta)) continue;
      strictIds.add(r.detail_id);
      const rawJson = readRawJson(meta);
      const deltaLow = extractDetailDeltaText(rawJson).toLowerCase();
      const matchedInDelta = deltaLow.length > 0 && contentTerms.some((t) => deltaLow.includes(t));
      const score = Math.abs(Number(r.rank) || 0) + (matchedInDelta ? 2.5 : 0);
      strictHits.push({
        detailId: meta.id,
        sessionId: meta.sessionId,
        sessionTitle: getSessionTitle(meta.sessionId),
        blockId: meta.blockId,
        nodeId: meta.nodeId,
        kind: meta.kind,
        toolName: meta.toolName,
        title: meta.title,
        bytes: meta.bytes,
        sourceDate: formatDateYmd(meta.sourceCreatedAt || meta.createdAt) || '',
        score: Number(score.toFixed(4)),
        matchedInDelta,
        matchMode: 'strict',
        matchedTerms: totalTerms,
        totalTerms,
        snippet: buildDetailSearchSnippet(meta, rawJson, contentTerms, matchedInDelta),
      });
      if (strictHits.length >= strictReadCap) break;
    }
    strictHits.sort((a, b) => (b.score - a.score) || a.detailId.localeCompare(b.detailId));

    // 仅当精确全词命中不足 3 条时，才谨慎补充宽松部分词命中，并严控噪声上限（≤4 条，3+ 词查询至少命中 2 词）
    const relaxedHits: BlockDetailSearchHit[] = [];
    const strictThreshold = Math.min(limit, 3);
    const relaxedCap = strictHits.length === 0
      ? Math.min(limit, 4)
      : Math.min(Math.max(0, limit - strictHits.length), 3);
    if (strictHits.length < strictThreshold && parsed.relaxedFts && parsed.relaxedFts !== parsed.strictFts) {
      const relaxedRows = queryFtsRows(parsed.relaxedFts, fetchCap);
      const seenRelaxed = new Set<string>(strictIds);
      const maxRelaxedDiskReads = Math.max(limit * 3, 20);
      let relaxedChecked = 0;
      for (const r of relaxedRows) {
        if (!r.detail_id || seenRelaxed.has(r.detail_id)) continue;
        seenRelaxed.add(r.detail_id);
        if (!isFtsRowAllowed(r)) continue;
        const meta = rowToDetailMeta(db.get('blockDetails', { id: r.detail_id }) as Record<string, unknown> | null);
        if (!meta || !isMetaAllowed(meta)) continue;
        relaxedChecked += 1;
        const rawJson = readRawJson(meta);
        const deltaText = extractDetailDeltaText(rawJson);
        const deltaLow = deltaText.toLowerCase();
        const bodyText = formatDetailPayloadForModel(meta, rawJson);
        const haystackLow = `${meta.title} ${meta.toolName}\n${deltaText}\n${bodyText}`.toLowerCase();
        const matchedTerms = countMatchedTerms(haystackLow);
        if (matchedTerms < minRelaxedTerms) {
          if (relaxedChecked >= maxRelaxedDiskReads) break;
          continue;
        }
        const matchedInDelta = deltaLow.length > 0 && contentTerms.some((t) => deltaLow.includes(t));
        const score = Math.abs(Number(r.rank) || 0) * 0.72 + (matchedInDelta ? 2.5 : 0);
        relaxedHits.push({
          detailId: meta.id,
          sessionId: meta.sessionId,
          sessionTitle: getSessionTitle(meta.sessionId),
          blockId: meta.blockId,
          nodeId: meta.nodeId,
          kind: meta.kind,
          toolName: meta.toolName,
          title: meta.title,
          bytes: meta.bytes,
          sourceDate: formatDateYmd(meta.sourceCreatedAt || meta.createdAt) || '',
          score: Number(score.toFixed(4)),
          matchedInDelta,
          matchMode: 'relaxed',
          matchedTerms,
          totalTerms,
          snippet: buildDetailSearchSnippet(meta, rawJson, contentTerms, matchedInDelta),
        });
        if (relaxedHits.length >= relaxedCap + 4 || relaxedChecked >= maxRelaxedDiskReads) break;
      }
      relaxedHits.sort(
        (a, b) =>
          ((b.matchedTerms ?? 0) - (a.matchedTerms ?? 0))
          || (Number(b.matchedInDelta) - Number(a.matchedInDelta))
          || (b.score - a.score)
          || a.detailId.localeCompare(b.detailId),
      );
    }

    return [...strictHits.slice(0, limit), ...relaxedHits.slice(0, relaxedCap)].slice(0, limit);
  }

  // 非 SQLite 兜底引擎（ORM_ENGINE=file）：镜像相同的 strict vs relaxed 精度纪律
  const allMetas = (db.all('blockDetails') as Array<Record<string, unknown>>)
    .map(rowToDetailMeta)
    .filter((x): x is BlockDetailMeta => !!x && isMetaAllowed(x));
  const strictScored: BlockDetailSearchHit[] = [];
  const relaxedScored: BlockDetailSearchHit[] = [];

  for (const meta of allMetas) {
    const rawJson = readRawJson(meta);
    if (!rawJson) continue;
    const titleLow = `${meta.title} ${meta.toolName}`.toLowerCase();
    const deltaLow = extractDetailDeltaText(rawJson).toLowerCase();
    const bodyLow = formatDetailPayloadForModel(meta, rawJson).toLowerCase();

    let score = 0;
    let deltaHits = 0;
    let matchedTerms = 0;
    for (const term of contentTerms) {
      const inTitle = titleLow.includes(term);
      const inDelta = deltaLow.length > 0 && deltaLow.includes(term);
      const inBody = bodyLow.includes(term);
      if (inTitle || inDelta || inBody) matchedTerms += 1;
      if (inTitle) score += 2.5;
      if (inDelta) {
        score += 4.0;
        deltaHits += 1;
      }
      if (inBody) score += 1.0;
    }
    if (score <= 0 || matchedTerms === 0) continue;
    const isStrict = matchedTerms >= totalTerms;
    if (!isStrict && matchedTerms < minRelaxedTerms) continue;
    const matchedInDelta = deltaHits > 0;
    if (isStrict && totalTerms > 1) score *= 1.35;
    if (matchedInDelta) score += 2.5;

    const hit: BlockDetailSearchHit = {
      detailId: meta.id,
      sessionId: meta.sessionId,
      sessionTitle: getSessionTitle(meta.sessionId),
      blockId: meta.blockId,
      nodeId: meta.nodeId,
      kind: meta.kind,
      toolName: meta.toolName,
      title: meta.title,
      bytes: meta.bytes,
      sourceDate: formatDateYmd(meta.sourceCreatedAt || meta.createdAt) || '',
      score: Number(score.toFixed(4)),
      matchedInDelta,
      matchMode: isStrict ? 'strict' : 'relaxed',
      matchedTerms,
      totalTerms,
      snippet: buildDetailSearchSnippet(meta, rawJson, contentTerms, matchedInDelta),
    };
    if (isStrict) strictScored.push(hit);
    else relaxedScored.push(hit);
  }

  strictScored.sort((a, b) => (b.score - a.score) || a.detailId.localeCompare(b.detailId));
  relaxedScored.sort(
    (a, b) =>
      ((b.matchedTerms ?? 0) - (a.matchedTerms ?? 0))
      || (Number(b.matchedInDelta) - Number(a.matchedInDelta))
      || (b.score - a.score)
      || a.detailId.localeCompare(b.detailId),
  );
  if (strictScored.length >= Math.min(limit, 3)) {
    return strictScored.slice(0, limit);
  }
  const relaxedCap = strictScored.length === 0
    ? Math.min(limit, 4)
    : Math.min(Math.max(0, limit - strictScored.length), 3);
  return [...strictScored.slice(0, limit), ...relaxedScored.slice(0, relaxedCap)].slice(0, limit);
}
