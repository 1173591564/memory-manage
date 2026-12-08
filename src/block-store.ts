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
import { formatDateYmd, parseSearchQuery } from './tokenizer.js';
import type { BlockDetailKind, BlockDetailMeta, BlockRecord, ChatNode, SessionTree } from './types.js';

const SAFE_ID_RE = /^[\w-]+$/;
const MAX_DETAIL_JSON_CHARS = 128_000;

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
  return {
    id: row.id,
    sessionId: row.sessionId,
    userNodeId: typeof row.userNodeId === 'string' && row.userNodeId ? row.userNodeId : null,
    assistantNodeId: typeof row.assistantNodeId === 'string' && row.assistantNodeId ? row.assistantNodeId : null,
    turnIndex: typeof row.turnIndex === 'number' && Number.isFinite(row.turnIndex) ? row.turnIndex : -1,
    isActive: row.isActive === true || row.isActive === 1,
    hasDetails: row.hasDetails === true || row.hasDetails === 1,
    detailSummary: typeof row.detailSummary === 'string' ? row.detailSummary : '',
    createdAt: Number(row.createdAt || 0) || 0,
    updatedAt: Number(row.updatedAt || 0) || 0,
  };
}

function rowToDetailMeta(row: Record<string, unknown> | null | undefined): BlockDetailMeta | null {
  if (!row || typeof row.id !== 'string' || typeof row.sessionId !== 'string' || typeof row.blockId !== 'string') {
    return null;
  }
  const kindRaw = String(row.kind || 'tool_call');
  const kind: BlockDetailKind = (
    ['web_search', 'tool_call', 'mcp_tool', 'attachment', 'surface', 'reasoning'].includes(kindRaw)
      ? kindRaw
      : 'tool_call'
  ) as BlockDetailKind;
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
      db.upsert('blocks', {
        id: b.id,
        sessionId: b.sessionId,
        userNodeId: b.userNodeId,
        assistantNodeId: b.assistantNodeId,
        turnIndex: b.turnIndex,
        isActive: b.isActive,
        hasDetails: b.hasDetails,
        detailSummary: b.detailSummary || null,
        createdAt: b.createdAt,
        updatedAt: b.updatedAt,
      });
    }
  });

  return proj;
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

/** 写入一条 Tier 3 外部细节冷文件（原子写盘 + 元数据入表 + 刷新所属 Block 摘要） */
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

  return {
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
}

function sliceAroundFocus(text: string, focus: string | undefined, budget: number): string {
  if (text.length <= budget) return text;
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
    let end = Math.min(text.length, start + budget);
    if (end - start < budget && start > 0) start = Math.max(0, end - budget);
    return `${start > 0 ? '…' : ''}${text.slice(start, end).trim()}${end < text.length ? '…' : ''}`;
  }
  const head = Math.floor(budget * 0.58);
  const tail = Math.max(120, budget - head - 5);
  return `${text.slice(0, head).trim()}\n…\n${text.slice(-tail).trim()}`;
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
    return rawJson;
  } catch {
    return rawJson;
  }
}

/** 懒加载并按 focus 裁剪某条 Tier 3 外部细节（强制带历史快照非实时标签） */
export function readBlockDetail(
  detailId: string,
  opts?: {
    focus?: string;
    maxChars?: number;
    excludeSessionId?: string | null;
    allowedSessionIds?: ReadonlySet<string> | null;
    allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
  },
): { meta: BlockDetailMeta; text: string } | null {
  const id = String(detailId || '').trim();
  if (!id || !SAFE_ID_RE.test(id)) return null;
  const meta = rowToDetailMeta(getDb().get('blockDetails', { id }) as Record<string, unknown> | null);
  if (!meta) return null;

  if (opts?.excludeSessionId && meta.sessionId === opts.excludeSessionId) {
    const allowedCur = opts.allowCurrentSessionNodeIds;
    if (!allowedCur || !meta.nodeId || !allowedCur.has(meta.nodeId)) return null;
  }
  if (opts?.allowedSessionIds && opts.allowedSessionIds.size && !opts.allowedSessionIds.has(meta.sessionId)) {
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

  const maxChars = Math.max(400, Math.min(10_000, opts?.maxChars ?? 4000));
  const dateYmd = formatDateYmd(meta.sourceCreatedAt || meta.createdAt) || '未知日期';
  const header = `[历史外部细节快照 · ${dateYmd} · 非实时 | detailId=${meta.id} | ${meta.toolName} | ${meta.title}]\n`;
  const formatted = formatDetailPayloadForModel(meta, rawJson).trim();
  const body = sliceAroundFocus(formatted, opts?.focus, Math.max(200, maxChars - header.length));
  return { meta, text: header + body };
}

/** 隐私清理：删除整条会话的 blocks、blockDetails 及磁盘 details/<sessionId>/ 目录 */
export function removeSessionDetails(sessionId: string): void {
  const db = getDb();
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

/** 隐私清理：删除被回退/移除节点关联的 blockDetails 行与磁盘 JSON 文件 */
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
