/**
 * 结构化工作记忆存储与分支感知检查点解析。
 *
 * 核心不变式：
 *   1. 非破坏性：压缩只落 `memoryCheckpoints` 检查点与 `watermarkNodeId`，绝不删除任何历史节点；
 *   2. 分支安全：仅当 `watermarkNodeId` 落在当前 `pathOf(session)` 上时才生效，切到旧分支互不污染；
 *   3. 置顶保护：用户手动写入的 `pinnedNotes` 在后续自动/手动压缩中强制原样保留，模型不可改写。
 */
import crypto from 'node:crypto';
import { getDb } from './host.js';
import { pathOf } from './host.js';
import { estimateTokens } from './host.js';
import type { BudgetCheckpointHint } from './types.js';
import type { MemoryCheckpoint, SessionTree, WorkingMemory } from './types.js';

export function emptyWorkingMemory(): WorkingMemory {
  return {
    goal: '',
    constraints: [],
    verifiedFacts: [],
    exclusions: [],
    openQuestions: [],
    rollingSummary: '',
    pinnedNotes: [],
  };
}

function cleanList(raw: unknown, maxItems: number, maxLen = 240): string[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of raw) {
    const s = String(item ?? '').replace(/\s+/g, ' ').trim().slice(0, maxLen);
    if (!s) continue;
    const key = s.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(s);
    if (out.length >= maxItems) break;
  }
  return out;
}

export function normalizeWorkingMemory(raw: unknown, preservePinned?: string[]): WorkingMemory {
  const obj = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  const pinned = preservePinned !== undefined
    ? cleanList(preservePinned, 24, 260)
    : cleanList(obj.pinnedNotes, 24, 260);
  return {
    goal: typeof obj.goal === 'string' ? obj.goal.replace(/\s+/g, ' ').trim().slice(0, 320) : '',
    constraints: cleanList(obj.constraints, 24, 240),
    verifiedFacts: cleanList(obj.verifiedFacts, 32, 260),
    exclusions: cleanList(obj.exclusions, 24, 240),
    openQuestions: cleanList(obj.openQuestions, 16, 220),
    rollingSummary: typeof obj.rollingSummary === 'string' ? obj.rollingSummary.trim().slice(0, 700) : '',
    pinnedNotes: pinned,
  };
}

export function hasMemoryContent(m: WorkingMemory | null | undefined): boolean {
  if (!m) return false;
  return !!(
    m.goal
    || m.rollingSummary
    || m.constraints.length
    || m.verifiedFacts.length
    || m.exclusions.length
    || m.openQuestions.length
    || m.pinnedNotes.length
  );
}

/** 将结构化工作记忆编译为确定性文本块（位置与格式稳定，利于 DeepSeek 前缀缓存命中） */
export function formatWorkingMemoryForPrompt(m: WorkingMemory, opts?: { title?: string }): string {
  if (!hasMemoryContent(m)) return '';
  const lines: string[] = [
    opts?.title || '【工作记忆与已压缩历史】以下为本次对话此前提炼的结构化状态，请严格遵守其中的硬性约束、已排除方案与置顶指令，无需重复复述：',
  ];
  if (m.pinnedNotes.length) {
    lines.push('## 置顶永久指令（最高优先级）');
    for (const x of m.pinnedNotes) lines.push(`- ${x}`);
  }
  if (m.goal) {
    lines.push(`## 当前目标\n${m.goal}`);
  }
  if (m.constraints.length) {
    lines.push('## 硬性约束与偏好');
    for (const x of m.constraints) lines.push(`- ${x}`);
  }
  if (m.verifiedFacts.length) {
    lines.push('## 已核实事实与结论');
    for (const x of m.verifiedFacts) lines.push(`- ${x}`);
  }
  if (m.exclusions.length) {
    lines.push('## 已排除方案（切勿重复推荐）');
    for (const x of m.exclusions) lines.push(`- ${x}`);
  }
  if (m.openQuestions.length) {
    lines.push('## 尚待拍板事项');
    for (const x of m.openQuestions) lines.push(`- ${x}`);
  }
  if (m.rollingSummary) {
    lines.push(`## 较早对话脉络\n${m.rollingSummary}`);
  }
  return lines.join('\n');
}

function rowToCheckpoint(row: any): MemoryCheckpoint | null {
  if (!row || typeof row.id !== 'string' || typeof row.sessionId !== 'string') return null;
  return {
    id: row.id,
    sessionId: row.sessionId,
    watermarkNodeId: typeof row.watermarkNodeId === 'string' && row.watermarkNodeId ? row.watermarkNodeId : null,
    memory: normalizeWorkingMemory(row.memory),
    trigger: (['auto', 'manual', 'rewind', 'handoff', 'edit'].includes(row.trigger) ? row.trigger : 'manual') as MemoryCheckpoint['trigger'],
    beforeTokens: Number(row.beforeTokens) || 0,
    afterTokens: Number(row.afterTokens) || 0,
    compactedCount: Number(row.compactedCount) || 0,
    createdAt: Number(row.createdAt) || 0,
    updatedAt: Number(row.updatedAt) || Number(row.createdAt) || 0,
  };
}

export function listSessionCheckpoints(sessionId: string): MemoryCheckpoint[] {
  try {
    const rows = getDb().all('memoryCheckpoints', { sessionId });
    return rows
      .map(rowToCheckpoint)
      .filter((x): x is MemoryCheckpoint => !!x)
      .sort((a, b) => (b.updatedAt - a.updatedAt) || b.id.localeCompare(a.id));
  } catch {
    return [];
  }
}

/**
 * 找出对当前分支路径生效的最新记忆检查点：
 *   1. 优先选 watermarkNodeId 落在当前路径上且位置最深的检查点；
 *   2. 否则回落到无水位线的手动工作记忆（watermarkNodeId = null）。
 */
export function activeCheckpointForPath(
  session: SessionTree | null | undefined,
  upToId?: string | null,
): MemoryCheckpoint | null {
  if (!session) return null;
  const all = listSessionCheckpoints(session.id);
  if (!all.length) return null;

  const path = pathOf(session, upToId === undefined ? session.leafId : upToId);
  const idxById = new Map<string, number>();
  path.forEach((n, idx) => idxById.set(n.id, idx));

  let bestOnPath: { cp: MemoryCheckpoint; idx: number } | null = null;
  let manualFallback: MemoryCheckpoint | null = null;

  for (const cp of all) {
    if (!cp.watermarkNodeId) {
      if (!manualFallback || cp.updatedAt > manualFallback.updatedAt) manualFallback = cp;
      continue;
    }
    const idx = idxById.get(cp.watermarkNodeId);
    if (idx === undefined) continue;
    if (
      !bestOnPath
      || idx > bestOnPath.idx
      || (idx === bestOnPath.idx && cp.updatedAt > bestOnPath.cp.updatedAt)
    ) {
      bestOnPath = { cp, idx };
    }
  }
  return bestOnPath ? bestOnPath.cp : manualFallback;
}

export function toBudgetCheckpointHint(cp: MemoryCheckpoint | null | undefined): BudgetCheckpointHint | null {
  if (!cp) return null;
  const text = formatWorkingMemoryForPrompt(cp.memory);
  const savedTokens = Math.max(0, (cp.beforeTokens || 0) - (cp.afterTokens || 0));
  return {
    watermarkNodeId: cp.watermarkNodeId,
    memoryTokens: text ? estimateTokens(text) : 0,
    compactedCount: cp.compactedCount || 0,
    savedTokens,
    createdAt: cp.createdAt || 0,
  };
}

/** 记忆更新回调（供 M3 搜索引擎同步写入索引） */
const memoryChangeHooks: Array<(cp: MemoryCheckpoint) => void> = [];
export function onMemoryChange(fn: (cp: MemoryCheckpoint) => void): void {
  memoryChangeHooks.push(fn);
}

export function saveMemoryCheckpoint(cp: MemoryCheckpoint): MemoryCheckpoint {
  const clean: MemoryCheckpoint = {
    ...cp,
    memory: normalizeWorkingMemory(cp.memory),
    updatedAt: cp.updatedAt || Date.now(),
    createdAt: cp.createdAt || Date.now(),
  };
  getDb().upsert('memoryCheckpoints', {
    id: clean.id,
    sessionId: clean.sessionId,
    watermarkNodeId: clean.watermarkNodeId,
    memory: clean.memory,
    trigger: clean.trigger,
    beforeTokens: clean.beforeTokens,
    afterTokens: clean.afterTokens,
    compactedCount: clean.compactedCount,
    createdAt: clean.createdAt,
    updatedAt: clean.updatedAt,
  });
  for (const fn of memoryChangeHooks) {
    try { fn(clean); } catch { /* 索引同步尽力而为 */ }
  }
  return clean;
}

/** 用户手动编辑工作记忆（保留现有水位线与统计；尚无检查点时建一条纯手动记录） */
export function updateManualMemory(
  session: SessionTree,
  incoming: Partial<WorkingMemory>,
): MemoryCheckpoint {
  const existing = activeCheckpointForPath(session);
  const now = Date.now();
  const base = existing ? existing.memory : emptyWorkingMemory();
  const merged = normalizeWorkingMemory({ ...base, ...incoming });
  const next: MemoryCheckpoint = existing
    ? {
        ...existing,
        memory: merged,
        updatedAt: now,
      }
    : {
        id: crypto.randomUUID(),
        sessionId: session.id,
        watermarkNodeId: null,
        memory: merged,
        trigger: 'edit',
        beforeTokens: 0,
        afterTokens: 0,
        compactedCount: 0,
        createdAt: now,
        updatedAt: now,
      };
  return saveMemoryCheckpoint(next);
}

/** 深度回退或节点截断后清理指向已删除节点的检查点 */
export function pruneDetachedCheckpoints(session: SessionTree): number {
  const liveIds = new Set(session.nodes.map((n) => n.id));
  const all = listSessionCheckpoints(session.id);
  let removed = 0;
  for (const cp of all) {
    if (cp.watermarkNodeId && !liveIds.has(cp.watermarkNodeId)) {
      getDb().delete('memoryCheckpoints', { id: cp.id });
      removed += 1;
    }
  }
  return removed;
}

export function exportAllCheckpoints(): MemoryCheckpoint[] {
  try {
    return getDb().all('memoryCheckpoints')
      .map(rowToCheckpoint)
      .filter((x): x is MemoryCheckpoint => !!x);
  } catch {
    return [];
  }
}

export function importCheckpoints(
  incoming: unknown,
  validSessionIds: Set<string>,
): { imported: number; skipped: number } {
  const list = Array.isArray(incoming) ? incoming : [];
  let imported = 0;
  let skipped = 0;
  for (const raw of list) {
    const cp = rowToCheckpoint(raw);
    if (!cp || !validSessionIds.has(cp.sessionId)) {
      skipped += 1;
      continue;
    }
    const exists = getDb().get('memoryCheckpoints', { id: cp.id });
    if (exists) {
      skipped += 1;
      continue;
    }
    saveMemoryCheckpoint(cp);
    imported += 1;
  }
  return { imported, skipped };
}
