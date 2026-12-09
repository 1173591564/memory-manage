/**
 * 跨会话用户画像与持久偏好记忆层（Retrieval v3 · 阶段 1）。
 *
 * 37,111 块真库控制变量实验确立的核心设计不变式：
 *   1. 独立小表、独立检索：绝不混入原始聊天 `searchChunks` 大池（实测混入后 74 字短卡片会被
 *      长口语问句余弦挤掉，R@5 从 83% 跌回 40%）；
 *   2. 严禁走 QA Cross-Encoder `0.20` 硬门控：开放推荐问句在 QA Reranker 下会将用户偏好卡片
 *      压死（实测放行率从 80% 跌至 13%）；改用独立 Int8 向量余弦阈值 `>= 0.50`（兼顾跨语种余弦衰减与拒答安全）；
 *   3. 写时仅喂 `role === 'user'` 发言：避开 93% 冗长助手文本，单会话提炼仅 ~255 tokens，且增量合并/覆写旧偏好；
 *   4. 置顶保护与透明可控：用户手动置顶（`pinned=true`）的画像卡片永远保送、绝不被自动提炼覆盖或删除。
 */
import crypto from 'node:crypto';
import { getConfig } from './host.js';
import { activeEmbeddingKey, decodeStoredVector, dotInt8Slab, embeddingConfigured, embedTexts, quantizeInt8 } from './embeddings.js';
import { errorMessage, isAbortError } from './errors.js';
import { getDb } from './host.js';
import { getQueryVector } from './search.js';
import { getSession, listSessionHeads, pathOf } from './host.js';
import { getBlock, getSessionActiveBlocks, markBlockSuperseded } from './block-store.js';
import { formatDateYmd, normalizeText, parseSearchQuery } from './tokenizer.js';
import { recordUsage } from './host.js';
import { extractJsonObject, isDeepSeekModel, resolveEndpointUrl, SAFE_ID_RE } from './utils.js';
import type { ProfileFactHistoryEntry, ProfileFactStatus, ProfileRecallItem, UserProfileCategory, UserProfileFact } from './types.js';

export const PROFILE_CATEGORIES: readonly UserProfileCategory[] = [
  'preference',
  'equipment',
  'habit',
  'constraint',
  'identity',
  'project',
] as const;

export const PROFILE_CATEGORY_LABELS: Record<UserProfileCategory, string> = {
  preference: '偏好',
  equipment: '设备',
  habit: '习惯',
  constraint: '约束',
  identity: '身份',
  project: '项目',
};

const MAX_PROFILE_FACTS = 200;
const MAX_ARCHIVED_FACTS = 100;
const MAX_FACT_CHARS = 240;
const PROFILE_VEC_THRESHOLD = 0.50;
const EXTRACT_TIMEOUT_MS = 22_000;
const CORE_DIGEST_META_KEY = 'profile_core_digest';
const CORE_DIGEST_MAX_CHARS = 260;
const CORE_DIGEST_TIMEOUT_MS = 12_000;

interface StoredProfileRow {
  id: string;
  category: string;
  fact: string;
  sourceSessionId: string | null;
  sourceBlockId?: string | null;
  pinned: boolean | number | null;
  confidence: number | null;
  status?: string | null;
  supersededBy?: string | null;
  historyJson?: unknown;
  utilityBias?: number | null;
  utilityCount?: number | null;
  helpfulCount?: number | null;
  lastHelpfulAt?: number | null;
  vecModel: string | null;
  vecDim: number | null;
  vecCodec: string | null;
  vecScale: number | null;
  vec: Uint8Array | null;
  createdAt: number;
  updatedAt: number;
}

const MAX_HISTORY_ENTRIES = 3;

function normalizeFactStatus(raw: unknown): ProfileFactStatus {
  const s = String(raw || '').trim().toLowerCase();
  if (s === 'superseded' || s === 'forgotten') return s;
  return 'active';
}

function parseFactHistory(raw: unknown): ProfileFactHistoryEntry[] {
  let list: unknown = raw;
  if (typeof raw === 'string' && raw.trim()) {
    try { list = JSON.parse(raw); } catch { list = []; }
  }
  if (!Array.isArray(list)) return [];
  const out: ProfileFactHistoryEntry[] = [];
  const seen = new Set<string>();
  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as Record<string, unknown>;
    const fact = cleanFactText(rec.fact);
    if (fact.length < 2) continue;
    const key = fact.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({
      fact,
      at: typeof rec.at === 'string' ? rec.at.trim().slice(0, 16) : '',
      sourceBlockId: typeof rec.sourceBlockId === 'string' && rec.sourceBlockId.trim() ? rec.sourceBlockId.trim() : null,
    });
  }
  return out.slice(-MAX_HISTORY_ENTRIES);
}

function appendFactHistory(
  prevHistory: ProfileFactHistoryEntry[],
  entry: ProfileFactHistoryEntry,
): ProfileFactHistoryEntry[] {
  const fact = cleanFactText(entry.fact);
  if (fact.length < 2) return prevHistory.slice(-MAX_HISTORY_ENTRIES);
  const key = fact.toLowerCase();
  const filtered = prevHistory.filter((h) => h.fact.toLowerCase() !== key);
  filtered.push({
    fact,
    at: entry.at || '',
    sourceBlockId: entry.sourceBlockId || null,
  });
  return filtered.slice(-MAX_HISTORY_ENTRIES);
}

export function normalizeProfileCategory(raw: unknown): UserProfileCategory {
  const s = String(raw || '').trim().toLowerCase();
  if ((PROFILE_CATEGORIES as readonly string[]).includes(s)) return s as UserProfileCategory;
  return 'preference';
}

function rowToFact(r: StoredProfileRow): UserProfileFact {
  const history = parseFactHistory(r.historyJson);
  return {
    id: r.id,
    category: normalizeProfileCategory(r.category),
    fact: String(r.fact || '').trim(),
    sourceSessionId: r.sourceSessionId || null,
    sourceBlockId: r.sourceBlockId || null,
    pinned: r.pinned === true || r.pinned === 1,
    confidence: Number(r.confidence ?? 0.85) || 0.85,
    status: normalizeFactStatus(r.status),
    supersededBy: typeof r.supersededBy === 'string' && r.supersededBy.trim() ? r.supersededBy.trim() : null,
    ...(history.length ? { history } : {}),
    utilityBias: typeof r.utilityBias === 'number' && Number.isFinite(r.utilityBias) ? r.utilityBias : 0,
    utilityCount: typeof r.utilityCount === 'number' && Number.isFinite(r.utilityCount) ? Math.max(0, Math.floor(r.utilityCount)) : 0,
    helpfulCount: typeof r.helpfulCount === 'number' && Number.isFinite(r.helpfulCount) ? Math.max(0, Math.floor(r.helpfulCount)) : 0,
    lastHelpfulAt: typeof r.lastHelpfulAt === 'number' && Number.isFinite(r.lastHelpfulAt) && r.lastHelpfulAt > 0 ? r.lastHelpfulAt : null,
    createdAt: Number(r.createdAt || 0) || Date.now(),
    updatedAt: Number(r.updatedAt || r.createdAt || 0) || Date.now(),
  };
}

function cleanFactText(raw: unknown): string {
  return String(raw ?? '').replace(/\s+/g, ' ').trim().slice(0, MAX_FACT_CHARS);
}

/** 列出用户画像卡片（默认仅返回 active，传 includeSuperseded=true 包含历史版本；置顶优先，其次按最近更新时间降序） */
export function listProfileFacts(opts?: { includeSuperseded?: boolean }): UserProfileFact[] {
  const db = getDb();
  const rows = (db.all('userProfileFacts') as StoredProfileRow[]) || [];
  const includeSup = opts?.includeSuperseded === true;
  return rows
    .filter((r) => {
      if (!r || typeof r.id !== 'string' || !String(r.fact || '').trim()) return false;
      if (!includeSup && normalizeFactStatus(r.status) !== 'active') return false;
      return true;
    })
    .map(rowToFact)
    .sort((a, b) => (Number(b.pinned) - Number(a.pinned)) || (b.updatedAt - a.updatedAt));
}

/** 将一批画像卡片补齐当前 Embedding 模型的 Int8 向量（仅嵌入缺失或模型过期的行） */
export async function syncProfileFactVectors(factIds?: string[]): Promise<number> {
  if (!embeddingConfigured()) return 0;
  const modelKey = activeEmbeddingKey();
  if (!modelKey) return 0;
  const db = getDb();
  const rows = (db.all('userProfileFacts') as StoredProfileRow[]) || [];
  const idSet = factIds?.length ? new Set(factIds) : null;
  const pending = rows.filter((r) => {
    if (!r || !r.fact) return false;
    if (idSet && !idSet.has(r.id)) return false;
    return r.vecModel !== modelKey || !r.vec;
  });
  if (!pending.length) return 0;

  let embedded = 0;
  const batchSize = 32;
  for (let i = 0; i < pending.length; i += batchSize) {
    const slice = pending.slice(i, i + batchSize);
    try {
      const inputs = slice.map((r) => {
        const label = PROFILE_CATEGORY_LABELS[normalizeProfileCategory(r.category)] || '偏好';
        return `[${label}] ${r.fact}`;
      });
      const res = await embedTexts(inputs);
      db.transaction(() => {
        for (let k = 0; k < slice.length; k += 1) {
          const q = quantizeInt8(res.vectors[k]);
          db.update('userProfileFacts', { id: slice[k].id }, {
            vecModel: modelKey,
            vecDim: res.dim,
            vecCodec: 'i8',
            vecScale: q.scale,
            vec: q.bytes,
          });
        }
      });
      embedded += slice.length;
    } catch (err) {
      console.warn('[user-profile] 向量化画像卡片失败（降级为词法匹配）：', errorMessage(err));
      break;
    }
  }
  return embedded;
}

/** 计算单条活跃画像卡片的长期保留分（综合时效衰减、置信度、在线效用偏置与基础类别耐久先验） */
export function computeFactRetentionScore(r: Partial<StoredProfileRow>, nowMs = Date.now()): number {
  const dayMs = 86_400_000;
  const lastTouched = Math.max(
    Number(r.updatedAt || 0),
    Number(r.lastHelpfulAt || 0),
    Number(r.createdAt || 0),
  );
  const ageDays = lastTouched > 0 ? Math.max(0, (nowMs - lastTouched) / dayMs) : 180;
  const recency = Math.exp(-ageDays / 130);
  const rawU = typeof r.utilityBias === 'number' && Number.isFinite(r.utilityBias) ? r.utilityBias : 0;
  const utility = Math.max(-1, Math.min(1, rawU));
  const helpfulBoost = Math.log1p(Math.max(0, Number(r.helpfulCount || 0))) * 0.25;
  const cat = normalizeProfileCategory(r.category);
  const catBonus = (cat === 'identity' || cat === 'constraint') ? 0.35 : (cat === 'equipment' ? 0.15 : 0);
  const rawConf = typeof r.confidence === 'number' && Number.isFinite(r.confidence) ? r.confidence : 0.85;
  const conf = Math.max(0.1, Math.min(1, rawConf));
  return Number((recency * 0.45 + conf * 0.25 + utility * 0.50 + helpfulBoost + catBonus).toFixed(6));
}

/** 保持画像小表紧凑：仅活跃卡片计入 200 上限并按智能保留分软淘汰为 forgotten；归档行另行封顶清理 */
export function pruneExcessProfileFacts(maxActive = MAX_PROFILE_FACTS, maxArchived = MAX_ARCHIVED_FACTS): { forgotten: number; purgedArchived: number } {
  const db = getDb();
  const rows = (db.all('userProfileFacts') as StoredProfileRow[]) || [];
  const activeRows = rows.filter((r) => normalizeFactStatus(r.status) === 'active');
  const archivedRows = rows.filter((r) => normalizeFactStatus(r.status) !== 'active');
  const now = Date.now();
  let forgotten = 0;

  if (activeRows.length > maxActive) {
    const evictable = activeRows
      .filter((r) => r.pinned !== true && r.pinned !== 1)
      .sort((a, b) => (computeFactRetentionScore(a, now) - computeFactRetentionScore(b, now)) || (Number(a.updatedAt || 0) - Number(b.updatedAt || 0)));
    const needDrop = activeRows.length - maxActive;
    for (let i = 0; i < Math.min(needDrop, evictable.length); i += 1) {
      db.update('userProfileFacts', { id: evictable[i].id }, {
        status: 'forgotten',
        updatedAt: now,
      });
      archivedRows.push({ ...evictable[i], status: 'forgotten', updatedAt: now });
      forgotten += 1;
    }
  }

  let purgedArchived = 0;
  if (archivedRows.length > maxArchived) {
    archivedRows.sort((a, b) => Number(a.updatedAt || 0) - Number(b.updatedAt || 0));
    const needPurge = archivedRows.length - maxArchived;
    for (let i = 0; i < Math.min(needPurge, archivedRows.length); i += 1) {
      db.delete('userProfileFacts', { id: archivedRows[i].id });
      purgedArchived += 1;
    }
  }
  return { forgotten, purgedArchived };
}

export async function upsertProfileFact(input: {
  id?: string;
  category?: UserProfileCategory | string;
  fact: string;
  sourceSessionId?: string | null;
  sourceBlockId?: string | null;
  pinned?: boolean;
  confidence?: number;
  syncVector?: boolean;
}): Promise<UserProfileFact> {
  const fact = cleanFactText(input.fact);
  if (fact.length < 2) {
    throw Object.assign(new Error('画像内容至少需要 2 个字符'), { status: 400, isUserError: true });
  }
  const category = normalizeProfileCategory(input.category);
  const db = getDb();
  const now = Date.now();
  const normNew = normalizeText(fact);

  // 去重：按 ID 或大小写无关精确文本合并，防止反复提取产生重复卡片
  const all = (db.all('userProfileFacts') as StoredProfileRow[]) || [];
  const existing = (input.id ? all.find((r) => r.id === input.id) : null)
    || all.find((r) => normalizeText(r.fact) === normNew)
    || null;

  const id = existing ? existing.id : (input.id || `pf-${crypto.randomBytes(6).toString('hex')}`);
  const textChanged = !existing || existing.fact !== fact || existing.category !== category;
  const nextPinned = input.pinned !== undefined
    ? !!input.pinned
    : (existing ? (existing.pinned === true || existing.pinned === 1) : false);
  const nextConf = typeof input.confidence === 'number' && Number.isFinite(input.confidence)
    ? Math.max(0.1, Math.min(1, input.confidence))
    : (existing ? Number(existing.confidence ?? 0.85) : 0.9);

  const existingHistory = existing ? parseFactHistory(existing.historyJson) : [];
  db.upsert('userProfileFacts', {
    id,
    category,
    fact,
    sourceSessionId: input.sourceSessionId !== undefined ? (input.sourceSessionId || null) : (existing?.sourceSessionId || null),
    sourceBlockId: input.sourceBlockId !== undefined ? (input.sourceBlockId || null) : (existing?.sourceBlockId || null),
    pinned: nextPinned,
    confidence: nextConf,
    status: 'active',
    supersededBy: null,
    historyJson: existingHistory.length ? existingHistory : null,
    utilityBias: typeof existing?.utilityBias === 'number' && Number.isFinite(existing.utilityBias) ? existing.utilityBias : 0,
    utilityCount: typeof existing?.utilityCount === 'number' && Number.isFinite(existing.utilityCount) ? existing.utilityCount : 0,
    helpfulCount: typeof existing?.helpfulCount === 'number' && Number.isFinite(existing.helpfulCount) ? existing.helpfulCount : 0,
    lastHelpfulAt: typeof existing?.lastHelpfulAt === 'number' && existing.lastHelpfulAt > 0 ? existing.lastHelpfulAt : null,
    vecModel: textChanged ? null : (existing?.vecModel || null),
    vecDim: textChanged ? null : (existing?.vecDim ?? null),
    vecCodec: textChanged ? null : (existing?.vecCodec || null),
    vecScale: textChanged ? null : (existing?.vecScale ?? null),
    vec: textChanged ? null : (existing?.vec || null),
    createdAt: existing ? Number(existing.createdAt || now) : now,
    updatedAt: now,
  });

  pruneExcessProfileFacts();

  if (textChanged && embeddingConfigured()) {
    if (input.syncVector) {
      await syncProfileFactVectors([id]);
    } else {
      void syncProfileFactVectors([id]);
    }
  }

  const saved = db.get('userProfileFacts', { id }) as StoredProfileRow | null;
  return saved ? rowToFact(saved) : {
    id,
    category,
    fact,
    sourceSessionId: input.sourceSessionId || null,
    sourceBlockId: input.sourceBlockId || null,
    pinned: nextPinned,
    confidence: nextConf,
    createdAt: now,
    updatedAt: now,
  };
}

export async function updateProfileFact(
  id: string,
  patch: {
    fact?: string;
    category?: UserProfileCategory | string;
    pinned?: boolean;
    sourceSessionId?: string | null;
    sourceBlockId?: string | null;
    recordHistory?: boolean;
    syncVector?: boolean;
  },
): Promise<UserProfileFact | null> {
  const db = getDb();
  const existing = db.get('userProfileFacts', { id }) as StoredProfileRow | null;
  if (!existing) return null;
  const nextFact = patch.fact !== undefined ? cleanFactText(patch.fact) : existing.fact;
  if (nextFact.length < 2) {
    throw Object.assign(new Error('画像内容至少需要 2 个字符'), { status: 400, isUserError: true });
  }
  const nextCat = patch.category !== undefined ? normalizeProfileCategory(patch.category) : normalizeProfileCategory(existing.category);
  const nextPinned = patch.pinned !== undefined ? !!patch.pinned : (existing.pinned === true || existing.pinned === 1);
  const factChanged = nextFact !== existing.fact;
  const textChanged = factChanged || nextCat !== normalizeProfileCategory(existing.category);

  let nextHistory = parseFactHistory(existing.historyJson);
  if (patch.recordHistory && factChanged && cleanFactText(existing.fact).length >= 2) {
    nextHistory = appendFactHistory(nextHistory, {
      fact: existing.fact,
      at: formatDateYmd(Number(existing.updatedAt || existing.createdAt || 0)) || '',
      sourceBlockId: existing.sourceBlockId || null,
    });
  }
  const nextSourceBlockId = patch.sourceBlockId !== undefined ? (patch.sourceBlockId || null) : (existing.sourceBlockId || null);

  db.update('userProfileFacts', { id }, {
    fact: nextFact,
    category: nextCat,
    pinned: nextPinned,
    status: 'active',
    supersededBy: null,
    historyJson: nextHistory.length ? nextHistory : null,
    ...(patch.sourceSessionId !== undefined ? { sourceSessionId: patch.sourceSessionId || null } : {}),
    ...(patch.sourceBlockId !== undefined ? { sourceBlockId: nextSourceBlockId } : {}),
    ...(textChanged ? { vecModel: null, vecDim: null, vecCodec: null, vecScale: null, vec: null } : {}),
    updatedAt: Date.now(),
  });

  if (patch.recordHistory && existing.sourceBlockId && nextSourceBlockId && existing.sourceBlockId !== nextSourceBlockId) {
    markBlockSuperseded(existing.sourceBlockId, nextSourceBlockId);
  }

  if (textChanged && embeddingConfigured()) {
    if (patch.syncVector) await syncProfileFactVectors([id]);
    else void syncProfileFactVectors([id]);
  }
  const updated = db.get('userProfileFacts', { id }) as StoredProfileRow | null;
  return updated ? rowToFact(updated) : null;
}

/** 将某条旧画像软标记为已失活/被取代（保留版本轨迹并联动给对应旧 L2 Block 打上失活标记） */
export function supersedeProfileFact(
  id: string,
  opts?: { supersededByFactId?: string | null; newBlockId?: string | null; status?: 'superseded' | 'forgotten' },
): boolean {
  const db = getDb();
  const existing = db.get('userProfileFacts', { id }) as StoredProfileRow | null;
  if (!existing) return false;
  if (existing.pinned === true || existing.pinned === 1) return false;
  if (normalizeFactStatus(existing.status) !== 'active') return false;
  const nextStatus: ProfileFactStatus = opts?.status === 'forgotten' ? 'forgotten' : 'superseded';
  db.update('userProfileFacts', { id }, {
    status: nextStatus,
    supersededBy: opts?.supersededByFactId || null,
    updatedAt: Date.now(),
  });
  if (existing.sourceBlockId && opts?.newBlockId && existing.sourceBlockId !== opts.newBlockId) {
    markBlockSuperseded(existing.sourceBlockId, opts.newBlockId);
  }
  syncCoreDigestAfterMutation();
  return true;
}

export function updateProfileFactUtility(
  id: string,
  patch: {
    utilityBias: number;
    utilityCount: number;
    helpfulCount?: number;
    lastHelpfulAt?: number | null;
  },
): boolean {
  const db = getDb();
  const existing = db.get('userProfileFacts', { id }) as StoredProfileRow | null;
  if (!existing) return false;
  const clampedBias = Math.max(-1, Math.min(1, Number(patch.utilityBias) || 0));
  const nextCount = Math.max(0, Math.floor(Number(patch.utilityCount) || 0));
  const nextHelpful = patch.helpfulCount !== undefined
    ? Math.max(0, Math.floor(Number(patch.helpfulCount) || 0))
    : Math.max(0, Math.floor(Number(existing.helpfulCount || 0)));
  db.update('userProfileFacts', { id }, {
    utilityBias: Number(clampedBias.toFixed(4)),
    utilityCount: nextCount,
    helpfulCount: nextHelpful,
    ...(patch.lastHelpfulAt !== undefined ? { lastHelpfulAt: patch.lastHelpfulAt } : {}),
  });
  return true;
}

export function deleteProfileFact(id: string): boolean {
  const db = getDb();
  const existing = db.get('userProfileFacts', { id });
  if (!existing) return false;
  db.delete('userProfileFacts', { id });
  syncCoreDigestAfterMutation();
  return true;
}

export interface CoreProfileDigest {
  text: string;
  updatedAt: number;
  factHash: string;
  factCount: number;
  sessionIds: string[];
}

function computeActiveFactsHash(facts: UserProfileFact[]): string {
  const payload = [...facts]
    .sort((a, b) => a.id.localeCompare(b.id))
    .map((f) => `${f.id}:${f.category}:${f.pinned ? 1 : 0}:${f.fact}`)
    .join('\n');
  return crypto.createHash('sha256').update(payload).digest('hex').slice(0, 16);
}

function collectDigestSessionIds(facts: UserProfileFact[]): string[] {
  const sids = new Set<string>();
  for (const f of facts) {
    if (!f.pinned && f.sourceSessionId) sids.add(f.sourceSessionId);
  }
  return [...sids];
}

/** 零 LLM 确定性兜底：按 pinned -> identity -> constraint -> preference -> habit -> project 拼接 ≤maxChars 字底色卡 */
export function buildDeterministicCoreDigest(facts: UserProfileFact[], maxChars = 200): string {
  if (facts.length < 2) return '';
  const priority: Record<UserProfileCategory, number> = {
    identity: 0,
    constraint: 1,
    preference: 2,
    habit: 3,
    project: 4,
    equipment: 5,
  };
  const ordered = [...facts].sort((a, b) => {
    const pinDiff = Number(b.pinned) - Number(a.pinned);
    if (pinDiff) return pinDiff;
    const catDiff = (priority[a.category] ?? 9) - (priority[b.category] ?? 9);
    if (catDiff) return catDiff;
    return b.updatedAt - a.updatedAt;
  });
  const parts: string[] = [];
  let used = 0;
  for (const f of ordered) {
    const clean = String(f.fact || '').replace(/\s+/g, ' ').trim();
    if (!clean) continue;
    const sep = parts.length ? '; ' : '';
    if (used + sep.length + clean.length > maxChars) {
      if (!parts.length) {
        parts.push(`${clean.slice(0, Math.max(20, maxChars - 1))}…`);
      }
      break;
    }
    parts.push(clean);
    used += sep.length + clean.length;
  }
  return parts.join('; ').slice(0, maxChars);
}

function writeCoreDigestMeta(digest: CoreProfileDigest | null): void {
  const db = getDb();
  if (!digest || !digest.text.trim()) {
    try { db.delete('meta', { key: CORE_DIGEST_META_KEY }); } catch { /* ignore */ }
    return;
  }
  db.upsert('meta', {
    key: CORE_DIGEST_META_KEY,
    value: JSON.stringify(digest),
  });
}

function syncCoreDigestAfterMutation(): void {
  try {
    const active = listProfileFacts();
    if (active.length < 2) {
      writeCoreDigestMeta(null);
      return;
    }
    const existing = readRawCoreDigestMeta();
    if (!existing) return;
    const nextHash = computeActiveFactsHash(active);
    if (existing.factHash !== nextHash) {
      const text = buildDeterministicCoreDigest(active, 200);
      writeCoreDigestMeta(text ? {
        text,
        updatedAt: Date.now(),
        factHash: nextHash,
        factCount: active.length,
        sessionIds: collectDigestSessionIds(active),
      } : null);
    }
  } catch { /* best-effort */ }
}

function readRawCoreDigestMeta(): CoreProfileDigest | null {
  try {
    const row = getDb().get('meta', { key: CORE_DIGEST_META_KEY }) as { value?: string } | null;
    if (!row || typeof row.value !== 'string' || !row.value.trim()) return null;
    const parsed = JSON.parse(row.value) as Partial<CoreProfileDigest>;
    const text = typeof parsed.text === 'string' ? parsed.text.replace(/\s+/g, ' ').trim().slice(0, CORE_DIGEST_MAX_CHARS) : '';
    if (!text) return null;
    return {
      text,
      updatedAt: Number(parsed.updatedAt || 0) || 0,
      factHash: typeof parsed.factHash === 'string' ? parsed.factHash : '',
      factCount: Number(parsed.factCount || 0) || 0,
      sessionIds: Array.isArray(parsed.sessionIds) ? parsed.sessionIds.map((s) => String(s || '')).filter(Boolean) : [],
    };
  } catch {
    return null;
  }
}

/** 读取常驻极简核心底色卡（严格遵守 allowedSessionIds 作用域隔离，防跨作用域泄露） */
export function getCoreProfileDigest(opts?: { allowedSessionIds?: ReadonlySet<string> | null }): CoreProfileDigest | null {
  const allowed = opts?.allowedSessionIds ?? null;
  if (allowed && allowed.size === 0) return null;
  const digest = readRawCoreDigestMeta();
  if (!digest) return null;
  if (allowed) {
    for (const sid of digest.sessionIds) {
      if (!allowed.has(sid)) return null;
    }
  }
  return digest;
}

export function formatCoreProfileDigestForPrompt(digest: CoreProfileDigest | null): string {
  if (!digest || !digest.text.trim()) return '';
  return `【用户核心底色（常驻）】${digest.text.trim()}`;
}

const CORE_DIGEST_SYSTEM_PROMPT = `Compress the user's long-term profile facts into ONE ultra-dense core persona digest (STRICTLY <= 210 characters).
Rules:
1. Cover only enduring identity, core values/personality traits, key hard constraints/dislikes, communication style, and overarching current priorities.
2. Strictly match the primary language of the profile facts (English facts -> English digest; Chinese facts -> Chinese digest).
3. Output plain single-paragraph text ONLY — no bullet points, no markdown, no preamble, no quotes. Finish every sentence cleanly under 210 characters.`;

/** 写时异步/同步刷新全局常驻核心底色卡（事实未变零开销；无 API Key 时自动走零 LLM 确定性聚合） */
export async function refreshCoreProfileDigest(opts?: {
  force?: boolean;
  signal?: AbortSignal;
}): Promise<CoreProfileDigest | null> {
  const active = listProfileFacts();
  if (active.length < 2) {
    writeCoreDigestMeta(null);
    return null;
  }
  const factHash = computeActiveFactsHash(active);
  const existing = readRawCoreDigestMeta();
  if (!opts?.force && existing && existing.factHash === factHash) {
    return existing;
  }

  const sessionIds = collectDigestSessionIds(active);
  const cfg = getConfig();
  let digestText = '';

  if (cfg.apiKey) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), CORE_DIGEST_TIMEOUT_MS);
    const onAbort = () => ctl.abort();
    opts?.signal?.addEventListener('abort', onAbort, { once: true });
    if (opts?.signal?.aborted) ctl.abort();

    try {
      const priority: Record<UserProfileCategory, number> = {
        identity: 0,
        constraint: 1,
        preference: 2,
        habit: 3,
        project: 4,
        equipment: 5,
      };
      const topFacts = [...active]
        .sort((a, b) => (Number(b.pinned) - Number(a.pinned)) || ((priority[a.category] ?? 9) - (priority[b.category] ?? 9)) || (b.updatedAt - a.updatedAt))
        .slice(0, 60);
      const factList = topFacts.map((f) => `- [${f.category}] ${f.fact}`).join('\n');
      const model = profileExtractModel();
      const endpoint = resolveEndpointUrl(String(cfg.baseUrl || 'https://api.deepseek.com'), 'chat/completions', /\/chat\/completions$/i);
      const reqBody: Record<string, unknown> = {
        model,
        stream: false,
        temperature: 0,
        max_tokens: 260,
        messages: [
          { role: 'system', content: CORE_DIGEST_SYSTEM_PROMPT },
          { role: 'user', content: `Active profile facts (${active.length} total):\n${factList}` },
        ],
      };
      if (isDeepSeekModel(model)) reqBody.thinking = { type: 'disabled' };
      const res = await fetch(endpoint, {
        method: 'POST',
        signal: ctl.signal,
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${cfg.apiKey}`,
        },
        body: JSON.stringify(reqBody),
      });
      if (res.ok) {
        const json = (await res.json()) as {
          choices?: Array<{ message?: { content?: string } }>;
          usage?: unknown;
        };
        if (json.usage) {
          recordUsage({
            sessionId: null,
            source: 'profile',
            model,
            usage: json.usage,
          });
        }
        const rawOut = String(json.choices?.[0]?.message?.content || '')
          .replace(/^["'`\s]+|["'`\s]+$/g, '')
          .replace(/\s+/g, ' ')
          .trim();
        if (rawOut.length >= 12) {
          digestText = rawOut.length > CORE_DIGEST_MAX_CHARS
            ? `${rawOut.slice(0, CORE_DIGEST_MAX_CHARS - 1)}…`
            : rawOut;
        }
      }
    } catch {
      // Fall back cleanly to deterministic digest below
    } finally {
      clearTimeout(timer);
      opts?.signal?.removeEventListener('abort', onAbort);
    }
  }

  if (!digestText) {
    digestText = buildDeterministicCoreDigest(active, 200);
  }
  if (!digestText) {
    writeCoreDigestMeta(null);
    return null;
  }

  const next: CoreProfileDigest = {
    text: digestText,
    updatedAt: Date.now(),
    factHash,
    factCount: active.length,
    sessionIds,
  };
  writeCoreDigestMeta(next);
  return next;
}

/** 将命中的画像卡片格式化为稳定的独立提示块（带紧凑演进链，避免覆写丢失前序立场） */
export function formatProfileFactsForPrompt(items: ProfileRecallItem[], maxChars = 2200): string {
  if (!items.length) return '';
  const header = '【用户长期画像与偏好】以下是用户跨会话沉淀的长期设备、偏好、习惯与硬性约束（含历史演变轨迹；若与当前对话的最新要求冲突，一律以当前对话为准）：';
  const lines = [header];
  let used = header.length;
  for (const it of items) {
    const label = PROFILE_CATEGORY_LABELS[it.category] || '偏好';
    const pinTag = it.pinned ? '★' : '';
    let histSuffix = '';
    if (Array.isArray(it.history) && it.history.length) {
      const trail = it.history
        .slice(-2)
        .map((h) => `${h.at ? `[${h.at}] ` : ''}${h.fact.slice(0, 90)}`)
        .join(' → ');
      if (trail) histSuffix = `（演变前曾为: ${trail}）`;
    }
    const line = `\n- [${pinTag}${label}] ${it.fact}${histSuffix}`;
    if (used + line.length > maxChars && lines.length > 1) break;
    lines.push(line);
    used += line.length;
  }
  return lines.length > 1 ? lines.join('') : '';
}

/**
 * L1 画像指针 → L2 原始用户发言下钻（HORMA 风格无损补全）：
 * 当用户画像卡片命中高相关偏好/设备/习惯时，顺着 sourceSessionId 指针懒加载对应会话的
 * 精简 role='user' 原话，避免 40 字压缩摘要或跨语种翻译丢失专有名词与限定语境。
 */
export function buildProfileSourceGroundings(
  items: ProfileRecallItem[],
  opts?: {
    excludeSessionIds?: ReadonlySet<string> | null;
    maxSessions?: number;
    maxPerSessionChars?: number;
    maxTotalChars?: number;
  },
): string {
  if (!items.length) return '';
  const exclude = opts?.excludeSessionIds || null;
  const maxSessions = Math.max(1, Math.min(8, opts?.maxSessions ?? 4));
  const maxPerSession = Math.max(240, Math.min(2800, opts?.maxPerSessionChars ?? 1800));
  const maxTotal = Math.max(400, Math.min(9000, opts?.maxTotalChars ?? 5600));

  // 按命中分降序去重 sourceSessionId，并收集精确 sourceBlockId 指针（仅扩展非置顶动态命中卡）
  const orderedSids: Array<{ sid: string; facts: string[]; priorityUserNodeIds: Set<string> }> = [];
  const bySid = new Map<string, { sid: string; facts: string[]; priorityUserNodeIds: Set<string> }>();
  for (const it of items) {
    if (it.pinned) continue;
    const sid = String(it.sourceSessionId || '').trim();
    if (!sid || (exclude && exclude.has(sid))) continue;
    let entry = bySid.get(sid);
    if (!entry) {
      if (orderedSids.length >= maxSessions) continue;
      entry = { sid, facts: [], priorityUserNodeIds: new Set<string>() };
      bySid.set(sid, entry);
      orderedSids.push(entry);
    }
    if (it.fact) entry.facts.push(it.fact);
    if (it.sourceBlockId) {
      const blk = getBlock(it.sourceBlockId);
      if (blk && blk.userNodeId) entry.priorityUserNodeIds.add(blk.userNodeId);
    }
  }
  if (!orderedSids.length) return '';

  const header = '【画像关联历史原话】以下是上述命中的长期画像卡片对应的原始用户发言片段（保留完整品牌/型号/语言/项目细节，便于给出精准个性化建议）：';
  const sections: string[] = [header];
  let budget = maxTotal - header.length;

  for (let si = 0; si < orderedSids.length; si += 1) {
    if (budget < 120) break;
    const { sid, facts, priorityUserNodeIds } = orderedSids[si];
    const sess = getSession(sid);
    if (!sess) continue;
    const userNodes = pathOf(sess).filter((n) => n.role === 'user' && String(n.content || '').trim());
    if (!userNodes.length) continue;

    const dateTag = formatDateYmd(userNodes[0]?.createdAt || sess.updatedAt);
    const secHead = `\n[画像溯源${si + 1} · ${dateTag ? `[${dateTag}] ` : ''}《${sess.title || '新对话'}》]\n`;
    const room = Math.min(maxPerSession, budget - secHead.length);
    if (room < 80) break;

    const factTerms = new Set<string>();
    for (const f of facts) {
      for (const t of parseSearchQuery(f).bm25Terms) {
        if (t.length >= 2) factTerms.add(t);
      }
    }

    const formatted = userNodes.map((n, idx) => {
      const txt = String(n.content || '').replace(/\s+/g, ' ').trim();
      const norm = normalizeText(txt);
      let hits = priorityUserNodeIds.has(n.id) ? 100 : 0;
      for (const t of factTerms) if (norm.includes(t)) hits += 1;
      return { idx, txt, hits };
    });

    const totalLen = formatted.reduce((s, x) => s + x.txt.length + 8, 0);
    let body = '';
    if (totalLen <= room) {
      body = formatted.map((x) => `[#${x.idx + 1}] ${x.txt}`).join('\n');
    } else {
      // 超预算时优先保留命中画像关键词的轮次及首轮，再按原对话顺序输出
      const ranked = [...formatted].sort((a, b) => (b.hits - a.hits) || (a.idx - b.idx));
      const chosen: Array<{ idx: number; line: string }> = [];
      let used = 0;
      const perTurnCap = Math.max(180, Math.floor(room / Math.min(formatted.length, 6)));
      for (const x of ranked) {
        const clipped = x.txt.length > perTurnCap ? `${x.txt.slice(0, perTurnCap - 1)}…` : x.txt;
        const line = `[#${x.idx + 1}] ${clipped}`;
        if (used + line.length + 1 > room && chosen.length > 0) continue;
        chosen.push({ idx: x.idx, line });
        used += line.length + 1;
        if (used >= room - 40) break;
      }
      chosen.sort((a, b) => a.idx - b.idx);
      body = chosen.map((c) => c.line).join('\n').slice(0, room);
    }

    if (!body) continue;
    sections.push(secHead + body);
    budget -= secHead.length + body.length;
  }

  return sections.length > 1 ? sections.join('') : '';
}

/**
 * 独立检索用户长期画像（绝不混入原始聊天池，绝不过 QA Reranker 0.20 门控）：
 *   1. 置顶卡片无条件保送（最多 6 条）；
 *   2. 已配 Embedding 时：复用 `getQueryVector(query)` 零额外 API 开销做 Int8 点积扫描，卡 `sim >= 0.50`；
 *   3. 零配置时：用实词覆盖率（>= 0.35 或命中 ≥2 实词）匹配，零误报污染。
 */
export async function matchProfileFacts(
  query: string,
  opts?: { limit?: number; minSim?: number; includePinned?: boolean; allowedSessionIds?: ReadonlySet<string> | null },
): Promise<{ items: ProfileRecallItem[]; promptBlock: string }> {
  const db = getDb();
  const allowedSessions = opts?.allowedSessionIds ?? null;
  const rows = ((db.all('userProfileFacts') as StoredProfileRow[]) || []).filter((r) => {
    if (!r || !r.fact) return false;
    if (normalizeFactStatus(r.status) !== 'active') return false;
    if (allowedSessions && !(r.pinned === true || r.pinned === 1)) {
      return !!r.sourceSessionId && allowedSessions.has(r.sourceSessionId);
    }
    return true;
  });
  if (!rows.length) return { items: [], promptBlock: '' };

  const limit = Math.max(1, Math.min(10, opts?.limit ?? 5));
  const minSim = opts?.minSim ?? PROFILE_VEC_THRESHOLD;
  const includePinned = opts?.includePinned !== false;

  const picked: ProfileRecallItem[] = [];
  const pickedIds = new Set<string>();

  if (includePinned) {
    const pinnedRows = rows
      .filter((r) => r.pinned === true || r.pinned === 1)
      .sort((a, b) => Number(b.updatedAt || 0) - Number(a.updatedAt || 0))
      .slice(0, 6);
    for (const r of pinnedRows) {
      pickedIds.add(r.id);
      picked.push({
        id: r.id,
        category: normalizeProfileCategory(r.category),
        fact: r.fact,
        sourceSessionId: r.sourceSessionId || null,
        sourceBlockId: r.sourceBlockId || null,
        pinned: true,
        score: 1,
        status: 'active',
        history: parseFactHistory(r.historyJson),
      });
    }
  }

  const q = String(query || '').trim();
  const candidates = rows.filter((r) => !pickedIds.has(r.id));
  if (q.length >= 2 && candidates.length) {
    const parsed = parseSearchQuery(q);
    const modelKey = activeEmbeddingKey();
    const hasEmbed = !!modelKey && embeddingConfigured();

    if (hasEmbed) {
      // 若有尚未向量化的画像小表行（通常仅几条），先同步补齐
      if (candidates.some((r) => r.vecModel !== modelKey || !r.vec)) {
        await syncProfileFactVectors(candidates.filter((r) => r.vecModel !== modelKey || !r.vec).map((r) => r.id));
      }
      const freshRows = ((db.all('userProfileFacts') as StoredProfileRow[]) || []).filter((r) => {
        if (!r || !r.fact || pickedIds.has(r.id)) return false;
        if (normalizeFactStatus(r.status) !== 'active') return false;
        if (allowedSessions && !(r.pinned === true || r.pinned === 1)) {
          return !!r.sourceSessionId && allowedSessions.has(r.sourceSessionId);
        }
        return true;
      });
      const qVec = await getQueryVector(q);
      if (qVec) {
        const qQ = quantizeInt8(qVec);
        const dim = qQ.i8.length;
        const scored: Array<{ row: StoredProfileRow; score: number }> = [];
        for (const r of freshRows) {
          if (r.vecModel !== modelKey || !r.vec) continue;
          const decoded = decodeStoredVector(r.vec, r.vecCodec, r.vecScale, dim);
          if (!decoded || decoded.i8.length !== dim) continue;
          const sim = dotInt8Slab(qQ.i8, qQ.scale, decoded.i8, 0, dim, decoded.scale);
          const normFact = normalizeText(r.fact);
          let lexHits = 0;
          for (const t of parsed.bm25Terms) {
            if (t.length >= 2 && normFact.includes(t)) lexHits += 1;
          }
          const lexBoost = parsed.bm25Terms.length ? (lexHits / parsed.bm25Terms.length) * 0.06 : 0;
          const uCount = Number(r.utilityCount || 0);
          const rawU = uCount > 0 && typeof r.utilityBias === 'number' && Number.isFinite(r.utilityBias)
            ? Math.max(-1, Math.min(1, r.utilityBias))
            : 0;
          // 严格防假前提：正偏置仅在基础语义 sim >= 0.42 时生效，避免无关卡被顶过 0.50；负偏置始终生效以压制噪音
          const utilDelta = rawU > 0 ? (sim >= 0.42 ? rawU * 0.05 : 0) : (rawU * 0.05);
          const score = sim + lexBoost + utilDelta;
          if (score >= minSim) {
            scored.push({ row: r, score });
          }
        }
        scored.sort((a, b) => (b.score - a.score) || (Number(b.row.updatedAt || 0) - Number(a.row.updatedAt || 0)));
        for (const s of scored) {
          if (picked.length >= limit + (includePinned ? 6 : 0)) break;
          if (picked.filter((p) => !p.pinned).length >= limit) break;
          pickedIds.add(s.row.id);
          picked.push({
            id: s.row.id,
            category: normalizeProfileCategory(s.row.category),
            fact: s.row.fact,
            sourceSessionId: s.row.sourceSessionId || null,
            sourceBlockId: s.row.sourceBlockId || null,
            pinned: false,
            score: Number(s.score.toFixed(4)),
            status: 'active',
            history: parseFactHistory(s.row.historyJson),
          });
        }
      }
    } else if (parsed.bm25Terms.length) {
      // 零配置模式：画像卡片本身精炼（通常 ≤80 字），命中 ≥2 个不同查询实词或覆盖率 ≥0.35 即高置信命中
      const scored: Array<{ row: StoredProfileRow; cov: number; hits: number }> = [];
      for (const r of candidates) {
        const normFact = normalizeText(r.fact);
        let hits = 0;
        let strongExact = false;
        for (const t of parsed.bm25Terms) {
          if (t.length >= 2 && normFact.includes(t)) {
            hits += 1;
            if (t.length >= 3) strongExact = true;
          }
        }
        const cov = hits / parsed.bm25Terms.length;
        if (hits >= 2 || cov >= 0.35 || (parsed.bm25Terms.length <= 2 && strongExact)) {
          scored.push({ row: r, cov: Math.max(cov, Math.min(0.95, hits * 0.22)), hits });
        }
      }
      scored.sort((a, b) => (b.hits - a.hits) || (b.cov - a.cov) || (Number(b.row.updatedAt || 0) - Number(a.row.updatedAt || 0)));
      for (const s of scored.slice(0, limit)) {
        picked.push({
          id: s.row.id,
          category: normalizeProfileCategory(s.row.category),
          fact: s.row.fact,
          sourceSessionId: s.row.sourceSessionId || null,
          sourceBlockId: s.row.sourceBlockId || null,
          pinned: false,
          score: Number(s.cov.toFixed(4)),
          status: 'active',
          history: parseFactHistory(s.row.historyJson),
        });
      }
    }
  }

  return {
    items: picked,
    promptBlock: formatProfileFactsForPrompt(picked),
  };
}

const EXTRACT_PROFILE_SYSTEM_PROMPT = `你是跨会话用户长期画像提炼引擎。你的职责是从用户的历史发言中，提炼真正持久、有跨对话复用价值的个人事实与偏好，并与已有画像增量合并。

请严格输出单个合法 JSON 对象（不要输出 Markdown 围栏或多余解释）：
{
  "add": [{"category": "preference|equipment|habit|constraint|identity|project", "fact": "简洁的一句话客观陈述（带品牌/型号/具体忌口/具体预算/具体项目名）"}],
  "update": [{"id": "已有画像id", "category": "...", "fact": "更新后的完整陈述（当用户换设备/改预算/变计划时覆盖旧条）"}],
  "remove": ["明确已被用户推翻且不再成立的旧画像id"]
}

严格准则：
1. 只提取**用户本人明确陈述的**持久信息：
   - preference：审美口味、影视/餐饮/酒店/工具/代码风格偏好
   - equipment：拥有的硬件设备、相机/手机/电脑型号、软件环境
   - habit：作息习惯、运动/学习规律、工作方式
   - constraint：硬性忌口、过敏、长期预算约束、明确拒绝的方案
   - identity：职业角色、常驻城市、家庭/宠物等长期背景
   - project：持续推进的个人/工作项目
2. 严禁提取一次性临时提问、寒暄、或没有体现用户个人特征的泛泛问题；如果本次发言没有任何持久用户信息，直接返回 {"add":[],"update":[],"remove":[]}。
3. 不要重复添加已有画像里语义相同的条目；单次最多新增 4 条，每条不超过 120 字。
4. **严格保持与用户原发言一致的语言**：英文发言必须用英文输出 fact，中文发言必须用中文输出 fact（中英混杂保留原文专有名词与型号），严禁将英文原话翻译成中文导致跨语种语义失配与专名失真。
5. **每条画像必须自包含完整限定语境**：不要把强关联信息拆成互相缺主语的碎卡（例如偏好某类活动/工具/酒店/内容时，应在同一条里一并写明核心实体、目标语言、具体设施或约束条件）。`;

function profileExtractModel(): string {
  return (process.env.PROFILE_EXTRACT_MODEL || 'deepseek-flash').trim() || 'deepseek-flash';
}

export interface ProfileExtractResult {
  sessionId: string;
  added: number;
  updated: number;
  removed: number;
  totalFacts: number;
  skipped?: string;
}

/** 从全量活跃画像中筛选送入提炼 Prompt 的上限窗口（消除 >120 条旧事实不可见导致的重复新增盲区） */
export function selectExistingFactsForExtraction(
  existing: UserProfileFact[],
  userTranscript: string,
  maxCount = 120,
): UserProfileFact[] {
  if (existing.length <= maxCount) return existing;
  const chosen: UserProfileFact[] = [];
  const seen = new Set<string>();
  const push = (f: UserProfileFact) => {
    if (seen.has(f.id) || chosen.length >= maxCount) return;
    seen.add(f.id);
    chosen.push(f);
  };

  // 1. 置顶卡片全部保留
  for (const f of existing) {
    if (f.pinned) push(f);
  }
  // 2. 最近更新的 40 条活跃卡片保底保留
  const byRecency = [...existing].sort((a, b) => b.updatedAt - a.updatedAt);
  for (const f of byRecency.slice(0, Math.min(40, maxCount))) {
    push(f);
  }
  if (chosen.length >= maxCount) return chosen;

  // 3. 剩余名额按与当前会话用户发言的词法重合度择优补齐（确保 #121~#200 相关旧事实可见）
  const terms = parseSearchQuery(userTranscript).bm25Terms.filter((t) => t.length >= 2);
  const rest = existing
    .filter((f) => !seen.has(f.id))
    .map((f) => {
      const norm = normalizeText(f.fact);
      let hits = 0;
      for (const t of terms) {
        if (norm.includes(t)) hits += 1;
      }
      return { f, hits };
    })
    .sort((a, b) => (b.hits - a.hits) || (b.f.updatedAt - a.f.updatedAt));

  for (const r of rest) {
    push(r.f);
    if (chosen.length >= maxCount) break;
  }
  return chosen;
}

/** 从指定会话的「仅用户发言」中增量提炼/更新长期画像（绝不改写 pinned 置顶条） */
export async function extractProfileFromSession(
  sessionId: string,
  opts?: { signal?: AbortSignal; syncVectors?: boolean },
): Promise<ProfileExtractResult> {
  const cfg = getConfig();
  if (!cfg.apiKey) {
    throw Object.assign(new Error('未配置 DeepSeek API Key，无法提炼用户画像'), { status: 400, isUserError: true });
  }
  const session = getSession(sessionId);
  if (!session) {
    throw Object.assign(new Error('会话不存在'), { status: 404, isUserError: true });
  }

  // 仅读取活跃路径上的 user 发言（实测节省 93% 输入 Token 且免受助手长文污染）
  const userNodes = pathOf(session).filter((n) => n.role === 'user' && String(n.content || '').trim().length >= 4);
  if (!userNodes.length) {
    return { sessionId, added: 0, updated: 0, removed: 0, totalFacts: listProfileFacts().length, skipped: '无有效用户发言' };
  }

  let userTranscript = '';
  for (let i = 0; i < userNodes.length; i += 1) {
    const piece = `[发言 #${i + 1}] ${String(userNodes[i].content || '').trim().slice(0, 900)}`;
    if (userTranscript.length + piece.length > 6000) break;
    userTranscript += (userTranscript ? '\n' : '') + piece;
  }

  const existing = listProfileFacts();
  const pinnedIds = new Set(existing.filter((f) => f.pinned).map((f) => f.id));
  const selectedExisting = selectExistingFactsForExtraction(existing, userTranscript, 120);
  const existingLines = selectedExisting.map((f) => `- [${f.id} | ${f.category}${f.pinned ? ' | pinned不可改删' : ''}] ${f.fact}`);

  const userPayload = [
    existingLines.length ? `## 已有用户画像（共 ${existing.length} 条）\n${existingLines.join('\n')}` : '## 已有用户画像\n（暂无）',
    `## 本次会话《${session.title || '新对话'}》的用户发言\n${userTranscript}`,
  ].join('\n\n');

  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), EXTRACT_TIMEOUT_MS);
  const onAbort = () => ctl.abort();
  opts?.signal?.addEventListener('abort', onAbort, { once: true });
  if (opts?.signal?.aborted) ctl.abort();

  const model = profileExtractModel();
  try {
    const endpoint = resolveEndpointUrl(String(cfg.baseUrl || 'https://api.deepseek.com'), 'chat/completions', /\/chat\/completions$/i);
    const reqBody: Record<string, unknown> = {
      model,
      stream: false,
      temperature: 0,
      messages: [
        { role: 'system', content: EXTRACT_PROFILE_SYSTEM_PROMPT },
        { role: 'user', content: userPayload },
      ],
    };
    if (isDeepSeekModel(model)) reqBody.thinking = { type: 'disabled' };
    const res = await fetch(endpoint, {
      method: 'POST',
      signal: ctl.signal,
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${cfg.apiKey}`,
      },
      body: JSON.stringify(reqBody),
    });
    if (!res.ok) {
      const raw = await res.text().catch(() => '');
      throw Object.assign(
        new Error(`画像提炼接口返回 ${res.status}${raw ? `：${raw.slice(0, 180)}` : ''}`),
        { status: res.status >= 400 && res.status < 500 ? res.status : 502, isUserError: true },
      );
    }
    const json = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
      usage?: unknown;
    };
    if (json.usage) {
      recordUsage({
        sessionId,
        source: 'profile',
        model,
        usage: json.usage,
      });
    }
    const parsed = extractJsonObject(String(json.choices?.[0]?.message?.content || ''));
    if (!parsed) {
      return { sessionId, added: 0, updated: 0, removed: 0, totalFacts: existing.length, skipped: '模型输出非 JSON' };
    }

    let added = 0;
    let updated = 0;
    let removed = 0;
    const touchedIds: string[] = [];

    const activeBlocks = getSessionActiveBlocks(sessionId);
    const sessionLatestBlockId = activeBlocks.length ? activeBlocks[activeBlocks.length - 1].id : null;
    if (Array.isArray(parsed.remove)) {
      for (const rawId of parsed.remove) {
        const rid = String(rawId || '').trim();
        if (!rid || pinnedIds.has(rid)) continue;
        if (supersedeProfileFact(rid, { newBlockId: sessionLatestBlockId })) removed += 1;
      }
    }
    const nodeById = new Map(pathOf(session).map((n) => [n.id, n]));
    const resolveBestBlockForFact = (factText: string): string | null => {
      if (!activeBlocks.length) return null;
      const terms = parseSearchQuery(factText).bm25Terms.filter((t) => t.length >= 2);
      let bestId = activeBlocks[activeBlocks.length - 1].id;
      let bestHits = -1;
      for (const blk of activeBlocks) {
        const uNode = blk.userNodeId ? nodeById.get(blk.userNodeId) : null;
        if (!uNode) continue;
        const norm = normalizeText(String(uNode.content || ''));
        let hits = 0;
        for (const t of terms) if (norm.includes(t)) hits += 1;
        if (hits > bestHits) {
          bestHits = hits;
          bestId = blk.id;
        }
      }
      return bestId;
    };

    if (Array.isArray(parsed.update)) {
      for (const item of parsed.update) {
        if (!item || typeof item !== 'object') continue;
        const rec = item as Record<string, unknown>;
        const uid = String(rec.id || '').trim();
        const factText = cleanFactText(rec.fact);
        if (!uid || pinnedIds.has(uid) || factText.length < 2) continue;
        const ok = await updateProfileFact(uid, {
          fact: factText,
          category: normalizeProfileCategory(rec.category),
          sourceSessionId: sessionId,
          sourceBlockId: resolveBestBlockForFact(factText),
          recordHistory: true,
          syncVector: false,
        });
        if (ok) {
          updated += 1;
          touchedIds.push(ok.id);
        }
      }
    }
    if (Array.isArray(parsed.add)) {
      const knownIds = new Set(listProfileFacts().map((f) => f.id));
      for (const item of parsed.add.slice(0, 5)) {
        if (!item || typeof item !== 'object') continue;
        const rec = item as Record<string, unknown>;
        const factText = cleanFactText(rec.fact);
        if (factText.length < 2) continue;
        const saved = await upsertProfileFact({
          category: normalizeProfileCategory(rec.category),
          fact: factText,
          sourceSessionId: sessionId,
          sourceBlockId: resolveBestBlockForFact(factText),
          syncVector: false,
        });
        touchedIds.push(saved.id);
        if (!knownIds.has(saved.id)) {
          added += 1;
          knownIds.add(saved.id);
        }
      }
    }

    if (touchedIds.length && embeddingConfigured()) {
      if (opts?.syncVectors) await syncProfileFactVectors(touchedIds);
      else void syncProfileFactVectors(touchedIds);
    }

    const totalFacts = listProfileFacts().length;
    if ((added + updated + removed > 0 && totalFacts >= 2) || (totalFacts >= 3 && !readRawCoreDigestMeta())) {
      if (opts?.syncVectors) {
        await refreshCoreProfileDigest({ signal: opts.signal }).catch((): null => null);
      } else {
        void refreshCoreProfileDigest().catch((): null => null);
      }
    }

    return { sessionId, added, updated, removed, totalFacts };
  } catch (err) {
    if (isAbortError(err)) {
      throw Object.assign(new Error('用户画像提炼超时'), { status: 504, isUserError: true });
    }
    throw err;
  } finally {
    clearTimeout(timer);
    opts?.signal?.removeEventListener('abort', onAbort);
  }
}

/** 批量从最近若干个会话提炼画像（供设置页「一键提炼近期会话」按钮使用） */
export async function extractProfileFromRecentSessions(limit = 5): Promise<{
  processedSessions: number;
  added: number;
  updated: number;
  removed: number;
  totalFacts: number;
}> {
  const heads = listSessionHeads().slice(0, Math.max(1, Math.min(10, limit)));
  let processed = 0;
  let added = 0;
  let updated = 0;
  let removed = 0;
  for (const h of heads) {
    try {
      const r = await extractProfileFromSession(h.id, { syncVectors: true });
      processed += 1;
      added += r.added;
      updated += r.updated;
      removed += r.removed;
    } catch (err) {
      console.warn(`[user-profile] 批量提炼跳过会话 ${h.id}：`, errorMessage(err));
      if ((err as { status?: number })?.status === 401 || (err as { status?: number })?.status === 402) break;
    }
  }
  return { processedSessions: processed, added, updated, removed, totalFacts: listProfileFacts().length };
}

/** 导出全部长期用户画像（纯 JSON，不含二进制向量 BLOB） */
export function exportAllProfileFacts(): UserProfileFact[] {
  return listProfileFacts();
}

/**
 * 同步导入长期用户画像（供 /api/import 事务内调用，幂等去重、防悬空指针）。
 * 向量由调用方在事务提交后异步补齐（syncProfileFactVectors）。
 */
export function importProfileFacts(
  raw: unknown,
  validSessionIds?: ReadonlySet<string>,
): { imported: number; skipped: number } {
  if (!Array.isArray(raw)) return { imported: 0, skipped: 0 };
  const db = getDb();
  const existing = (db.all('userProfileFacts') as StoredProfileRow[]) || [];
  const existingIds = new Set<string>();
  const existingNormFacts = new Set<string>();
  for (const r of existing) {
    if (r?.id) existingIds.add(r.id);
    if (r?.fact && normalizeFactStatus(r.status) === 'active') {
      existingNormFacts.add(normalizeText(r.fact));
    }
  }

  let imported = 0;
  let skipped = 0;
  const now = Date.now();

  for (const entry of raw) {
    if (!entry || typeof entry !== 'object') {
      skipped += 1;
      continue;
    }
    const obj = entry as Record<string, unknown>;
    const fact = cleanFactText(obj.fact);
    if (fact.length < 2) {
      skipped += 1;
      continue;
    }
    const rawId = typeof obj.id === 'string' && SAFE_ID_RE.test(obj.id.trim())
      ? obj.id.trim()
      : '';
    const normFact = normalizeText(fact);
    if ((rawId && existingIds.has(rawId)) || existingNormFacts.has(normFact)) {
      skipped += 1;
      continue;
    }

    const id = rawId || `pf-${crypto.randomBytes(6).toString('hex')}`;
    const category = normalizeProfileCategory(obj.category);
    const pinned = obj.pinned === true || obj.pinned === 1;
    const rawConf = Number(obj.confidence);
    const confidence = Number.isFinite(rawConf) ? Math.max(0.1, Math.min(1, rawConf)) : 0.85;
    const rawSid = typeof obj.sourceSessionId === 'string' && SAFE_ID_RE.test(obj.sourceSessionId.trim())
      ? obj.sourceSessionId.trim()
      : null;
    const rawBid = typeof obj.sourceBlockId === 'string' && SAFE_ID_RE.test(obj.sourceBlockId.trim())
      ? obj.sourceBlockId.trim()
      : null;
    const sidValid = Boolean(rawSid && (!validSessionIds || validSessionIds.has(rawSid)));
    const sourceSessionId = sidValid ? rawSid : null;
    const sourceBlockId = sidValid ? rawBid : null;
    const createdAt = Number(obj.createdAt) > 0 ? Number(obj.createdAt) : now;
    const updatedAt = Number(obj.updatedAt) > 0 ? Number(obj.updatedAt) : createdAt;

    const status = normalizeFactStatus(obj.status);
    const supersededBy = typeof obj.supersededBy === 'string' && SAFE_ID_RE.test(obj.supersededBy.trim())
      ? obj.supersededBy.trim()
      : null;
    const parsedHistory = parseFactHistory(obj.history ?? obj.historyJson);

    db.upsert('userProfileFacts', {
      id,
      category,
      fact,
      sourceSessionId,
      sourceBlockId,
      pinned,
      confidence,
      status,
      supersededBy,
      historyJson: parsedHistory.length ? parsedHistory : null,
      utilityBias: 0,
      utilityCount: 0,
      helpfulCount: 0,
      lastHelpfulAt: null,
      vecModel: null,
      vecDim: null,
      vecCodec: null,
      vecScale: null,
      vec: null,
      createdAt,
      updatedAt,
    });
    existingIds.add(id);
    if (status === 'active') existingNormFacts.add(normFact);
    imported += 1;
  }

  if (imported > 0) pruneExcessProfileFacts();
  return { imported, skipped };
}

/* ---------- 后台防抖静默提炼调度器（永不阻断聊天主流程） ---------- */
const lastExtractedTurnCount = new Map<string, number>();
const pendingTimers = new Map<string, ReturnType<typeof setTimeout>>();
const inFlightSessions = new Set<string>();

export function clearProfileExtractionTimers(): void {
  for (const t of pendingTimers.values()) clearTimeout(t);
  pendingTimers.clear();
  lastExtractedTurnCount.clear();
}

export function scheduleProfileExtraction(sessionId: string, delayMs = 12_000): void {
  const cfg = getConfig();
  if (cfg.profileAutoExtract === false || !cfg.apiKey) return;
  const session = getSession(sessionId);
  if (!session) return;
  const userTurnCount = pathOf(session).filter((n) => n.role === 'user' && String(n.content || '').trim().length >= 4).length;
  const prevCount = lastExtractedTurnCount.get(sessionId) || 0;
  // 至少 2 轮有效用户发言、且距上次提炼至少新增 2 轮才触发，避免每句话都调用 LLM
  if (userTurnCount < 2 || userTurnCount - prevCount < 2) return;
  if (inFlightSessions.has(sessionId)) return;

  const oldTimer = pendingTimers.get(sessionId);
  if (oldTimer) clearTimeout(oldTimer);
  const timer = setTimeout(() => {
    pendingTimers.delete(sessionId);
    if (inFlightSessions.has(sessionId)) return;
    const latestCfg = getConfig();
    if (latestCfg.profileAutoExtract === false || !latestCfg.apiKey) return;
    inFlightSessions.add(sessionId);
    lastExtractedTurnCount.set(sessionId, userTurnCount);
    void extractProfileFromSession(sessionId)
      .catch((err) => {
        console.warn(`[user-profile] 后台静默提炼跳过（${sessionId}）：`, errorMessage(err));
      })
      .finally(() => {
        inFlightSessions.delete(sessionId);
      });
  }, delayMs);
  timer.unref?.();
  pendingTimers.set(sessionId, timer);
}
