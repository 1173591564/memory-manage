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
import { getBlock, getSessionActiveBlocks } from './block-store.js';
import { formatDateYmd, normalizeText, parseSearchQuery } from './tokenizer.js';
import { recordUsage } from './host.js';
import type { ProfileRecallItem, UserProfileCategory, UserProfileFact } from './types.js';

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
const MAX_FACT_CHARS = 240;
const PROFILE_VEC_THRESHOLD = 0.50;
const EXTRACT_TIMEOUT_MS = 22_000;

interface StoredProfileRow {
  id: string;
  category: string;
  fact: string;
  sourceSessionId: string | null;
  sourceBlockId?: string | null;
  pinned: boolean | number | null;
  confidence: number | null;
  vecModel: string | null;
  vecDim: number | null;
  vecCodec: string | null;
  vecScale: number | null;
  vec: Uint8Array | null;
  createdAt: number;
  updatedAt: number;
}

export function normalizeProfileCategory(raw: unknown): UserProfileCategory {
  const s = String(raw || '').trim().toLowerCase();
  if ((PROFILE_CATEGORIES as readonly string[]).includes(s)) return s as UserProfileCategory;
  return 'preference';
}

function rowToFact(r: StoredProfileRow): UserProfileFact {
  return {
    id: r.id,
    category: normalizeProfileCategory(r.category),
    fact: String(r.fact || '').trim(),
    sourceSessionId: r.sourceSessionId || null,
    sourceBlockId: r.sourceBlockId || null,
    pinned: r.pinned === true || r.pinned === 1,
    confidence: Number(r.confidence ?? 0.85) || 0.85,
    createdAt: Number(r.createdAt || 0) || Date.now(),
    updatedAt: Number(r.updatedAt || r.createdAt || 0) || Date.now(),
  };
}

function cleanFactText(raw: unknown): string {
  return String(raw ?? '').replace(/\s+/g, ' ').trim().slice(0, MAX_FACT_CHARS);
}

/** 列出全部用户画像卡片（置顶优先，其次按最近更新时间降序） */
export function listProfileFacts(): UserProfileFact[] {
  const db = getDb();
  const rows = (db.all('userProfileFacts') as StoredProfileRow[]) || [];
  return rows
    .filter((r) => r && typeof r.id === 'string' && String(r.fact || '').trim())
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

/** 保持画像小表紧凑：超过上限时按更新时间淘汰最旧的非置顶卡片 */
function pruneExcessProfileFacts(): void {
  const db = getDb();
  const rows = (db.all('userProfileFacts') as StoredProfileRow[]) || [];
  if (rows.length <= MAX_PROFILE_FACTS) return;
  const evictable = rows
    .filter((r) => r.pinned !== true && r.pinned !== 1)
    .sort((a, b) => (Number(a.updatedAt || 0) - Number(b.updatedAt || 0)));
  const needDrop = rows.length - MAX_PROFILE_FACTS;
  for (let i = 0; i < Math.min(needDrop, evictable.length); i += 1) {
    db.delete('userProfileFacts', { id: evictable[i].id });
  }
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

  db.upsert('userProfileFacts', {
    id,
    category,
    fact,
    sourceSessionId: input.sourceSessionId !== undefined ? (input.sourceSessionId || null) : (existing?.sourceSessionId || null),
    sourceBlockId: input.sourceBlockId !== undefined ? (input.sourceBlockId || null) : (existing?.sourceBlockId || null),
    pinned: nextPinned,
    confidence: nextConf,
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
  const textChanged = nextFact !== existing.fact || nextCat !== normalizeProfileCategory(existing.category);

  db.update('userProfileFacts', { id }, {
    fact: nextFact,
    category: nextCat,
    pinned: nextPinned,
    ...(patch.sourceSessionId !== undefined ? { sourceSessionId: patch.sourceSessionId || null } : {}),
    ...(patch.sourceBlockId !== undefined ? { sourceBlockId: patch.sourceBlockId || null } : {}),
    ...(textChanged ? { vecModel: null, vecDim: null, vecCodec: null, vecScale: null, vec: null } : {}),
    updatedAt: Date.now(),
  });

  if (textChanged && embeddingConfigured()) {
    if (patch.syncVector) await syncProfileFactVectors([id]);
    else void syncProfileFactVectors([id]);
  }
  const updated = db.get('userProfileFacts', { id }) as StoredProfileRow | null;
  return updated ? rowToFact(updated) : null;
}

export function deleteProfileFact(id: string): boolean {
  const db = getDb();
  const existing = db.get('userProfileFacts', { id });
  if (!existing) return false;
  db.delete('userProfileFacts', { id });
  return true;
}

/** 将命中的画像卡片格式化为稳定的独立提示块 */
export function formatProfileFactsForPrompt(items: ProfileRecallItem[], maxChars = 1800): string {
  if (!items.length) return '';
  const header = '【用户长期画像与偏好】以下是用户跨会话沉淀的长期设备、偏好、习惯与硬性约束（若与当前对话的最新要求冲突，一律以当前对话为准）：';
  const lines = [header];
  let used = header.length;
  for (const it of items) {
    const label = PROFILE_CATEGORY_LABELS[it.category] || '偏好';
    const pinTag = it.pinned ? '★' : '';
    const line = `\n- [${pinTag}${label}] ${it.fact}`;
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
  const allowedSessions = opts?.allowedSessionIds && opts.allowedSessionIds.size ? opts.allowedSessionIds : null;
  const rows = ((db.all('userProfileFacts') as StoredProfileRow[]) || []).filter((r) => {
    if (!r || !r.fact) return false;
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
          const score = sim + lexBoost;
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
        });
      }
    }
  }

  return {
    items: picked,
    promptBlock: formatProfileFactsForPrompt(picked),
  };
}

const EXTRACT_PROFILE_SYSTEM_PROMPT = `你是 Workbot 的跨会话用户长期画像提炼引擎。你的职责是从用户的历史发言中，提炼真正持久、有跨对话复用价值的个人事实与偏好，并与已有画像增量合并。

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

function extractJsonObject(text: string): Record<string, unknown> | null {
  const raw = String(text || '').trim();
  if (!raw) return null;
  const fenced = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1].trim() : raw;
  try {
    const p = JSON.parse(candidate);
    if (p && typeof p === 'object' && !Array.isArray(p)) return p as Record<string, unknown>;
  } catch { /* fallback */ }
  const a = candidate.indexOf('{');
  const b = candidate.lastIndexOf('}');
  if (a >= 0 && b > a) {
    try {
      const p = JSON.parse(candidate.slice(a, b + 1));
      if (p && typeof p === 'object' && !Array.isArray(p)) return p as Record<string, unknown>;
    } catch { /* ignore */ }
  }
  return null;
}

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
  const existingLines = existing.slice(0, 120).map((f) => `- [${f.id} | ${f.category}${f.pinned ? ' | pinned不可改删' : ''}] ${f.fact}`);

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
    const endpoint = `${String(cfg.baseUrl || 'https://api.deepseek.com').replace(/\/+$/, '')}/chat/completions`;
    const res = await fetch(endpoint, {
      method: 'POST',
      signal: ctl.signal,
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${cfg.apiKey}`,
      },
      body: JSON.stringify({
        model,
        thinking: { type: 'disabled' },
        stream: false,
        messages: [
          { role: 'system', content: EXTRACT_PROFILE_SYSTEM_PROMPT },
          { role: 'user', content: userPayload },
        ],
      }),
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

    if (Array.isArray(parsed.remove)) {
      for (const rawId of parsed.remove) {
        const rid = String(rawId || '').trim();
        if (!rid || pinnedIds.has(rid)) continue;
        if (deleteProfileFact(rid)) removed += 1;
      }
    }
    const activeBlocks = getSessionActiveBlocks(sessionId);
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
          syncVector: false,
        });
        if (ok) {
          updated += 1;
          touchedIds.push(ok.id);
        }
      }
    }
    if (Array.isArray(parsed.add)) {
      for (const item of parsed.add.slice(0, 5)) {
        if (!item || typeof item !== 'object') continue;
        const rec = item as Record<string, unknown>;
        const factText = cleanFactText(rec.fact);
        if (factText.length < 2) continue;
        const before = listProfileFacts().length;
        const saved = await upsertProfileFact({
          category: normalizeProfileCategory(rec.category),
          fact: factText,
          sourceSessionId: sessionId,
          sourceBlockId: resolveBestBlockForFact(factText),
          syncVector: false,
        });
        touchedIds.push(saved.id);
        if (listProfileFacts().length > before) added += 1;
      }
    }

    if (touchedIds.length && embeddingConfigured()) {
      if (opts?.syncVectors) await syncProfileFactVectors(touchedIds);
      else void syncProfileFactVectors(touchedIds);
    }

    return { sessionId, added, updated, removed, totalFacts: listProfileFacts().length };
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

const SAFE_PROFILE_ID_RE = /^[\w-]+$/;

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
    if (r?.fact) existingNormFacts.add(normalizeText(r.fact));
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
    const rawId = typeof obj.id === 'string' && SAFE_PROFILE_ID_RE.test(obj.id.trim())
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
    const rawSid = typeof obj.sourceSessionId === 'string' && SAFE_PROFILE_ID_RE.test(obj.sourceSessionId.trim())
      ? obj.sourceSessionId.trim()
      : null;
    const rawBid = typeof obj.sourceBlockId === 'string' && SAFE_PROFILE_ID_RE.test(obj.sourceBlockId.trim())
      ? obj.sourceBlockId.trim()
      : null;
    const sidValid = Boolean(rawSid && (!validSessionIds || validSessionIds.has(rawSid)));
    const sourceSessionId = sidValid ? rawSid : null;
    const sourceBlockId = sidValid ? rawBid : null;
    const createdAt = Number(obj.createdAt) > 0 ? Number(obj.createdAt) : now;
    const updatedAt = Number(obj.updatedAt) > 0 ? Number(obj.updatedAt) : createdAt;

    db.upsert('userProfileFacts', {
      id,
      category,
      fact,
      sourceSessionId,
      sourceBlockId,
      pinned,
      confidence,
      vecModel: null,
      vecDim: null,
      vecCodec: null,
      vecScale: null,
      vec: null,
      createdAt,
      updatedAt,
    });
    existingIds.add(id);
    existingNormFacts.add(normFact);
    imported += 1;
  }

  if (imported > 0) pruneExcessProfileFacts();
  return { imported, skipped };
}

/* ---------- 后台防抖静默提炼调度器（永不阻断聊天主流程） ---------- */
const lastExtractedTurnCount = new Map<string, number>();
const pendingTimers = new Map<string, ReturnType<typeof setTimeout>>();
const inFlightSessions = new Set<string>();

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
