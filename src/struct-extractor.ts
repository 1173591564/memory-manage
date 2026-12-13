/**
 * Phase 2 Async Structural Extractor for memory-manage v2 (CONTRACT-V2 §4.1).
 *
 * Consumes `blocks WHERE indexed = 0 AND isActive = 1 AND assistantNodeId IS NOT NULL`:
 *   1. Zero-cost gate: short greetings/acknowledgments -> `indexed = 2` (0 LLM cost);
 *   2. Single lightweight LLM call seeing ONLY the current Block's Q↔A -> `{ entities, triggers }`;
 *   3. Code-side guardrails: generic stop-entity filter, <=6 entities, <=3 triggers (8..48 chars);
 *   4. Trigger vector collision check against `triggerSlab` (`sim >= 0.72`):
 *        - No collision -> direct insert (0 extra LLM calls);
 *        - Collision -> lightweight 3-way verdict (`supersede` | `coexist` | `duplicate`) against Top 1-3 old blocks.
 */
import crypto from 'node:crypto';
import { getConfig, getDb, getSession, recordUsage } from './host.js';
import { errorMessage, isAbortError } from './errors.js';
import { activeEmbeddingKey, embeddingConfigured, embedTexts, packInt8Vec } from './embeddings.js';
import { parseSearchQuery } from './tokenizer.js';
import {
  applyNoThinkingFlag,
  buildProviderHeaders,
  extractJsonObject,
  normalizeEntityName,
  resolveEndpointUrl,
  resolveFastModel,
} from './utils.js';
import {
  getBlock,
  getBlocksBatch,
  markBlockSuperseded,
  setBlockIndexedState,
} from './block-store.js';
import {
  deleteMemoryFtsByBlockAndKind,
  ensureMemoryIndexSchema,
  invalidateEntityDictionary,
  registerBlockCompletedHook,
  syncMemoryFtsRow,
} from './search-index.js';
import { getStoredVecModel, setStoredVecModel, vectorSlab } from './vector-slab.js';
import type { BlockRecord, ChatNode } from './types.js';

const MAX_ENTITIES_PER_BLOCK = 6;
const MAX_TRIGGERS_PER_BLOCK = 3;
const MIN_TRIGGER_CHARS = 6;
const MAX_TRIGGER_CHARS = 48;
const TRIGGER_COLLISION_SIM = 0.72;
const EXTRACT_TIMEOUT_MS = 18_000;

/** Generic words that must never pollute the `entity` B-tree inverted index. */
const STOP_ENTITIES = new Set<string>([
  '问题', '代码', '系统', '项目', '方案', '数据', '文件', '文档', '方法', '功能', '服务', '服务器',
  '工具', '配置', '环境', '接口', '页面', '内容', '信息', '结果', '记录', '日志', '错误', '报错',
  '测试', '模型', '用户', '助手', '对话', '聊天', '历史', '记忆', '任务', '时间', '今天', '明天',
  '昨天', '大家', '东西', '事情', '地方', '这个', '那个', '什么', '怎么', '如何', '推荐', '建议',
  'code', 'issue', 'error', 'data', 'file', 'files', 'system', 'project', 'server', 'config',
  'tool', 'tools', 'model', 'user', 'assistant', 'chat', 'history', 'memory', 'task', 'method',
  'feature', 'service', 'page', 'document', 'log', 'logs', 'test', 'result', 'question', 'answer',
]);

const EXTRACT_SYSTEM_PROMPT = `你是记忆引擎的「结构化索引提取器」。只阅读这一轮问答（Q 与 A），提取两项结构化索引并严格输出单个合法 JSON 对象（严禁 Markdown 代码块围栏或多余解释）：

{
  "entities": ["强区分度具体专名（项目名、产品型号、主机/服务名、库/工具名、人名、地名、具体物品名；明显简称和全称可同时列出）"],
  "triggers": ["未来用户在别的会话里遇到什么提问/任务场景时，应该把这段 Q-A 原话唤出来（简洁自然的提问或任务短语，8-40字）"]
}

严格准则：
1. entities（0~6个）：
   - 严禁提取泛词（如“代码/问题/服务器/方案/数据/文件/系统/项目”）；没有具体专名返回 []。
2. triggers（0~3条，宁缺毋滥）：
   - 只有当本轮包含【跨会话长期有效】且【未来提问词与原文词可能不重合】的信息时才生成 triggers，包括：
     a) 个人长期偏好、忌口、预算、硬性约束或明确拒绝的方案；
     b) 个人自有设备型号、软件/网络/部署架构配置；
     c) 排错踩坑经验（以后遇到现象 X 时应想起根因/解法 Y）；
     d) 长期决策或工作流约定。
   - 普通知识科普、概念解释、一次性翻译/写临时脚本/算术、或仅当前会话有效的局部微调指令，必须返回 "triggers": []。
   - 每条 trigger 必须写成「未来会触发它的提问/任务场景」，不要复述答案本身！
     - 反例（错误，复述事实）："用户对花生过敏不吃辣"
     - 正例（正确，未来提问场景）："推荐日常菜谱或外卖点餐"
   - 严格保持与原对话一致的语言（中文对话写中文，英文对话写英文）。`;

const CONFLICT_SYSTEM_PROMPT = `你是记忆版本冲突裁决器。新对话 Block 生成的触发场景与已有历史 Block 高度相似，请比较【旧 Block】与【新 Block】的事实关系，严格输出单个合法 JSON（无 Markdown 围栏）：

{"decision":"supersede|coexist|duplicate","supersededBlockIds":["仅当 decision=supersede 时填被推翻的旧 blockId"]}

判定准则：
- supersede：新 Block 明确更新、替换或推翻了旧 Block 的同类信息（如换了设备、改了配置/端口、预算变化、计划变更、放弃旧方案）；
- coexist：两者互补共存（如新增了一台不同用途的配件、补充了另一个不冲突的场景或规则）；
- duplicate：新 Block 只是重复了旧 Block 已经说过的同一事实，没有新增有效信息。`;

export function filterAndNormalizeEntities(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    const norm = normalizeEntityName(String(item || ''));
    if (norm.length < 2 || norm.length > 64) continue;
    if (/^\d+$/.test(norm)) continue;
    if (STOP_ENTITIES.has(norm)) continue;
    if (seen.has(norm)) continue;
    seen.add(norm);
    out.push(norm);
    if (out.length >= MAX_ENTITIES_PER_BLOCK) break;
  }
  return out;
}

export function filterAndNormalizeTriggers(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    const clean = String(item || '').replace(/\s+/g, ' ').trim();
    if (clean.length < MIN_TRIGGER_CHARS) continue;
    const clipped = clean.length > MAX_TRIGGER_CHARS ? clean.slice(0, MAX_TRIGGER_CHARS).trim() : clean;
    const key = clipped.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clipped);
    if (out.length >= MAX_TRIGGERS_PER_BLOCK) break;
  }
  return out;
}

/** Zero-cost gate: skip trivial greetings/acknowledgments before spending any LLM tokens. */
export function shouldSkipBlockExtraction(qText: string, aText: string): boolean {
  const q = String(qText || '').trim();
  const a = String(aText || '').trim();
  if (!q && !a) return true;
  if (q.length <= 6 && a.length <= 40) {
    const parsedQ = parseSearchQuery(q);
    if (parsedQ.contentTermCount === 0) return true;
  }
  if (/^(?:你好|您好|在吗|嗨|哈喽|谢谢|感谢|好的|好哒|收到|明白|了解|继续|嗯|哦|ok|okay|hi|hello|thanks|thx|yes|no|sure)+[!！。.~～?？\s]*$/i.test(q) && a.length < 160) {
    return true;
  }
  return false;
}

export interface UpsertStructureResult {
  blockId: string;
  entities: string[];
  triggers: string[];
  supersededBlockIds: string[];
  verdict?: 'no_collision' | 'supersede' | 'coexist' | 'duplicate';
}

async function callFastJsonLlm(
  systemPrompt: string,
  userPrompt: string,
  sessionId: string,
): Promise<Record<string, unknown> | null> {
  const cfg = getConfig();
  if (!cfg.apiKey) return null;
  const endpoint = resolveEndpointUrl(cfg.baseUrl || '', 'chat/completions', /\/chat\/completions$/i);
  if (!endpoint) return null;
  const model = resolveFastModel(process.env.STRUCT_EXTRACT_MODEL, cfg.fastModel);

  const reqBody: Record<string, unknown> = {
    model,
    stream: false,
    temperature: 0,
    max_tokens: 450,
    messages: [
      { role: 'system', content: systemPrompt },
      { role: 'user', content: userPrompt },
    ],
  };
  applyNoThinkingFlag(reqBody, cfg.disableThinking);

  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), EXTRACT_TIMEOUT_MS);
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      signal: ctl.signal,
      headers: buildProviderHeaders({
        baseUrl: endpoint,
        apiKey: cfg.apiKey,
        extraHeaders: cfg.extraHeaders,
        sessionId: `extract_${sessionId}`,
      }),
      body: JSON.stringify(reqBody),
    });
    if (!res.ok) return null;
    const data = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
      usage?: unknown;
    };
    if (data.usage) {
      recordUsage({ sessionId, source: 'recall', model, usage: data.usage });
    }
    const content = String(data.choices?.[0]?.message?.content || '').trim();
    return extractJsonObject(content);
  } catch (err) {
    if (!isAbortError(err)) {
      console.warn('[struct-extractor] LLM 调用失败：', errorMessage(err));
    }
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function getBlockQaText(blk: BlockRecord): { q: string; a: string } {
  const sess = getSession(blk.sessionId);
  if (!sess) return { q: '', a: '' };
  const map = new Map<string, ChatNode>();
  for (const n of sess.nodes || []) map.set(n.id, n);
  return {
    q: blk.userNodeId ? String(map.get(blk.userNodeId)?.content || '').trim() : '',
    a: blk.assistantNodeId ? String(map.get(blk.assistantNodeId)?.content || '').trim() : '',
  };
}

/**
 * Deterministically write extracted `entities` and `triggers` for a Block into `memoryIndex`,
 * running the `triggerSlab` (`sim >= 0.72`) collision check & optional supersede verdict.
 * Exported so both the async LLM queue and offline unit tests share the exact same write path.
 */
export async function upsertBlockStructure(input: {
  blockId: string;
  entities?: string[];
  triggers?: string[];
  /** Optional explicit conflict resolver (defaults to fast LLM verdict when apiKey is present, else coexist). */
  resolveConflict?: (ctx: {
    newBlock: { blockId: string; q: string; a: string };
    collidingBlocks: Array<{ blockId: string; q: string; a: string; maxSim: number }>;
  }) => Promise<{ decision: 'supersede' | 'coexist' | 'duplicate'; supersededBlockIds?: string[] }>;
}): Promise<UpsertStructureResult | null> {
  const blk = getBlock(input.blockId);
  if (!blk) return null;
  const db = getDb();
  ensureMemoryIndexSchema(db);

  const entities = filterAndNormalizeEntities(input.entities || []);
  const triggers = filterAndNormalizeTriggers(input.triggers || []);
  const supersededBlockIds: string[] = [];
  let verdict: UpsertStructureResult['verdict'] = 'no_collision';

  // 1. Replace `entity` rows for this block (B-tree only, zero vectors/FTS)
  if (db.kind === 'sqlite' && db.runRaw) {
    db.runRaw("DELETE FROM memoryIndex WHERE blockId = ? AND kind = 'entity'", blk.id);
  } else {
    const oldEnt = ((db.all('memoryIndex', { blockId: blk.id }) as Array<Record<string, unknown>>) || [])
      .filter((r) => r.kind === 'entity');
    for (const r of oldEnt) db.delete('memoryIndex', { id: String(r.id) });
  }
  for (const ent of entities) {
    const id = `ent:${blk.id}:${crypto.createHash('sha1').update(ent).digest('hex').slice(0, 10)}`;
    db.upsert('memoryIndex', {
      id,
      blockId: blk.id,
      sessionId: blk.sessionId,
      kind: 'entity',
      text: ent,
      isActive: blk.isActive ? 1 : 0,
      vec: null,
      createdAt: blk.createdAt,
    });
  }
  invalidateEntityDictionary();

  // 2. Replace `trigger` rows with optional vector collision check against `triggerSlab`
  let triggerVecs: Float32Array[] | null = null;
  const embedReady = triggers.length > 0 && embeddingConfigured();
  const modelKey = embedReady ? activeEmbeddingKey() : '';
  if (embedReady && modelKey) {
    try {
      const embedded = await embedTexts(triggers);
      triggerVecs = embedded.vectors;
      if (!getStoredVecModel()) setStoredVecModel(modelKey);
    } catch {
      triggerVecs = null;
    }
  }

  let shouldInsertTriggers = triggers.length > 0;

  if (shouldInsertTriggers && triggerVecs && modelKey) {
    // Check collision against existing active triggers in `triggerSlab` (excluding self)
    const selfSet = new Set<string>([blk.id]);
    const collidingMaxSim = new Map<string, number>();
    for (const vec of triggerVecs) {
      const hits = vectorSlab.searchTopK(vec, {
        kind: 'trigger',
        modelKey,
        topK: 6,
        minSim: TRIGGER_COLLISION_SIM,
        excludeBlockIds: selfSet,
      });
      for (const h of hits) {
        const prev = collidingMaxSim.get(h.blockId) ?? 0;
        if (h.sim > prev) collidingMaxSim.set(h.blockId, h.sim);
      }
    }

    if (collidingMaxSim.size > 0) {
      const topIds = [...collidingMaxSim.entries()]
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3);
      const oldMap = getBlocksBatch(topIds.map(([id]) => id));
      const collidingBlocks = topIds
        .map(([id, maxSim]) => {
          const oldBlk = oldMap.get(id);
          if (!oldBlk || oldBlk.supersededBy) return null;
          const qa = getBlockQaText(oldBlk);
          return { blockId: id, q: qa.q, a: qa.a, maxSim };
        })
        .filter((x): x is { blockId: string; q: string; a: string; maxSim: number } => !!x);

      if (collidingBlocks.length > 0) {
        const newQa = getBlockQaText(blk);
        let resolved: { decision: 'supersede' | 'coexist' | 'duplicate'; supersededBlockIds?: string[] } | null = null;
        if (input.resolveConflict) {
          resolved = await input.resolveConflict({
            newBlock: { blockId: blk.id, q: newQa.q, a: newQa.a },
            collidingBlocks,
          });
        } else {
          const oldDesc = collidingBlocks
            .map((c) => `[旧 blockId=${c.blockId}]\nQ: ${c.q.slice(0, 400)}\nA: ${c.a.slice(0, 500)}`)
            .join('\n\n');
          const userPrompt = `${oldDesc}\n\n[新 blockId=${blk.id}]\nQ: ${newQa.q.slice(0, 400)}\nA: ${newQa.a.slice(0, 500)}`;
          const rawRes = await callFastJsonLlm(CONFLICT_SYSTEM_PROMPT, userPrompt, blk.sessionId);
          if (rawRes) {
            const dec = String(rawRes.decision || '').trim().toLowerCase();
            if (dec === 'supersede' || dec === 'coexist' || dec === 'duplicate') {
              const supIds = Array.isArray(rawRes.supersededBlockIds)
                ? rawRes.supersededBlockIds.map(String)
                : [];
              resolved = { decision: dec, supersededBlockIds: supIds };
            }
          }
        }

        if (resolved) {
          verdict = resolved.decision;
          if (resolved.decision === 'duplicate') {
            shouldInsertTriggers = false;
          } else if (resolved.decision === 'supersede') {
            const allowedOld = new Set(collidingBlocks.map((c) => c.blockId));
            const toSupersede = (resolved.supersededBlockIds || []).filter((id) => allowedOld.has(id));
            const finalSup = toSupersede.length ? toSupersede : [collidingBlocks[0].blockId];
            for (const oldId of finalSup) {
              if (markBlockSuperseded(oldId, blk.id)) {
                supersededBlockIds.push(oldId);
              }
            }
          }
        }
      }
    }
  }

  // Clear any previous triggers for this block before inserting new ones
  if (db.kind === 'sqlite' && db.runRaw) {
    db.runRaw("DELETE FROM memoryIndex WHERE blockId = ? AND kind = 'trigger'", blk.id);
  } else {
    const oldTrg = ((db.all('memoryIndex', { blockId: blk.id }) as Array<Record<string, unknown>>) || [])
      .filter((r) => r.kind === 'trigger');
    for (const r of oldTrg) db.delete('memoryIndex', { id: String(r.id) });
  }
  deleteMemoryFtsByBlockAndKind(blk.id, 'trigger');
  vectorSlab.removeByBlockId(blk.id, 'trigger');

  const insertedTriggers: string[] = [];
  const triggerActive = blk.isActive && !blk.supersededBy;
  if (shouldInsertTriggers) {
    for (let i = 0; i < triggers.length; i += 1) {
      const id = `trg:${blk.id}:${i}`;
      const vec = triggerVecs?.[i];
      const packed = vec ? packInt8Vec(vec) : null;
      db.upsert('memoryIndex', {
        id,
        blockId: blk.id,
        sessionId: blk.sessionId,
        kind: 'trigger',
        text: triggers[i],
        isActive: triggerActive ? 1 : 0,
        vec: packed ? packed.blob : null,
        createdAt: blk.createdAt,
      });
      syncMemoryFtsRow(id, blk.id, blk.sessionId, 'trigger', triggers[i], { isNew: true });
      if (packed && modelKey) {
        vectorSlab.upsertSlot({
          indexId: id,
          blockId: blk.id,
          sessionId: blk.sessionId,
          kind: 'trigger',
          createdAt: blk.createdAt,
          isActive: triggerActive,
          modelKey,
          i8: packed.i8,
          scale: packed.scale,
        });
      }
      insertedTriggers.push(triggers[i]);
    }
  }

  setBlockIndexedState(blk.id, 1);
  return {
    blockId: blk.id,
    entities,
    triggers: insertedTriggers,
    supersededBlockIds,
    verdict,
  };
}

/** Run Phase 2 structural extraction on a single completed Block via fast LLM. */
export async function extractBlockStructure(blockId: string): Promise<UpsertStructureResult | null> {
  const blk = getBlock(blockId);
  if (!blk || !blk.isActive || !blk.assistantNodeId) return null;
  const { q, a } = getBlockQaText(blk);
  if (shouldSkipBlockExtraction(q, a)) {
    setBlockIndexedState(blk.id, 2);
    return { blockId: blk.id, entities: [], triggers: [], supersededBlockIds: [] };
  }

  const userPrompt = `[Q]\n${q.slice(0, 1500)}\n\n[A]\n${a.slice(0, 2000)}`;
  const parsed = await callFastJsonLlm(EXTRACT_SYSTEM_PROMPT, userPrompt, blk.sessionId);
  if (!parsed) return null; // Leave `indexed = 0` so future queue run can retry after transient failure

  return upsertBlockStructure({
    blockId: blk.id,
    entities: Array.isArray(parsed.entities) ? parsed.entities.map(String) : [],
    triggers: Array.isArray(parsed.triggers) ? parsed.triggers.map(String) : [],
  });
}

let queueRunning = false;
const scheduledTimers = new Map<string, ReturnType<typeof setTimeout>>();

export function clearStructExtractionTimers(): void {
  for (const t of scheduledTimers.values()) clearTimeout(t);
  scheduledTimers.clear();
}

/** Drain pending `blocks WHERE indexed = 0 AND isActive = 1 AND assistantNodeId IS NOT NULL`. */
export async function runStructExtractionQueue(opts?: {
  sessionId?: string | null;
  limit?: number;
}): Promise<{ processed: number; skipped: number; entitiesAdded: number; triggersAdded: number; superseded: number }> {
  const cfg = getConfig();
  if (!cfg.apiKey) return { processed: 0, skipped: 0, entitiesAdded: 0, triggersAdded: 0, superseded: 0 };
  if (queueRunning) return { processed: 0, skipped: 0, entitiesAdded: 0, triggersAdded: 0, superseded: 0 };

  queueRunning = true;
  const limit = Math.max(1, Math.min(50, opts?.limit ?? 8));
  let processed = 0;
  let skipped = 0;
  let entitiesAdded = 0;
  let triggersAdded = 0;
  let superseded = 0;

  try {
    const db = getDb();
    let pendingIds: string[] = [];
    if (db.kind === 'sqlite' && db.queryRaw) {
      const rows = opts?.sessionId
        ? (db.queryRaw(
            'SELECT id FROM blocks WHERE sessionId = ? AND indexed = 0 AND isActive = 1 AND assistantNodeId IS NOT NULL ORDER BY createdAt ASC LIMIT ?',
            opts.sessionId,
            limit,
          ) as Array<{ id: string }>)
        : (db.queryRaw(
            'SELECT id FROM blocks WHERE indexed = 0 AND isActive = 1 AND assistantNodeId IS NOT NULL ORDER BY createdAt ASC LIMIT ?',
            limit,
          ) as Array<{ id: string }>);
      pendingIds = rows.map((r) => r.id);
    } else {
      const all = (db.all('blocks') as Array<Record<string, unknown>>) || [];
      pendingIds = all
        .filter((b) =>
          Number(b.indexed || 0) === 0
          && b.isActive !== 0
          && b.isActive !== false
          && !!b.assistantNodeId
          && (!opts?.sessionId || b.sessionId === opts.sessionId),
        )
        .sort((a, b) => Number(a.createdAt || 0) - Number(b.createdAt || 0))
        .slice(0, limit)
        .map((b) => String(b.id));
    }

    for (const bid of pendingIds) {
      const res = await extractBlockStructure(bid);
      if (!res) continue;
      const fresh = getBlock(bid);
      if (fresh?.indexed === 2) {
        skipped += 1;
      } else {
        processed += 1;
        entitiesAdded += res.entities.length;
        triggersAdded += res.triggers.length;
        superseded += res.supersededBlockIds.length;
      }
    }
  } finally {
    queueRunning = false;
  }

  return { processed, skipped, entitiesAdded, triggersAdded, superseded };
}

/** Debounced background scheduling after an assistant turn lands. */
export function scheduleStructExtraction(sessionId: string, delayMs = 3_000): void {
  const cfg = getConfig();
  if (!cfg.apiKey || cfg.structAutoExtract === false) return;
  if (!sessionId) return;
  const prev = scheduledTimers.get(sessionId);
  if (prev) clearTimeout(prev);
  const timer = setTimeout(() => {
    scheduledTimers.delete(sessionId);
    void runStructExtractionQueue({ sessionId, limit: 6 }).catch(() => {});
  }, delayMs);
  timer.unref?.();
  scheduledTimers.set(sessionId, timer);
}

// Wire into `search-index.ts` completion hook so completed blocks automatically enqueue extraction
registerBlockCompletedHook((sid) => scheduleStructExtraction(sid));
