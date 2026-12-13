/**
 * Unified `<200ms` deterministic turn recall & isomorphic JSON payload assembler (CONTRACT-V2 §2 & §4.2–4.3).
 *
 * Replaces `rag-recall.ts`, `agentic-recall.ts`, and `evidence-renderer.ts`:
 *   1. Excludes `visibleBlockIds` (current active window's own blocks ∪ `turnRecalls` already-injected blocks);
 *   2. Runs Trigger, Content, and Entity/Timeline channels in parallel (0 LLM calls);
 *   3. Allocates deterministic priority budgets (Trigger > Content > Entity/Timeline);
 *   4. Applies exact per-side truncation (`false | 'q' | 'a' | 'qa'`) without leaking internal retrieval metadata;
 *   5. Sorts chronologically (`createdAt ASC`) and emits the strict 7-field `TurnMemoryContextPayload`.
 */
import { getSession } from './host.js';
import { formatDateYmd } from './tokenizer.js';
import {
  formatMemoryContextEnvelope,
  getBlock,
  getBlocksBatch,
  listBlockAttachmentsBatch,
  listTimelineBlocks,
} from './block-store.js';
import { extractNodeFirstImage } from './search-index.js';
import { computeBlockFeedbackSignals } from './feedback-store.js';
import { buildRecallFeatureVector, scoreCandidateWithLearner } from './neural-ranker.js';
import {
  getQueryVector,
  parseDateEndMs,
  parseDateStartMs,
  searchContentChannel,
  searchEntityChannel,
  searchTriggerChannel,
} from './search.js';
import type {
  BlockRecord,
  BlockTruncatedPart,
  ChatNode,
  InjectedAttachmentRef,
  InjectedMemoryBlock,
  RecallChannel,
  RecallDebugHit,
  RecallExposureSnapshot,
  RecallItem,
  TurnMemoryContextPayload,
} from './types.js';

const DEFAULT_MAX_BLOCKS = 8;
const DEFAULT_MAX_TOTAL_CHARS = 8_000;
const MAX_TRIGGER_BLOCKS = 3;

const WORD_NUM: Record<string, number> = {
  a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10,
  一: 1, 两: 2, 二: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9, 十: 10,
};

function parseSmallCount(raw: string): number {
  const s = String(raw || '').trim().toLowerCase();
  if (/^\d+$/.test(s)) return Number(s);
  return WORD_NUM[s] || 0;
}

/** Zero-LLM Chinese/English relative temporal window parser with safe boundary padding. */
export function parseTemporalWindow(query: string, nowMs = Date.now()): { dateFrom: string; dateTo: string } {
  const q = String(query || '').toLowerCase();
  const dayMs = 86_400_000;
  if (!Number.isFinite(nowMs) || nowMs <= 0) return { dateFrom: '', dateTo: '' };

  let lookbackDays = 0;
  if (/(?:最近|过去|近)(?:两|2)周|\b(?:past|last)\s+(?:two|2)\s+weeks?\b/.test(q)) lookbackDays = 21;
  else if (/(?:上周|最近一周|过去一周|近一周)|\b(?:past|last)\s+week\b/.test(q)) lookbackDays = 14;
  else if (/(?:最近|过去|近)(?:三|3)周|\b(?:past|last)\s+(?:three|3)\s+weeks?\b/.test(q)) lookbackDays = 28;
  else if (/(?:上个月|最近一个月|过去一个月|近一个月|上月)|\b(?:past|last)\s+month\b/.test(q)) lookbackDays = 40;
  else if (/(?:最近|过去|近)(?:两|2)个月|\b(?:past|last)\s+(?:two|2)\s+months?\b/.test(q)) lookbackDays = 70;
  else if (/(?:最近|过去|近)(?:几|三|3)个月|\b(?:past|last)\s+(?:few|several|three|3)\s+months?\b/.test(q)) lookbackDays = 105;
  else if (/(?:今年以来|今年内|今年|去年至今)|\b(?:this|past|last)\s+year\b|\bsince\s+the\s+start\s+of\s+the\s+year\b/.test(q)) lookbackDays = 380;

  const zhDays = q.match(/(?:最近|过去|近)\s*(\d+)\s*天/);
  const enDays = q.match(/\b(?:past|last)\s+(\d+)\s+days?\b/);
  const zhMonths = q.match(/(?:最近|过去|近)\s*(\d+)\s*个月/);
  const enMonths = q.match(/\b(?:past|last)\s+(\d+)\s+months?\b/);
  if (zhDays) lookbackDays = Math.min(400, Number(zhDays[1]) + 7);
  else if (enDays) lookbackDays = Math.min(400, Number(enDays[1]) + 7);
  else if (zhMonths) lookbackDays = Math.min(400, Number(zhMonths[1]) * 31 + 7);
  else if (enMonths) lookbackDays = Math.min(400, Number(enMonths[1]) * 31 + 7);

  if (lookbackDays > 0) {
    return {
      dateFrom: formatDateYmd(nowMs - lookbackDays * dayMs),
      dateTo: formatDateYmd(nowMs + 2 * dayMs),
    };
  }

  let centerDaysAgo = 0;
  let padDays = 10;
  const enAgo = q.match(/\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(days?|weeks?|months?)\s+ago\b/);
  const zhAgo = q.match(/(\d+|一|两|二|三|四|五|六|七|八|九|十)\s*(天|周|星期|个月)前/);
  if (enAgo) {
    const n = parseSmallCount(enAgo[1]);
    if (n > 0) {
      if (enAgo[2].startsWith('day')) { centerDaysAgo = n; padDays = 10; }
      else if (enAgo[2].startsWith('week')) { centerDaysAgo = n * 7; padDays = 10; }
      else { centerDaysAgo = n * 30; padDays = 18; }
    }
  } else if (zhAgo) {
    const n = parseSmallCount(zhAgo[1]);
    if (n > 0) {
      if (zhAgo[2] === '天') { centerDaysAgo = n; padDays = 10; }
      else if (zhAgo[2] === '周' || zhAgo[2] === '星期') { centerDaysAgo = n * 7; padDays = 10; }
      else { centerDaysAgo = n * 30; padDays = 18; }
    }
  } else if (/\byesterday\b|昨天/.test(q)) {
    centerDaysAgo = 1;
    padDays = 7;
  } else if (/\bday\s+before\s+yesterday\b|前天/.test(q)) {
    centerDaysAgo = 2;
    padDays = 7;
  } else if (/\blast\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend)\b|上周[一二三四五六日天]/.test(q)) {
    centerDaysAgo = 5;
    padDays = 10;
  }

  if (centerDaysAgo > 0) {
    const fromMs = nowMs - Math.min(420, centerDaysAgo + padDays) * dayMs;
    const toMs = Math.min(nowMs + 2 * dayMs, nowMs - Math.max(0, centerDaysAgo - padDays) * dayMs + 2 * dayMs);
    return {
      dateFrom: formatDateYmd(fromMs),
      dateTo: formatDateYmd(toMs),
    };
  }
  return { dateFrom: '', dateTo: '' };
}

/** Detect whether the user explicitly asks about history/evolution/previous versions (admits `superseded` blocks). */
export function hasEvolutionIntent(query: string): boolean {
  const q = String(query || '');
  return /(?:之前为什么|以前用的|最初|最早|历史演变|演变|改过哪些|以前是什么|旧版|原本|previously|originally|used to|history of|changed from|before we switched)/i.test(q);
}

/** Centered slice around `hitSnippet` (40% before + 60% after) for `content` channel hits. */
function sliceCentered(fullText: string, hitSnippet: string | undefined, budget: number): { text: string; truncated: boolean } {
  if (fullText.length <= budget) return { text: fullText, truncated: false };
  const safeBudget = Math.max(40, budget);
  const probe = String(hitSnippet || '').trim().slice(0, 80);
  let anchor = probe.length >= 10 ? fullText.indexOf(probe) : -1;
  if (anchor < 0 && probe.length >= 20) anchor = fullText.indexOf(probe.slice(0, 20));
  if (anchor >= 0) {
    const before = Math.floor(safeBudget * 0.4);
    let start = Math.max(0, anchor - before);
    let end = Math.min(fullText.length, start + safeBudget);
    if (end - start < safeBudget && start > 0) start = Math.max(0, end - safeBudget);
    return {
      text: `${start > 0 ? '…' : ''}${fullText.slice(start, end).trim()}${end < fullText.length ? '…' : ''}`,
      truncated: true,
    };
  }
  return sliceHeadTail(fullText, safeBudget);
}

/** Head+tail slice (55% head + 45% tail) so conclusions at the end of long answers are preserved. */
function sliceHeadTail(fullText: string, budget: number): { text: string; truncated: boolean } {
  if (fullText.length <= budget) return { text: fullText, truncated: false };
  const safeBudget = Math.max(40, budget);
  const head = Math.floor(safeBudget * 0.55);
  const tail = Math.max(20, safeBudget - head - 3);
  return {
    text: `${fullText.slice(0, head).trim()}…${fullText.slice(-tail).trim()}`,
    truncated: true,
  };
}

function truncateBlockQa(
  qText: string,
  aText: string,
  budget: number,
  hitSnippet?: string,
): { q: string; a: string; truncated: BlockTruncatedPart } {
  const total = qText.length + aText.length;
  if (total <= budget) {
    return { q: qText, a: aText, truncated: false };
  }

  // Allocate budget fairly: preserve Q up to 35% of budget (min 80 chars when Q exists), rest to A
  let qBudget = qText.length;
  let aBudget = aText.length;
  if (qText && aText) {
    const maxQ = Math.max(80, Math.floor(budget * 0.35));
    qBudget = Math.min(qText.length, maxQ);
    aBudget = Math.max(80, budget - qBudget);
    if (aText.length < aBudget) {
      qBudget = Math.min(qText.length, budget - aText.length);
      aBudget = aText.length;
    }
  } else if (qText) {
    qBudget = budget;
    aBudget = 0;
  } else {
    qBudget = 0;
    aBudget = budget;
  }

  const qRes = hitSnippet ? sliceCentered(qText, hitSnippet, qBudget) : sliceHeadTail(qText, qBudget);
  const aRes = hitSnippet ? sliceCentered(aText, hitSnippet, aBudget) : sliceHeadTail(aText, aBudget);
  const truncated: BlockTruncatedPart =
    qRes.truncated && aRes.truncated ? 'qa' : qRes.truncated ? 'q' : aRes.truncated ? 'a' : false;
  return { q: qRes.text, a: aRes.text, truncated };
}

export interface TurnRecallOptions {
  query: string;
  /** Optional inline image data URI / URL attached to the current user query (multimodal Qwen3-VL). */
  queryImage?: string | null;
  /** Unified exclusion set (`visibleBlockIds = ownWindowBlockIds ∪ recalledWindowBlockIds`). */
  excludeBlockIds?: ReadonlySet<string> | null;
  /** Optional fast-path session skip when current session has no compaction watermark. */
  excludeSessionId?: string | null;
  /** Optional strict fail-closed session scope. */
  allowedSessionIds?: ReadonlySet<string> | null;
  explicitEntity?: string | null;
  dateFrom?: string | null;
  dateTo?: string | null;
  includeSuperseded?: boolean;
  maxBlocks?: number;
  maxTotalChars?: number;
  useRerank?: boolean;
  nowMs?: number;
  signal?: AbortSignal;
}

export interface TurnRecallResult {
  payload: TurnMemoryContextPayload | null;
  promptBlock: string;
  blockIds: string[];
  items: RecallItem[];
  /** Internal debugging/evaluation attribution — NEVER injected into the main LLM prompt. */
  debugHits: RecallDebugHit[];
  /** Frozen 16-dim feature snapshots for `memoryFeedback` exposure logging. */
  exposureSnapshots: RecallExposureSnapshot[];
  /** Query embedding computed for this turn (reused by feedback store & FN probe with 0 extra calls). */
  queryVec: Float32Array | null;
  /** Active continual learning tier/model used for scoring. */
  learnerModel: 'baseline' | 'linear_bayes' | 'residual_mlp';
  usedVector: boolean;
  usedRerank: boolean;
}

interface CandidateMeta {
  block: BlockRecord;
  priority: 1 | 2 | 3; // 1=trigger, 2=content, 3=entity/timeline
  score: number;
  baseScore: number;
  learnedScore: number;
  calibrated: boolean;
  ucbBonus: number;
  passedGate: boolean;
  channels: Set<RecallChannel>;
  triggerScore?: number;
  triggerLexCov?: number;
  contentScore?: number;
  vecSim?: number;
  vecS2?: number;
  bm25?: number;
  lexCoverage?: number;
  strictHit?: boolean;
  rrfScore?: number;
  rerankScore?: number;
  reranked?: boolean;
  matchType: RecallItem['matchType'];
  hitSnippet?: string;
  matchedEntity?: string;
  entityDfRatio?: number;
  utilityQ: number;
  protoContrast: number;
  features: number[];
}

function computeDeterministicBaseScore(c: CandidateMeta): number {
  if (c.priority === 1) {
    return Math.min(0.98, Math.max(0.55, c.triggerScore ?? c.score));
  }
  if (c.priority === 2) {
    if (c.reranked && typeof c.rerankScore === 'number') {
      return Math.min(0.98, Math.max(0.05, c.rerankScore));
    }
    const raw = (c.vecSim || 0) * 0.65 + (c.lexCoverage || 0) * 0.35 + (c.strictHit ? 0.12 : 0);
    return Math.min(0.92, Math.max(0.15, raw));
  }
  return Math.min(0.75, Math.max(0.35, 0.50 + 0.15 * (1 - (c.entityDfRatio ?? 0.2))));
}

/**
 * Compute an approximate 16-dim feature vector for a block rescued by `MEMORY_TOOLS` (FN Probe).
 */
export function buildBlockFeatureForRescue(
  blockId: string,
  queryVec?: Float32Array | null,
  nowMs = Date.now(),
): { features: number[]; baseScore: number } | null {
  const blk = getBlock(blockId);
  if (!blk) return null;
  const sess = getSession(blk.sessionId);
  const nodeById = new Map<string, ChatNode>();
  for (const n of sess?.nodes || []) nodeById.set(n.id, n);
  const qLen = blk.userNodeId ? String(nodeById.get(blk.userNodeId)?.content || '').length : 0;
  const aLen = blk.assistantNodeId ? String(nodeById.get(blk.assistantNodeId)?.content || '').length : 0;
  const atts = listBlockAttachmentsBatch([blockId]).get(blockId) || [];
  const fb = computeBlockFeedbackSignals([blockId], queryVec, nowMs).get(blockId);
  const ageDays = Math.max(0, (nowMs - (blk.createdAt || nowMs)) / 86_400_000);
  const features = buildRecallFeatureVector({
    ageDays,
    hasAttachments: atts.length > 0,
    qaChars: qLen + aLen,
    utilityQ: fb?.utilityQ || 0,
    protoContrast: fb?.protoContrast || 0,
  });
  return { features, baseScore: 0.25 };
}

/**
 * Single unified deterministic turn recall (`<200ms`, 0 LLM calls).
 * Runs Trigger + Content + Entity/Timeline in parallel, deduplicates against `excludeBlockIds`,
 * allocates priority budgets, and returns the strict 7-field JSON `TurnMemoryContextPayload`.
 */
export async function recallForTurn(opts: TurnRecallOptions): Promise<TurnRecallResult> {
  const q = String(opts.query || '').trim();
  const empty: TurnRecallResult = {
    payload: null,
    promptBlock: '',
    blockIds: [],
    items: [],
    debugHits: [],
    exposureSnapshots: [],
    queryVec: null,
    learnerModel: 'baseline',
    usedVector: false,
    usedRerank: false,
  };
  if (!q) return empty;
  if (opts.allowedSessionIds && opts.allowedSessionIds.size === 0) return empty;

  const nowMs = opts.nowMs ?? Date.now();
  const maxBlocks = Math.max(1, Math.min(20, opts.maxBlocks ?? DEFAULT_MAX_BLOCKS));
  const maxTotalChars = Math.max(800, Math.min(24_000, opts.maxTotalChars ?? DEFAULT_MAX_TOTAL_CHARS));
  const includeSuperseded = opts.includeSuperseded === true || hasEvolutionIntent(q);

  // Resolve temporal window (explicit params take precedence over query parser)
  const parsedWin = (!opts.dateFrom && !opts.dateTo)
    ? parseTemporalWindow(q, nowMs)
    : { dateFrom: '', dateTo: '' };
  const dateFrom = opts.dateFrom || parsedWin.dateFrom || null;
  const dateTo = opts.dateTo || parsedWin.dateTo || null;
  const dateFromTs = parseDateStartMs(dateFrom);
  const dateToTs = parseDateEndMs(dateTo);

  // Single embedding call (multimodal when queryImage is attached + VL model active)
  const queryVec = await getQueryVector(q, opts.signal, opts.queryImage);

  const [triggerHits, contentRes, entityRes] = await Promise.all([
    Promise.resolve(
      searchTriggerChannel(q, queryVec, {
        limit: MAX_TRIGGER_BLOCKS,
        excludeBlockIds: opts.excludeBlockIds,
        excludeSessionId: opts.excludeSessionId,
        allowedSessionIds: opts.allowedSessionIds,
        dateFromTs,
        dateToTs,
      }),
    ),
    searchContentChannel(q, queryVec, {
      limit: maxBlocks + 4,
      excludeBlockIds: opts.excludeBlockIds,
      excludeSessionId: opts.excludeSessionId,
      allowedSessionIds: opts.allowedSessionIds,
      dateFromTs,
      dateToTs,
      useRerank: opts.useRerank,
      applyGate: true,
      queryImage: opts.queryImage,
      signal: opts.signal,
    }),
    Promise.resolve(
      searchEntityChannel(q, {
        explicitEntity: opts.explicitEntity,
        limit: maxBlocks + 4,
        maxPerSession: 2,
        excludeBlockIds: opts.excludeBlockIds,
        excludeSessionId: opts.excludeSessionId,
        allowedSessionIds: opts.allowedSessionIds,
        dateFromTs,
        dateToTs,
      }),
    ),
  ]);

  // Optional native timeline fallback when an explicit date window was parsed and no hits landed yet
  const timelineIds: string[] = [];
  if ((dateFrom || dateTo) && !triggerHits.length && !contentRes.hits.length && !entityRes.hits.length) {
    const tl = listTimelineBlocks({
      dateFrom,
      dateTo,
      includeSuperseded,
      order: 'desc',
      limit: Math.min(6, maxBlocks),
      excludeBlockIds: opts.excludeBlockIds,
      excludeSessionId: opts.excludeSessionId,
      allowedSessionIds: opts.allowedSessionIds,
    });
    for (const e of tl) timelineIds.push(e.blockId);
  }

  const allIds = [
    ...triggerHits.map((h) => h.blockId),
    ...contentRes.hits.map((h) => h.blockId),
    ...entityRes.hits.map((h) => h.blockId),
    ...timelineIds,
  ];
  if (!allIds.length) {
    return { ...empty, queryVec, usedVector: contentRes.usedVector, usedRerank: contentRes.usedRerank };
  }

  const blockMap = getBlocksBatch(allIds);
  const candidates = new Map<string, CandidateMeta>();

  const admitBlock = (blockId: string): BlockRecord | null => {
    const blk = blockMap.get(blockId);
    if (!blk || !blk.isActive) return null;
    if (!includeSuperseded && blk.supersededBy) return null;
    if (opts.excludeBlockIds && opts.excludeBlockIds.has(blk.id)) return null;
    return blk;
  };

  // Priority 1: Trigger channel (implicit constraints / preferences / lessons learned)
  for (const th of triggerHits) {
    const blk = admitBlock(th.blockId);
    if (!blk) continue;
    candidates.set(blk.id, {
      block: blk,
      priority: 1,
      score: th.score,
      baseScore: th.score,
      learnedScore: th.score,
      calibrated: false,
      ucbBonus: 0,
      passedGate: true,
      channels: new Set(['trigger']),
      triggerScore: th.vecSim > 0 ? th.vecSim : th.score,
      triggerLexCov: th.lexCoverage,
      matchType: 'trigger',
      utilityQ: 0,
      protoContrast: 0,
      features: [],
    });
  }

  // Priority 2: Content channel (direct hybrid + reranked hits)
  for (const ch of contentRes.hits) {
    const blk = admitBlock(ch.blockId);
    if (!blk) continue;
    const prev = candidates.get(blk.id);
    if (prev) {
      prev.channels.add('content');
      prev.contentScore = ch.score;
      prev.vecSim = ch.vecSim;
      prev.vecS2 = ch.vecS2;
      prev.bm25 = ch.bm25;
      prev.lexCoverage = ch.lexCoverage;
      prev.strictHit = ch.strictHit;
      prev.rrfScore = ch.rrfScore;
      prev.rerankScore = ch.rerankScore;
      prev.reranked = ch.reranked;
      prev.hitSnippet = ch.hitText;
    } else {
      const sc = ch.reranked ? (ch.rerankScore ?? ch.score) : ch.score;
      candidates.set(blk.id, {
        block: blk,
        priority: 2,
        score: sc,
        baseScore: sc,
        learnedScore: sc,
        calibrated: false,
        ucbBonus: 0,
        passedGate: true,
        channels: new Set(['content']),
        contentScore: ch.score,
        vecSim: ch.vecSim,
        vecS2: ch.vecS2,
        bm25: ch.bm25,
        lexCoverage: ch.lexCoverage,
        strictHit: ch.strictHit,
        rrfScore: ch.rrfScore,
        rerankScore: ch.rerankScore,
        reranked: ch.reranked,
        matchType: ch.matchType,
        hitSnippet: ch.hitText,
        utilityQ: 0,
        protoContrast: 0,
        features: [],
      });
    }
  }

  // Priority 3: Entity / Timeline channel (cross-session enumeration & temporal lookup)
  for (const eh of entityRes.hits) {
    const blk = admitBlock(eh.blockId);
    if (!blk) continue;
    const prev = candidates.get(blk.id);
    if (prev) {
      prev.channels.add('entity');
      prev.matchedEntity = eh.entity;
      prev.entityDfRatio = eh.dfRatio;
    } else {
      candidates.set(blk.id, {
        block: blk,
        priority: 3,
        score: eh.createdAt / 1e15,
        baseScore: 0.5,
        learnedScore: 0.5,
        calibrated: false,
        ucbBonus: 0,
        passedGate: true,
        channels: new Set(['entity']),
        matchType: 'entity',
        matchedEntity: eh.entity,
        entityDfRatio: eh.dfRatio,
        utilityQ: 0,
        protoContrast: 0,
        features: [],
      });
    }
  }

  for (const tid of timelineIds) {
    const blk = admitBlock(tid);
    if (!blk || candidates.has(blk.id)) continue;
    candidates.set(blk.id, {
      block: blk,
      priority: 3,
      score: blk.createdAt / 1e15,
      baseScore: 0.5,
      learnedScore: 0.5,
      calibrated: false,
      ucbBonus: 0,
      passedGate: true,
      channels: new Set(['timeline']),
      matchType: 'timeline',
      utilityQ: 0,
      protoContrast: 0,
      features: [],
    });
  }

  if (!candidates.size) {
    return { ...empty, queryVec, usedVector: contentRes.usedVector, usedRerank: contentRes.usedRerank };
  }

  // Load QA cache, attachments, and Layer 0 MemRL/prototype signals once for the entire candidate pool
  const sessCache = new Map<string, { title: string; nodeById: Map<string, ChatNode> }>();
  const getQa = (blk: BlockRecord) => {
    let view = sessCache.get(blk.sessionId);
    if (!view) {
      const s = getSession(blk.sessionId);
      const nodeById = new Map<string, ChatNode>();
      for (const n of s?.nodes || []) nodeById.set(n.id, n);
      view = { title: s?.title || '新对话', nodeById };
      sessCache.set(blk.sessionId, view);
    }
    const uNode = blk.userNodeId ? view.nodeById.get(blk.userNodeId) : undefined;
    const aNode = blk.assistantNodeId ? view.nodeById.get(blk.assistantNodeId) : undefined;
    return {
      sessionTitle: view.title,
      q: uNode ? String(uNode.content || '').trim() : '',
      a: aNode ? String(aNode.content || '').trim() : '',
      hasImage: !!extractNodeFirstImage(uNode),
    };
  };

  const candIds = [...candidates.keys()];
  const attMapAll = listBlockAttachmentsBatch(candIds);
  const fbSignals = computeBlockFeedbackSignals(candIds, queryVec, nowMs);
  let learnerModel: 'baseline' | 'linear_bayes' | 'residual_mlp' = 'baseline';
  let activeGateThreshold = 0;

  for (const c of candidates.values()) {
    const qa = getQa(c.block);
    const sig = fbSignals.get(c.block.id);
    const atts = attMapAll.get(c.block.id) || [];
    const ageDays = Math.max(0, (nowMs - (c.block.createdAt || nowMs)) / 86_400_000);
    c.utilityQ = sig?.utilityQ || 0;
    c.protoContrast = sig?.protoContrast || 0;
    c.baseScore = computeDeterministicBaseScore(c);
    c.features = buildRecallFeatureVector({
      triggerSim: c.triggerScore || 0,
      triggerLexCov: c.triggerLexCov || 0,
      contentVecS1: c.vecSim || 0,
      contentVecS2: c.vecS2 || 0,
      bm25: c.bm25 || 0,
      lexCoverage: c.lexCoverage || 0,
      strictHit: !!c.strictHit,
      rrfScore: c.rrfScore || 0,
      hasRerank: !!c.reranked,
      rerankScore: c.rerankScore || 0,
      entityHit: c.channels.has('entity'),
      entityDfRatio: c.entityDfRatio || 0,
      channelCount: c.channels.size,
      ageDays,
      hasAttachments: atts.length > 0 || qa.hasImage,
      qaChars: qa.q.length + qa.a.length,
      utilityQ: c.utilityQ,
      protoContrast: c.protoContrast,
    });

    const scored = scoreCandidateWithLearner(c.baseScore, c.features);
    c.learnedScore = scored.score;
    c.calibrated = scored.calibrated;
    c.ucbBonus = scored.ucbBonus;
    c.passedGate = scored.passedGate;
    learnerModel = scored.activeModel;
    activeGateThreshold = scored.gateThreshold;
    if (learnerModel !== 'baseline') {
      c.score = scored.score;
    }
  }

  let selected: CandidateMeta[] = [];
  if (learnerModel === 'baseline') {
    // Tier 0 / Cold Start: deterministic v2 priority tiers with gentle Layer 0 MemRL/prototype tie-breaking
    const p1 = [...candidates.values()].filter((c) => c.priority === 1).sort((a, b) => b.learnedScore - a.learnedScore).slice(0, MAX_TRIGGER_BLOCKS);
    const p2 = [...candidates.values()].filter((c) => c.priority === 2).sort((a, b) => b.learnedScore - a.learnedScore);
    const p3 = [...candidates.values()].filter((c) => c.priority === 3).sort((a, b) => (b.learnedScore - a.learnedScore) || (b.block.createdAt - a.block.createdAt));

    selected = [...p1];
    for (const c of p2) {
      if (selected.length >= maxBlocks) break;
      selected.push(c);
    }
    for (const c of p3) {
      if (selected.length >= maxBlocks) break;
      selected.push(c);
    }
  } else {
    // Tier 1 / Tier 2 promoted learner: rank by calibrated posterior probability & apply learned gate
    const admitted = [...candidates.values()]
      .filter((c) => c.passedGate)
      .sort((a, b) => b.learnedScore - a.learnedScore);
    const filtered = [...candidates.values()]
      .filter((c) => !c.passedGate)
      .sort((a, b) => (b.learnedScore + b.ucbBonus) - (a.learnedScore + a.ucbBonus));

    selected = admitted.slice(0, maxBlocks);
    // Bounded single-slot UCB exploration: admit at most 1 borderline uncertain candidate if budget remains
    if (selected.length < maxBlocks && filtered.length > 0) {
      const probe = filtered[0];
      if (probe.learnedScore + probe.ucbBonus >= Math.max(0.2, activeGateThreshold * 0.85)) {
        selected.push(probe);
      }
    }
  }

  const selectedIds = new Set(selected.map((c) => c.block.id));
  const exposureSnapshots: RecallExposureSnapshot[] = [...candidates.values()]
    .sort((a, b) => b.learnedScore - a.learnedScore)
    .slice(0, Math.max(maxBlocks + 4, 12))
    .map((c) => ({
      blockId: c.block.id,
      sessionId: c.block.sessionId,
      baseScore: Number(c.baseScore.toFixed(4)),
      features: c.features,
      injected: selectedIds.has(c.block.id),
    }));

  if (!selected.length) {
    return {
      ...empty,
      exposureSnapshots,
      queryVec,
      learnerModel,
      usedVector: contentRes.usedVector,
      usedRerank: contentRes.usedRerank,
    };
  }

  // Allocate character budgets by priority tier
  const budgetByBlock = new Map<string, number>();
  let remainingChars = maxTotalChars;
  const totalCount = selected.length;
  for (let i = 0; i < selected.length; i += 1) {
    const c = selected[i];
    const leftCount = totalCount - i;
    const qa = getQa(c.block);
    const naturalLen = qa.q.length + qa.a.length;
    let cap: number;
    if (c.priority === 1) {
      cap = Math.min(naturalLen, Math.max(1200, Math.floor(remainingChars / Math.max(1, leftCount)) + 400));
    } else if (c.priority === 2) {
      cap = Math.min(naturalLen, Math.max(900, Math.floor(remainingChars / Math.max(1, leftCount))));
    } else {
      const isCompactFold = selected.filter((x) => x.priority === 3).length > 3 && i >= totalCount - 3;
      cap = isCompactFold
        ? Math.min(naturalLen, 260)
        : Math.min(naturalLen, Math.max(240, Math.floor(remainingChars / Math.max(1, leftCount))));
    }
    cap = Math.max(160, Math.min(cap, Math.max(160, remainingChars)));
    budgetByBlock.set(c.block.id, cap);
    remainingChars = Math.max(0, remainingChars - Math.min(naturalLen, cap));
  }

  // Sort final injected blocks chronologically (OLD -> NEW)
  const chronological = [...selected].sort((a, b) => a.block.createdAt - b.block.createdAt);

  const blocks: InjectedMemoryBlock[] = [];
  const items: RecallItem[] = [];
  const debugHits: RecallDebugHit[] = [];

  for (const c of chronological) {
    const qa = getQa(c.block);
    const budget = budgetByBlock.get(c.block.id) ?? 1200;
    const clipped = truncateBlockQa(qa.q, qa.a, budget, c.hitSnippet);
    const attachments: InjectedAttachmentRef[] = (attMapAll.get(c.block.id) || []).map((a) => ({
      attachmentId: a.id,
      kind: a.kind,
      title: a.title,
    }));
    const date = formatDateYmd(c.block.createdAt) || '';
    const status = c.block.supersededBy ? `superseded_by:${c.block.supersededBy}` : 'active';

    blocks.push({
      blockId: c.block.id,
      date,
      status,
      q: clipped.q,
      a: clipped.a,
      truncated: clipped.truncated,
      attachments,
    });

    items.push({
      blockId: c.block.id,
      sessionId: c.block.sessionId,
      sessionTitle: qa.sessionTitle,
      nodeId: c.block.assistantNodeId || c.block.userNodeId,
      snippet: (clipped.q || clipped.a).replace(/\s+/g, ' ').slice(0, 140),
      score: Number(c.learnedScore.toFixed(4)),
      baseScore: Number(c.baseScore.toFixed(4)),
      learnedScore: Number(c.learnedScore.toFixed(4)),
      calibrated: c.calibrated || undefined,
      utilityQ: c.utilityQ !== 0 ? Number(c.utilityQ.toFixed(3)) : undefined,
      hasImage: qa.hasImage || undefined,
      attachmentsCount: attachments.length || undefined,
      matchType: c.matchType,
      sourceDate: date,
      sourceCreatedAt: c.block.createdAt,
      reranked: c.reranked || undefined,
      rerankScore: c.rerankScore,
      supersededBy: c.block.supersededBy,
    });

    debugHits.push({
      blockId: c.block.id,
      sessionId: c.block.sessionId,
      channels: [...c.channels],
      baseScore: Number(c.baseScore.toFixed(4)),
      learnedScore: Number(c.learnedScore.toFixed(4)),
      utilityQ: Number(c.utilityQ.toFixed(3)),
      protoContrast: Number(c.protoContrast.toFixed(3)),
      features: c.features,
      ...(c.triggerScore !== undefined ? { triggerScore: c.triggerScore } : {}),
      ...(c.contentScore !== undefined ? { contentScore: c.contentScore } : {}),
      ...(c.rerankScore !== undefined ? { rerankScore: c.rerankScore } : {}),
      ...(c.matchedEntity ? { matchedEntity: c.matchedEntity } : {}),
    });
  }

  const payload: TurnMemoryContextPayload = {
    fetch: {
      truncatedBlock: 'memory_read_block(blockId)',
      attachment: 'memory_read_attachment(attachmentId)',
    },
    blocks,
  };

  return {
    payload,
    promptBlock: formatMemoryContextEnvelope(payload),
    blockIds: blocks.map((b) => b.blockId),
    items,
    debugHits,
    exposureSnapshots,
    queryVec,
    learnerModel,
    usedVector: contentRes.usedVector,
    usedRerank: contentRes.usedRerank,
  };
}
