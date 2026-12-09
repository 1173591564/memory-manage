/**
 * Q1-A1-Q2（按需升级五元组 {Q1, A1, Q2, A2, Q3}）在线记忆效用学习器（mvp-4 Phase 4）。
 *
 * 核心设计不变式：
 *   1. 零阻断、零盲扫：主对话回复完成后仅登记当轮注入的 blockId/factId 轨迹；
 *      当用户发出下一轮 Q2 时，先走零成本规则门控（`classifyFollowupSignal`）：
 *      - 明显换话题且无反馈词 → 直接 `skip`（0 LLM 开销）；
 *      - 明确纠错/肯定/顺接 → 立即异步评判三元组 `{Q1, A1, Q2}`；
 *      - 模糊短追问（如「为什么？」「还有吗？」）→ 暂缓至五元组 `{Q1, A1, Q2, A2, Q3}` 再打分；
 *   2. 严格有界 EMA：效用偏置 `Q_k ∈ [-1, 1]`，学习率 `α = 0.25`，单次失误不会把记忆永久打死；
 *      连续 3 次被召回却无贡献（`r = 0`）触发轻度 hub 噪音冷却（`-0.08`），有效抑制高频泛化块霸榜；
 *   3. 排序安全天花板：在 `search.ts` 与 `user-profile.ts` 中分别限制在 RRF `±12%`、Rerank `±0.06`、
 *      L1 画像 `±0.05`，且正偏置严守原始语义底线，绝不穿透假前提拒答门控。
 */
import { getBlock, updateBlockUtility } from './block-store.js';
import { getConfig, getDb, getSession, pathOf, recordUsage } from './host.js';
import { parseSearchQuery } from './tokenizer.js';
import { updateProfileFactUtility } from './user-profile.js';
import { extractJsonObject, isDeepSeekModel, resolveEndpointUrl } from './utils.js';

export const UTILITY_EMA_ALPHA = 0.25;
export const UTILITY_MIN = -1.0;
export const UTILITY_MAX = 1.0;
export const HUB_NOISE_THRESHOLD = 3;
export const LAMBDA_RRF = 0.12;
export const LAMBDA_RERANK = 0.06;
export const LAMBDA_PROFILE = 0.05;

const MAX_PENDING_SESSIONS = 128;
const MAX_ITEMS_TO_JUDGE = 8;
const FEEDBACK_TIMEOUT_MS = 12_000;

export type FollowupSignalClass = 'skip' | 'evaluate_3tuple' | 'defer_5tuple';

export interface RecalledEvidenceTrace {
  sessionId: string;
  turnId: string;
  query1: string;
  answer1: string;
  recalledBlockIds: string[];
  recalledFactIds: string[];
  createdAt: number;
  q2?: string;
  a2?: string;
  delayed?: boolean;
}

export interface UtilityEmaStepResult {
  utilityBias: number;
  utilityCount: number;
  hubNoiseCount: number;
  isHelpful: boolean;
}

export interface AppliedUtilityUpdate {
  targetType: 'block' | 'fact';
  id: string;
  reward: -1 | 0 | 1;
  prevBias: number;
  nextBias: number;
  utilityCount: number;
  hubNoiseCount?: number;
  reason?: string;
}

export interface FeedbackEvaluationResult {
  verdict: 'evaluated' | 'defer_5tuple' | 'unclear' | 'skipped';
  tupleSize: 3 | 5;
  updates: AppliedUtilityUpdate[];
}

/** 严格有界 EMA 效用更新 + Hub 噪音连续无用冷却（纯确定性函数，便于离线单测与校准） */
export function applyUtilityEma(
  prevQ: number,
  prevCount: number,
  reward: -1 | 0 | 1,
  prevHubNoise = 0,
): UtilityEmaStepResult {
  const safePrevQ = Number.isFinite(prevQ) ? Math.max(UTILITY_MIN, Math.min(UTILITY_MAX, prevQ)) : 0;
  const safeCount = Math.max(0, Math.floor(Number(prevCount) || 0));
  const safeHub = Math.max(0, Math.floor(Number(prevHubNoise) || 0));
  const r: -1 | 0 | 1 = reward > 0 ? 1 : (reward < 0 ? -1 : 0);

  let nextQ = safePrevQ * (1 - UTILITY_EMA_ALPHA) + r * UTILITY_EMA_ALPHA;
  let nextHub = safeHub;
  if (r > 0) {
    nextHub = Math.max(0, safeHub - 1);
  } else {
    nextHub = safeHub + 1;
    if (r === 0 && nextHub >= HUB_NOISE_THRESHOLD) {
      nextQ -= 0.08;
    }
  }
  nextQ = Math.max(UTILITY_MIN, Math.min(UTILITY_MAX, nextQ));

  return {
    utilityBias: Number(nextQ.toFixed(4)),
    utilityCount: safeCount + 1,
    hubNoiseCount: nextHub,
    isHelpful: r > 0,
  };
}

const CORRECTION_RE =
  /(?:不对|错了|不是这个|搞错了|记错了|早就换|已经换|换成了|不再|早就不|别提|不要用|过时了|不是那个|我说的是|应该是|其实是)|\b(?:no,\s*|not\s+(?:right|that|anymore)|that'?s\s+(?:wrong|outdated|old|incorrect)|actually\s+i\s+(?:switched|changed|use|prefer|no\s+longer)|you\s+(?:forgot|misremembered|got\s+it\s+wrong)|outdated|i\s+no\s+longer)\b/i;

const CONFIRMATION_RE =
  /(?:谢谢|感谢|好的|没错|对的|就是这个|就按这个|太好了|很准|继续|那帮我|再给我|顺便按这个|就这样|可以的|收到了|懂了)|\b(?:thanks|thank\s+you|perfect|great|exactly|sounds\s+good|spot\s+on|that\s+works|go\s+ahead|now\s+let'?s|please\s+continue|got\s+it)\b/i;

const AMBIGUOUS_PROBE_RE =
  /^(?:为什么|为啥|怎么回事|真的吗|确定吗|还有吗|还有别的吗|展开说说|详细说说|然后呢|嗯+|啊\??|等等|why\??|really\??|are\s+you\s+sure\??|anything\s+else\??|what\s+else\??|wait\??|hmm+\??|elaborate\??|tell\s+me\s+more\??)[\s？?！!。.]*$/i;

/** 零成本规则快速门控：区分明确反馈（3元组）、模糊追问（延后5元组）与纯粹换话题（跳过） */
export function classifyFollowupSignal(
  q1: string,
  a1: string,
  q2: string,
  alreadyDelayed = false,
): FollowupSignalClass {
  const s2 = String(q2 || '').trim();
  if (s2.length < 2) return 'skip';
  if (CORRECTION_RE.test(s2) || CONFIRMATION_RE.test(s2)) {
    return 'evaluate_3tuple';
  }
  if (!alreadyDelayed && s2.length <= 24 && AMBIGUOUS_PROBE_RE.test(s2)) {
    return 'defer_5tuple';
  }

  // 检查与 Q1/A1 的主题实词重合度（重合说明仍在延续同一任务，可提取隐式效用信号）
  const baseTerms = new Set([
    ...parseSearchQuery(q1).bm25Terms,
    ...parseSearchQuery(a1.slice(0, 500)).bm25Terms,
  ].filter((t) => t.length >= 2));
  const q2Terms = parseSearchQuery(s2).bm25Terms.filter((t) => t.length >= 2);
  let overlap = 0;
  for (const t of q2Terms) {
    if (baseTerms.has(t)) overlap += 1;
  }
  if (overlap >= 2 || (q2Terms.length > 0 && overlap / q2Terms.length >= 0.35)) {
    return alreadyDelayed ? 'evaluate_3tuple' : (s2.length <= 16 ? 'defer_5tuple' : 'evaluate_3tuple');
  }
  return alreadyDelayed ? 'evaluate_3tuple' : 'skip';
}

const pendingBySession = new Map<string, RecalledEvidenceTrace>();

export function clearFeedbackLearnerState(): void {
  pendingBySession.clear();
}

export function getPendingFeedbackTrace(sessionId: string): RecalledEvidenceTrace | null {
  return pendingBySession.get(sessionId) || null;
}

/** 登记某轮已完成问答所注入的 L2 Block 与 L1 画像轨迹（供下一轮 Q2 / Q3 闭环反馈学习） */
export function recordTurnRecallTrace(trace: RecalledEvidenceTrace): void {
  const sid = String(trace.sessionId || '').trim();
  if (!sid) return;

  // 若当前会话正处于「等待 A2」的 5 元组延后状态，先回填 A2 而不覆盖原轨迹
  const existing = pendingBySession.get(sid);
  if (existing && existing.delayed && !existing.a2 && trace.answer1) {
    existing.a2 = String(trace.answer1).slice(0, 1200);
    return;
  }

  const blockIds = [...new Set((trace.recalledBlockIds || []).map((x) => String(x || '').trim()).filter(Boolean))].slice(0, MAX_ITEMS_TO_JUDGE);
  const factIds = [...new Set((trace.recalledFactIds || []).map((x) => String(x || '').trim()).filter(Boolean))].slice(0, MAX_ITEMS_TO_JUDGE);
  if (!blockIds.length && !factIds.length) return;

  if (pendingBySession.has(sid)) pendingBySession.delete(sid);
  while (pendingBySession.size >= MAX_PENDING_SESSIONS) {
    const oldest = pendingBySession.keys().next().value;
    if (oldest) pendingBySession.delete(oldest);
    else break;
  }
  pendingBySession.set(sid, {
    sessionId: sid,
    turnId: String(trace.turnId || ''),
    query1: String(trace.query1 || '').slice(0, 800),
    answer1: String(trace.answer1 || '').slice(0, 1200),
    recalledBlockIds: blockIds,
    recalledFactIds: factIds,
    createdAt: Number(trace.createdAt || Date.now()),
  });
}

function feedbackModel(): string {
  return (process.env.FEEDBACK_MODEL || 'deepseek-flash').trim() || 'deepseek-flash';
}

interface CandidateSnippet {
  tag: string;
  targetType: 'block' | 'fact';
  id: string;
  text: string;
}

function loadCandidateSnippets(blockIds: string[], factIds: string[]): CandidateSnippet[] {
  const out: CandidateSnippet[] = [];
  const db = getDb();

  for (const bid of blockIds) {
    if (out.length >= MAX_ITEMS_TO_JUDGE) break;
    const blk = getBlock(bid);
    if (!blk) continue;
    const sess = getSession(blk.sessionId);
    const nodes = sess ? pathOf(sess) : [];
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const uTxt = blk.userNodeId ? String(byId.get(blk.userNodeId)?.content || '').replace(/\s+/g, ' ').trim() : '';
    const aTxt = blk.assistantNodeId ? String(byId.get(blk.assistantNodeId)?.content || '').replace(/\s+/g, ' ').trim() : '';
    const snippet = [uTxt ? `U:${uTxt.slice(0, 120)}` : '', aTxt ? `A:${aTxt.slice(0, 90)}` : ''].filter(Boolean).join(' | ');
    if (snippet) {
      out.push({ tag: `B:${bid}`, targetType: 'block', id: bid, text: snippet.slice(0, 200) });
    }
  }

  for (const fid of factIds) {
    if (out.length >= MAX_ITEMS_TO_JUDGE) break;
    const row = db.get('userProfileFacts', { id: fid }) as { id?: string; category?: string; fact?: string } | null;
    if (!row?.fact) continue;
    out.push({
      tag: `F:${fid}`,
      targetType: 'fact',
      id: fid,
      text: `[${row.category || 'preference'}] ${String(row.fact).slice(0, 180)}`,
    });
  }

  return out;
}

const FEEDBACK_JUDGE_PROMPT = `你是记忆召回效用评判器。根据多轮对话片段（Q1 -> A1 -> Q2，或 5 元组 Q1 -> A1 -> Q2 -> A2 -> Q3）以及 Q1 阶段召回的候选记忆列表，判断每条记忆对 A1 是否真正有帮助。

严格输出单个合法 JSON 对象（严禁 Markdown 代码块或额外解释）：
{
  "verdict": "evaluated" | "defer_5tuple" | "unclear",
  "scores": [
    {"id": "B:... 或 F:...", "r": 1 | 0 | -1, "reason": "极简10字内原因"}
  ]
}

评分准则：
- r = 1（helpful）：该记忆直接支撑了 A1，且用户在后续 Q2/Q3 中明确确认、采纳或顺利沿该方向继续推进。
- r = 0（neutral）：该记忆未被用到、与纠错无关或无法判断，保持中性不误伤。
- r = -1（harmful/stale/distracting）：该记忆过时、冲突或带有误导性，直接导致 A1 答错/答偏并被用户在 Q2/Q3 中纠正或否定（注意跨语种等价实体，如中文「佳能/索尼」对应英文 Canon/Sony）。
- 若 Q2 已明确纠正/否定（如指出过时、换掉了、不对）或明确肯定采纳，必须直接返回 "verdict": "evaluated" 并给出各条分数，严禁推迟；仅在 Q2 含义极其模糊（如仅问「为什么？」）且尚未进入五元组时才返回 "defer_5tuple"（五元组严禁再返回 defer_5tuple）。`;

/** 直接对给定三元组/五元组与候选记忆执行在线效用评判并写回 SQLite（支持单测与离线校准） */
export async function evaluateRecallFeedbackNow(input: {
  tuple: { q1: string; a1: string; q2: string; a2?: string; q3?: string };
  blockIds: string[];
  factIds: string[];
  sessionId?: string | null;
  signal?: AbortSignal;
}): Promise<FeedbackEvaluationResult | null> {
  const cfg = getConfig();
  if (!cfg.apiKey || cfg.feedbackLearning === false) return null;

  const candidates = loadCandidateSnippets(input.blockIds, input.factIds);
  if (!candidates.length) return { verdict: 'skipped', tupleSize: input.tuple.q3 ? 5 : 3, updates: [] };

  const isFive = Boolean(input.tuple.q3 && input.tuple.q3.trim());
  const tupleLines = [
    `[Q1] ${input.tuple.q1.slice(0, 700)}`,
    `[A1] ${input.tuple.a1.slice(0, 1000)}`,
    `[Q2] ${input.tuple.q2.slice(0, 700)}`,
  ];
  if (isFive) {
    if (input.tuple.a2) tupleLines.push(`[A2] ${input.tuple.a2.slice(0, 800)}`);
    tupleLines.push(`[Q3] ${input.tuple.q3!.slice(0, 700)}`);
  }

  const candLines = candidates.map((c) => `- ${c.tag} :: ${c.text}`).join('\n');
  const userContent = `## 对话窗口（${isFive ? '五元组' : '三元组'}）\n${tupleLines.join('\n')}\n\n## Q1 召回的候选记忆\n${candLines}`;

  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), FEEDBACK_TIMEOUT_MS);
  const onAbort = () => ctl.abort();
  input.signal?.addEventListener('abort', onAbort, { once: true });
  if (input.signal?.aborted) ctl.abort();

  try {
    const model = feedbackModel();
    const endpoint = resolveEndpointUrl(String(cfg.baseUrl || 'https://api.deepseek.com'), 'chat/completions', /\/chat\/completions$/i);
    const reqBody: Record<string, unknown> = {
      model,
      stream: false,
      temperature: 0,
      max_tokens: 420,
      messages: [
        { role: 'system', content: FEEDBACK_JUDGE_PROMPT },
        { role: 'user', content: userContent },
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
    if (!res.ok) return null;
    const json = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
      usage?: unknown;
    };
    if (json.usage) {
      recordUsage({
        sessionId: input.sessionId ?? null,
        source: 'recall',
        model,
        usage: json.usage,
      });
    }
    const parsed = extractJsonObject(String(json.choices?.[0]?.message?.content || ''));
    if (!parsed) return null;

    const rawVerdict = String(parsed.verdict || 'evaluated').trim().toLowerCase();
    if (rawVerdict === 'defer_5tuple' && !isFive) {
      return { verdict: 'defer_5tuple', tupleSize: 3, updates: [] };
    }
    if (rawVerdict === 'unclear') {
      return { verdict: 'unclear', tupleSize: isFive ? 5 : 3, updates: [] };
    }

    const candByTag = new Map(candidates.map((c) => [c.tag, c]));
    const rawScores = Array.isArray(parsed.scores) ? parsed.scores : [];
    const updates: AppliedUtilityUpdate[] = [];
    const db = getDb();
    const now = Date.now();

    for (const item of rawScores) {
      if (!item || typeof item !== 'object') continue;
      const rec = item as Record<string, unknown>;
      const tag = String(rec.id || '').trim();
      const cand = candByTag.get(tag);
      if (!cand) continue;
      const numR = Number(rec.r);
      const reward: -1 | 0 | 1 = numR > 0 ? 1 : (numR < 0 ? -1 : 0);
      const reason = typeof rec.reason === 'string' ? rec.reason.slice(0, 60) : undefined;

      if (cand.targetType === 'block') {
        const blk = getBlock(cand.id);
        if (!blk) continue;
        const prevBias = Number(blk.utilityBias ?? 0) || 0;
        const step = applyUtilityEma(prevBias, Number(blk.utilityCount ?? 0), reward, Number(blk.hubNoiseCount ?? 0));
        updateBlockUtility(cand.id, {
          utilityBias: step.utilityBias,
          utilityCount: step.utilityCount,
          hubNoiseCount: step.hubNoiseCount,
          ...(step.isHelpful ? { lastHelpfulAt: now } : {}),
        });
        updates.push({
          targetType: 'block',
          id: cand.id,
          reward,
          prevBias,
          nextBias: step.utilityBias,
          utilityCount: step.utilityCount,
          hubNoiseCount: step.hubNoiseCount,
          reason,
        });
      } else {
        const row = db.get('userProfileFacts', { id: cand.id }) as {
          utilityBias?: number | null;
          utilityCount?: number | null;
          helpfulCount?: number | null;
        } | null;
        if (!row) continue;
        const prevBias = Number(row.utilityBias ?? 0) || 0;
        const step = applyUtilityEma(prevBias, Number(row.utilityCount ?? 0), reward, 0);
        const nextHelpful = Math.max(0, Math.floor(Number(row.helpfulCount ?? 0))) + (step.isHelpful ? 1 : 0);
        updateProfileFactUtility(cand.id, {
          utilityBias: step.utilityBias,
          utilityCount: step.utilityCount,
          helpfulCount: nextHelpful,
          ...(step.isHelpful ? { lastHelpfulAt: now } : {}),
        });
        updates.push({
          targetType: 'fact',
          id: cand.id,
          reward,
          prevBias,
          nextBias: step.utilityBias,
          utilityCount: step.utilityCount,
          reason,
        });
      }
    }

    return {
      verdict: 'evaluated',
      tupleSize: isFive ? 5 : 3,
      updates,
    };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
    input.signal?.removeEventListener('abort', onAbort);
  }
}

/** 宿主入口：用户在同一会话发送下一轮消息时异步触发 Q1-A1-Q2（或五元组）在线效用学习 */
export async function onUserFollowupForFeedback(
  sessionId: string,
  nextUserQuery: string,
  opts?: { signal?: AbortSignal },
): Promise<FeedbackEvaluationResult | null> {
  const sid = String(sessionId || '').trim();
  const qNext = String(nextUserQuery || '').trim();
  if (!sid || !qNext) return null;

  const pending = pendingBySession.get(sid);
  if (!pending) return null;

  const cfg = getConfig();
  if (!cfg.apiKey || cfg.feedbackLearning === false) {
    pendingBySession.delete(sid);
    return null;
  }

  // Case 1: 此前已暂缓为五元组，本轮就是 Q3 → 直接评判 {Q1, A1, Q2, A2, Q3} 并清理
  if (pending.delayed && pending.q2) {
    pendingBySession.delete(sid);
    return evaluateRecallFeedbackNow({
      tuple: {
        q1: pending.query1,
        a1: pending.answer1,
        q2: pending.q2,
        a2: pending.a2,
        q3: qNext,
      },
      blockIds: pending.recalledBlockIds,
      factIds: pending.recalledFactIds,
      sessionId: sid,
      signal: opts?.signal,
    });
  }

  // Case 2: 首次收到 Q2 → 零成本规则门控
  const cls = classifyFollowupSignal(pending.query1, pending.answer1, qNext, false);
  if (cls === 'skip') {
    pendingBySession.delete(sid);
    return { verdict: 'skipped', tupleSize: 3, updates: [] };
  }
  if (cls === 'defer_5tuple') {
    pending.delayed = true;
    pending.q2 = qNext.slice(0, 800);
    return { verdict: 'defer_5tuple', tupleSize: 3, updates: [] };
  }

  // cls === 'evaluate_3tuple'
  const res = await evaluateRecallFeedbackNow({
    tuple: {
      q1: pending.query1,
      a1: pending.answer1,
      q2: qNext,
    },
    blockIds: pending.recalledBlockIds,
    factIds: pending.recalledFactIds,
    sessionId: sid,
    signal: opts?.signal,
  });
  if (res?.verdict === 'defer_5tuple') {
    pending.delayed = true;
    pending.q2 = qNext.slice(0, 800);
    return res;
  }
  pendingBySession.delete(sid);
  return res;
}
