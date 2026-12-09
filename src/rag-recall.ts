/**
 * 跨会话主动 RAG 召回（Retrieval v2：显式日期标注 + 邻块扩展 + 校准拒答门控）。
 *
 * 原则：
 *   1. 严格排除当前会话自身（excludeSessionId），避免重复回声当前上下文；
 *   2. 混合检索（FTS5 + 可选 Int8 向量池 + 可选 Cross-Encoder Reranker）并优先纳入工作记忆；
 *   3. 严格拒答控噪：启用 Reranker 时卡绝对相关性分 `>= 0.20`（经 37k 真库帕累托实测校准）；未启用时按词法覆盖率/语义置信度过滤假前提；
 *   4. 时间中立排序 + 每条注入片段强制标注精确日期 `[YYYY-MM-DD]`，由大模型自主比对新旧日期消解知识变更；
 *   5. 超长消息多块命中时懒加载 `[chunkIndex - 1, chunkIndex + 1]` 邻块拼补上下文，防止跨块丢操作步骤；
 *   6. 向前端发射透明的 `recall` SSE 事件（含日期与精排标记），所有引用均可点击跳回原会话核对。
 */
import { getDb } from './host.js';
import { hybridSearchChunks, type SearchChunkHit } from './search.js';
import { getSession, pathOf } from './host.js';
import { getBlock, getSessionActiveBlocks, listBlockDetails, resolveNodeBlockId } from './block-store.js';
import { formatDateYmd } from './tokenizer.js';
import { isEvolutionQuery } from './utils.js';
import type { StoredSearchChunk } from './search-index.js';
import type { RecallItem } from './types.js';

export { isEvolutionQuery };

export interface TimelineEntryMeta {
  relRank: number;
  labelPrefix?: string;
  sourceDate?: string;
  sourceCreatedAt?: number;
  title: string;
  superseded?: boolean;
}

/**
 * 构建双视角「证据时间轴目录」（~80–120 tokens）：
 *   - 仅当存在 ≥2 条证据且跨越 ≥2 个不同日期或时间戳时输出；
 *   - 明确声明按「对话记录时间」升序排列，若正文含具体事件日期以正文为准，避免混淆记录时间与事件时间。
 */
export function buildTimelineHeader(entries: TimelineEntryMeta[]): string {
  if (entries.length < 2) return '';
  const distinctDates = new Set(entries.map((e) => e.sourceDate || '').filter(Boolean));
  const distinctTs = new Set(entries.map((e) => e.sourceCreatedAt || 0).filter((t) => t > 0));
  if (distinctDates.size < 2 && distinctTs.size < 2) return '';

  const sorted = [...entries].sort((a, b) => {
    const ta = a.sourceCreatedAt || 0;
    const tb = b.sourceCreatedAt || 0;
    if (ta && tb && ta !== tb) return ta - tb;
    const da = a.sourceDate || '';
    const db = b.sourceDate || '';
    if (da !== db) return da.localeCompare(db);
    return a.relRank - b.relRank;
  });

  const prefix = entries[0]?.labelPrefix || '历史';
  const rows: string[] = [
    '\n【证据时间轴（按对话记录时间从早到晚；若正文明确提到具体事件日期，以正文为准）】',
  ];
  for (let i = 0; i < sorted.length; i += 1) {
    const e = sorted[i];
    const dStr = e.sourceDate || '未知日期';
    const tags: string[] = [`相关度第${e.relRank}`];
    if (e.relRank === 1) tags.push('最相关');
    if (i === sorted.length - 1) tags.push('最新记录');
    if (e.superseded) tags.push('已被后续更新取代');
    const cleanTitle = String(e.title || '历史对话').replace(/\s+/g, ' ').trim().slice(0, 36);
    rows.push(`${i + 1}. ${dStr} → [${prefix}#${e.relRank}] 《${cleanTitle}》 (${tags.join(' · ')})`);
  }
  return rows.join('\n');
}

const DEFAULT_LIMIT = 5;
const AGGREGATION_LIMIT = 9;
const DEFAULT_MAX_CHARS = 14_000;
const AGGREGATION_MAX_CHARS = 16_000;
const MIN_RRF_SCORE = 0.012;
/**
 * 经真模型实测校准（BAAI/bge-reranker-v2-m3）：
 *   中文假前提 8/8 均 ≤ 0.0055，LongMemEval 近义假前提 5/5 均 ≤ 0.0847；
 *   0.20 作为「首条锚点门」在保留 ≥ 2.3× 假前提安全边际的同时确认问题落于真实历史；
 *   一旦首条锚点过线，后续互补会话（#2..#limit）按次级证据底线放行，避免两会话对比/更新题的另一半被误杀。
 */
const MIN_RERANK_SCORE = 0.20;
const SECONDARY_RERANK_SCORE = 0.02;

const AGGREGATION_RE =
  /(?:一共|总共|合计|总计|累计|多少次|几次|多少天|几天|多少个|几个|几种|多少种|多少钱|花[了过]多少|盘点|汇总|列举|统计|有哪些|都有哪些|所有.*(?:记录|历史|之前|过去|买过|去过|做过))|\b(?:how many|how much|total|combined|in total|altogether|count of|list all|all the .* i )\b/i;

const MULTI_HOP_RE =
  /(?:前一天|后一天|那天之前|那天之后|相比之前|对比之前|两次.*对比|分别.*哪个先|先.*还是先|哪次更|先后顺序|时间顺序|时间线|按时间|最早|最晚|从早到晚|从晚到早|排[个一下]*序|依次|哪[个次件]更[早晚先后]|百分比|占比|平均|增加了多少|涨了多少|差多少|之前是|原本|最初|干了多久|一共.*多久)|\b(?:day before|day after|before i had|after i |which .* first|compare .* previous|between .* and |order\s+of|chronological|timeline|earliest|latest|first\s+to\s+last|last\s+to\s+first|in\s+order|how\s+long\s+(?:have|had|did|was)\s+i|how\s+old\s+was\s+i\s+when|percentage|percent|average|increase|decrease|difference\s+between|higher|lower|compared\s+to|originally|initially|previous|before\s+getting|first,\s*second)\b|\bwho\b.{0,40}\bfirst\b/i;

const TEMPORAL_ANCHOR_RE =
  /(?:\b(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:days?|weeks?|months?)\s+ago\b|\blast\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month|weekend)\b|\b(?:yesterday|day\s+before\s+yesterday)\b|\bon\s+(?:valentine(?:'s)?\s*day|christmas|thanksgiving|new\s+year(?:'s)?|halloween|easter|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|(?:昨天|前天|上周[一二三四五六日天]?|上个月|上月|\d+\s*(?:天|周|星期|个月)前|(?:一|两|二|三|四|五|六|七|八|九|十)(?:天|周|星期|个月)前))/i;

export interface RecallDiagnostics {
  rawHitCount: number;
  rawTopVecSim: number;
  strongVecSessions: number;
  maxRerankScore: number;
  usedVector: boolean;
  usedRerank: boolean;
}

/** 检测问句是否携带明确的过去相对/日历时间锚点 */
export function hasTemporalAnchor(query: string): boolean {
  return TEMPORAL_ANCHOR_RE.test(String(query || ''));
}

/**
 * 信号驱动的自适应放缩判断（零额外查询）：
 * 当单轮 Stage 0 被 QA Reranker 0.20 绝对门槛挡空（items=0），但粗排分布呈现出语义候选、多会话分散线索，
 * 或携带明确过去时间锚点（抽象上位词问句易被单块 Rerank 压低）时，自动升级到 Agentic 多步核查。
 */
export function shouldEscalateFromStage0(diag?: RecallDiagnostics | null, query?: string): boolean {
  if (!diag || !diag.usedVector || !diag.usedRerank || diag.rawHitCount === 0) return false;
  if (diag.maxRerankScore >= 0.03) return true;
  if (diag.rawTopVecSim >= 0.54 && diag.maxRerankScore >= 0.002) return true;
  if (diag.strongVecSessions >= 2 && diag.maxRerankScore >= 0.001) return true;
  if (query && hasTemporalAnchor(query) && (diag.rawTopVecSim >= 0.42 || diag.maxRerankScore >= 0.0005)) return true;
  return false;
}

/** 检测是否为跨会话计数/盘点/聚合类问句（需更大 Top-K 与局部线索门控放宽） */
export function isAggregationQuery(query: string): boolean {
  return AGGREGATION_RE.test(String(query || ''));
}

/** 检测是否需要多步 Agentic 深度检索（跨会话聚合盘点或两跳链式推理） */
export function isComplexHistoryQuery(query: string): boolean {
  const q = String(query || '').trim();
  if (q.length < 4) return false;
  return AGGREGATION_RE.test(q) || MULTI_HOP_RE.test(q);
}

const NESTED_REL_EN_CLAUSE_RE =
  /\b(?:where|who|which|what|at\s+which|in\s+which)\b.{0,100}\bthe\s+(?:person|author|creator|founder|director|performer|writer|country|city|location|language|religion|sport|genre|work|institution|organization|company|university|school|team|brand|place|restaurant|hotel|doctor|friend|colleague|manager|boss)\s+(?:who|that|which|where|associated\s+with|made\s+famous\s+by|created|founded|originat\w+)/i;

const NESTED_REL_EN_CHAIN_RE =
  /\b(?:where|at\s+which|in\s+which|which\s+(?:city|country|language|sport|organization|educational|university|school|music|genre)|what\s+(?:is\s+the\s+(?:birthplace|capital|language|sport|religion|founder|city|country)|languages?))\b.{0,70}\b(?:did|does|do|is|was|of)\s+the\s+(?:author|creator|founder|director|performer|writer|inventor|person|country|originating\s+country|music\s+genre|religion|language|sport|work|institution|organization)\s+(?:of|who|that|which|where|associated\s+with)\b/i;

const NESTED_REL_EN_POSSESSIVE_RE =
  /\b[\p{L}][\p{L}\d._-]{1,30}(?:'s|’s)\s+(?:significant\s+other|spouse|partner|wife|husband|sport|official\s+language|language|country|hometown|birthplace|founder|author|creator|company|employer|school|university|team|boss|manager|mentor|friend|colleague)\b/iu;

const NESTED_REL_EN_INDIRECT_RE =
  /\b(?:according\s+to\s+(?:its|their|his|her)\s+(?:performer|author|creator|founder|director|owner)|plays?\s+a\s+(?:special\s+)?position|specialize(?:s|d)?\s+in)\b/i;

const NESTED_REL_ZH_RE =
  /(?:的[^\s，。？！]{1,12}的[^\s，。？！]{1,12}(?:是|在|叫|哪|谁|什么|多少))|(?:(?:推荐|买|去|认识|提到|换|用)的那(?:家|个|所|位|本|款|部|支|台)[^\s，。？！]{1,16}(?:的|在|是|叫|哪|谁|什么))/;

/**
 * 零 LLM 隐式多跳 / 关系嵌套问句检测器（不含任何专名硬编码）：
 * 识别需要经过中间桥接实体才能得到最终答案的关系链问句（如「X 创作者的出生地」「X 所在国家的官方语言」「我导师毕业的大学在哪个城市」），
 * 触发 Stage 0 精排锚定第 1 跳 → 携带第 1 跳种子无缝续查 Stage 2 第 2/3 跳。
 */
export function hasNestedRelationCue(query: string): boolean {
  const q = String(query || '').trim();
  if (q.length < 8) return false;
  return (
    NESTED_REL_EN_CLAUSE_RE.test(q)
    || NESTED_REL_EN_CHAIN_RE.test(q)
    || NESTED_REL_EN_POSSESSIVE_RE.test(q)
    || NESTED_REL_EN_INDIRECT_RE.test(q)
    || NESTED_REL_ZH_RE.test(q)
  );
}

const WORD_NUM: Record<string, number> = {
  a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10,
  一: 1, 两: 2, 二: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9, 十: 10,
};

function parseSmallCount(raw: string): number {
  const s = String(raw || '').trim().toLowerCase();
  if (/^\d+$/.test(s)) return Number(s);
  return WORD_NUM[s] || 0;
}

/** 零 LLM 中英相对时间窗解析（对边界留足缓冲防漏召回，兼容「过去 N 天」与「N 周/月前 / 上周六」等点状锚点） */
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

  // 点状相对时间锚点（如 "two weeks ago" / "a month ago" / "10 days ago" / "last Saturday" / "两周前" / "昨天"）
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

/** 判断单条候选是否跨过「防假前提误注入」的绝对置信门槛（支持首条严格锚点 + 次级互补底线） */
function passesRecallGate(
  h: SearchChunkHit,
  ctx: { usedVector: boolean; usedRerank: boolean; contentTermCount: number; aggregation?: boolean; anchored?: boolean },
): boolean {
  if (ctx.usedRerank) {
    const rr = h.rerankScore ?? 0;
    if (rr >= MIN_RERANK_SCORE) return true;
    // 首条已过 0.20 确认问题落于真实历史后，放行同问句关联的次级互补会话（如前后状态对比/百分比分母/旧版记录）
    if (ctx.anchored) {
      if (rr >= SECONDARY_RERANK_SCORE) return true;
      if (ctx.usedVector && h.vecSim >= 0.52 && rr >= 0.004) return true;
    }
    // 37k 实测证明：聚合盘点类问句的局部碎片线索在 QA Reranker 下的绝对分中位数仅 ~0.007（相对排序准确，绝对分偏低），
    // 故对聚合类问句补一条强语义向量底线放行，避免 0.20 一刀切误杀 89% 的跨会话计数证据
    if (ctx.aggregation && ctx.usedVector && h.vecSim >= 0.48 && rr >= 0.0005) return true;
    return false;
  }
  if (h.score < MIN_RRF_SCORE) return false;

  if (ctx.usedVector) {
    // 语义通道（无 Reranker 时）：经真 bge-m3 实测，无关中文句子基线余弦在 0.39~0.49，
    // 正例 p50=0.665；卡 0.58 强向量或 0.45+词法佐证，既保零重合语义又不被假前提穿透
    if (h.vecSim >= 0.58) return true;
    if (h.vecSim >= 0.45 && h.lexCoverage >= 0.25) return true;
    if (ctx.aggregation && h.vecSim >= 0.50) return true;
    if (h.strictHit || h.titleDirectMatch) return true;
    if (h.lexCoverage >= 0.38) return true;
    return false;
  }

  // 零配置 FTS5 通道：严格 AND 或标题直中直接放行；长问句宽松 OR 用规模无关的词法覆盖率门控（不依赖随库大小漂移的 BM25 绝对值）
  if (h.strictHit || h.titleDirectMatch) return true;
  if (ctx.contentTermCount <= 1) return h.lexCoverage > 0;
  return h.lexCoverage >= 0.25;
}

/** 在超长节点内围绕命中片段居中截取窗口（保留前 40% + 后 60%），避免无脑截掉后半段列表/答案 */
function sliceCenteredAround(fullText: string, hitContent: string, budget: number): string {
  if (fullText.length <= budget) return fullText;
  const probe = hitContent.slice(0, Math.min(80, hitContent.length)).trim();
  let anchor = probe.length >= 12 ? fullText.indexOf(probe) : -1;
  if (anchor < 0 && probe.length >= 24) {
    anchor = fullText.indexOf(probe.slice(0, 24));
  }
  if (anchor < 0) {
    return `${fullText.slice(0, Math.max(40, budget - 1))}…`;
  }
  const beforeLen = Math.floor(budget * 0.4);
  let start = Math.max(0, anchor - beforeLen);
  let end = Math.min(fullText.length, start + budget);
  if (end - start < budget && start > 0) {
    start = Math.max(0, end - budget);
  }
  const prefix = start > 0 ? '…' : '';
  const suffix = end < fullText.length ? '…' : '';
  return `${prefix}${fullText.slice(start, end).trim()}${suffix}`;
}

interface StitchedChunkResult {
  text: string;
  truncated: boolean;
  blockId: string | null;
  totalChars: number;
}

/** 高保真原文还原：优先从会话树直取完整命中节点 + 配对问答对 + 同场其余用户原话，命中 memory 摘要块时同样补齐原始对话 */
function stitchAdjacentChunksWithMeta(
  hit: SearchChunkHit,
  maxTotalChars: number,
  allowedNodeIds?: ReadonlySet<string> | null,
  exposeEscapeHatch = true,
): StitchedChunkResult {
  const base = String(hit.content || '').trim();

  // 0. 命中工作记忆摘要块（kind='memory'）时，严禁让压缩摘要堵死原话：按剩余预算顺带展开该会话原始用户轮与尾轮
  if (hit.kind === 'memory') {
    const sess = getSession(hit.sessionId);
    if (!sess || maxTotalChars <= 200) {
      return { text: base.slice(0, maxTotalChars), truncated: base.length > maxTotalChars, blockId: hit.blockId || null, totalChars: base.length };
    }
    let nodes = pathOf(sess);
    if (allowedNodeIds) nodes = nodes.filter((n) => allowedNodeIds.has(n.id));
    const userNodes = nodes.filter((n) => n.role === 'user' && String(n.content || '').trim());
    const lastNode = nodes.length ? nodes[nodes.length - 1] : null;
    if (!userNodes.length && !lastNode) {
      return { text: base.slice(0, maxTotalChars), truncated: base.length > maxTotalChars, blockId: hit.blockId || null, totalChars: base.length };
    }

    const memCap = Math.min(base.length, Math.max(240, Math.floor(maxTotalChars * 0.45)));
    const memText = base.length > memCap ? `${base.slice(0, memCap - 1)}…` : base;
    let rem = maxTotalChars - memText.length - 16;
    if (rem < 100) {
      return { text: memText, truncated: base.length > memCap, blockId: hit.blockId || null, totalChars: base.length };
    }

    const rawLines: string[] = [];
    const seenIds = new Set<string>();
    const includeLastAssist = Boolean(lastNode && lastNode.role === 'assistant' && String(lastNode.content || '').trim());
    const reserveAssist = includeLastAssist && rem > 700 ? Math.min(500, Math.floor(rem * 0.3)) : 0;
    let userBudget = rem - reserveAssist;

    for (let k = 0; k < userNodes.length; k += 1) {
      const u = userNodes[k];
      const left = userNodes.length - k;
      const rawU = String(u.content || '').replace(/\s+/g, ' ').trim();
      const share = Math.max(100, Math.min(460, Math.floor((userBudget - 8 * left) / left)));
      const cap = Math.min(share, userBudget - 8);
      if (cap < 50) break;
      const clipped = rawU.length > cap ? `${rawU.slice(0, cap - 1)}…` : rawU;
      const line = `[用户] ${clipped}`;
      rawLines.push(line);
      seenIds.add(u.id);
      userBudget -= line.length + 1;
      rem -= line.length + 1;
    }
    if (includeLastAssist && lastNode && !seenIds.has(lastNode.id) && rem >= 100) {
      const rawA = String(lastNode.content || '').replace(/\s+/g, ' ').trim();
      const cap = Math.min(600, rem - 10);
      if (cap >= 50) {
        const clipped = rawA.length > cap ? `${rawA.slice(0, cap - 1)}…` : rawA;
        rawLines.push(`[助手回复] ${clipped}`);
      }
    }
    const out = rawLines.length ? `${memText}\n[原始对话补充]\n${rawLines.join('\n')}` : memText;
    return { text: out, truncated: false, blockId: hit.blockId || null, totalChars: out.length };
  }

  // 0b. 命中工作台终态（kind='surface'）时标注非实时快照并附上所属 Block 的用户原始提问
  if (hit.kind === 'surface') {
    const dateYmd = hit.sourceDate || formatDateYmd(hit.sourceCreatedAt || hit.updatedAt) || '未知日期';
    const parts: string[] = [`[历史工作台快照 · ${dateYmd} · 非实时]\n${base}`];
    const blk = hit.blockId ? getBlock(hit.blockId) : null;
    const sess = getSession(hit.sessionId);
    if (blk?.userNodeId && sess) {
      const uNode = pathOf(sess).find((n) => n.id === blk.userNodeId);
      if (uNode?.content) parts.unshift(`[用户提问] ${String(uNode.content).trim().slice(0, 420)}`);
    }
    const joined = parts.join('\n');
    return {
      text: joined.slice(0, maxTotalChars),
      truncated: joined.length > maxTotalChars,
      blockId: blk?.id || hit.blockId || null,
      totalChars: joined.length,
    };
  }

  if (hit.kind !== 'message' || !hit.nodeId || maxTotalChars <= base.length + 40) {
    return { text: base, truncated: false, blockId: hit.blockId || null, totalChars: base.length };
  }

  // 1. 确定性 Block(Q↔A) 还原：通过 blockId 直接定位完整问答对，并按 turnIndex 补齐同会话其余 Block 用户轮与紧邻下一轮追答
  const sess = getSession(hit.sessionId);
  if (sess) {
    let nodes = pathOf(sess);
    if (allowedNodeIds) nodes = nodes.filter((n) => allowedNodeIds.has(n.id));
    const nodeById = new Map(nodes.map((n) => [n.id, n]));
    const activeBlocks = getSessionActiveBlocks(hit.sessionId).filter((b) => {
      if (!allowedNodeIds) return true;
      return Boolean((b.userNodeId && allowedNodeIds.has(b.userNodeId)) || (b.assistantNodeId && allowedNodeIds.has(b.assistantNodeId)));
    });
    const targetBlockId = hit.blockId || resolveNodeBlockId(hit.sessionId, hit.nodeId);
    const hitBlockPos = targetBlockId ? activeBlocks.findIndex((b) => b.id === targetBlockId) : -1;

    if (hitBlockPos >= 0) {
      const hitBlock = activeBlocks[hitBlockPos];
      const uNode = hitBlock.userNodeId ? nodeById.get(hitBlock.userNodeId) : undefined;
      const aNode = hitBlock.assistantNodeId ? nodeById.get(hitBlock.assistantNodeId) : undefined;
      const uText = uNode ? String(uNode.content || '').trim() : '';
      const aText = aNode ? String(aNode.content || '').trim() : '';
      const rawBlockTotal = uText.length + aText.length;
      const hasOtherBlocks = activeBlocks.length > 1;
      const isDetailMeta = hit.sliceType === 'detail_meta';
      let detailHint = '';
      if (hitBlock.hasDetails && hitBlock.detailSummary) {
        const metas = listBlockDetails(hitBlock.id);
        const idsHint = metas.length
          ? exposeEscapeHatch
            ? ` | 可调 memory_read_detail 读取: ${metas.slice(0, 4).map((m) => `${m.id}(${m.toolName})`).join(', ')}`
            : ` | detailIds: ${metas.slice(0, 4).map((m) => `${m.id}(${m.toolName})`).join(', ')}`
          : '';
        detailHint = `\n[关联外部细节: ${hitBlock.detailSummary}${idsHint}]`;
      }
      const detailSnapHead = isDetailMeta
        ? `[历史外部细节回执 · ${hit.sourceDate || formatDateYmd(hit.sourceCreatedAt || hit.updatedAt) || '未知日期'} · 非实时] ${base}\n`
        : '';
      const availBudget = Math.max(200, maxTotalChars - detailHint.length - detailSnapHead.length);
      let hitBlockTruncated = false;

      if (!hasOtherBlocks) {
        const role = hit.role || (hit.nodeId === hitBlock.assistantNodeId ? 'assistant' : 'user');
        let body = '';
        if (role === 'assistant' && aText) {
          const reserveAsk = uText ? Math.min(uText.length + 18, 900, Math.floor(availBudget * 0.25)) : 0;
          const aBudget = Math.max(800, availBudget - reserveAsk);
          if (aText.length > aBudget) hitBlockTruncated = true;
          const primary = sliceCenteredAround(aText, base, aBudget);
          const askRoom = Math.min(900, availBudget - primary.length - 18);
          if (uText && (askRoom < 40 || uText.length > askRoom)) hitBlockTruncated = true;
          body = uText && askRoom >= 40
            ? `[用户提问] ${uText.length > askRoom ? `${uText.slice(0, askRoom - 1)}…` : uText}\n[助手回复] ${primary}`
            : `[助手回复] ${primary}`;
        } else {
          const reserveReply = aText ? Math.min(aText.length + 14, 3500, Math.floor(availBudget * 0.65)) : 0;
          const uBudget = Math.max(800, availBudget - reserveReply);
          if (uText.length > uBudget) hitBlockTruncated = true;
          const primary = uText ? sliceCenteredAround(uText, base, uBudget) : base;
          const replyRoom = Math.min(3500, availBudget - primary.length - 12);
          if (aText && (replyRoom < 80 || aText.length > replyRoom)) hitBlockTruncated = true;
          body = aText && replyRoom >= 80
            ? `${primary}\n[助手回复] ${aText.length > replyRoom ? `${aText.slice(0, replyRoom - 1)}…` : aText}`
            : primary;
        }
        return {
          text: `${detailSnapHead}${body}${detailHint}`,
          truncated: hitBlockTruncated,
          blockId: hitBlock.id,
          totalChars: rawBlockTotal,
        };
      }

      const selected = new Map<number, string>();
      let used = 0;
      const putBlockText = (key: number, text: string): number => {
        if (selected.has(key) || !text) return 0;
        selected.set(key, text);
        used += text.length + 1;
        return text.length + 1;
      };
      const clipStr = (s: string, cap: number): string => (s.length > cap ? `${s.slice(0, Math.max(20, cap - 1))}…` : s);

      // Priority 1: 命中 Block 的完整 Q↔A
      const role = hit.role || (hit.nodeId === hitBlock.assistantNodeId ? 'assistant' : 'user');
      const hitLines: string[] = [];
      if (role === 'assistant' && aText) {
        const uCap = Math.min(900, Math.floor(availBudget * 0.22));
        if (uText) {
          if (uText.length > uCap) hitBlockTruncated = true;
          hitLines.push(`[用户提问] ${clipStr(uText, uCap)}`);
        }
        const aCap = Math.min(2400, Math.max(900, availBudget - (hitLines[0]?.length || 0) - 20));
        if (aText.length > aCap) hitBlockTruncated = true;
        hitLines.push(`[助手回复] ${sliceCenteredAround(aText, base, aCap)}`);
      } else {
        const uCap = Math.max(900, Math.floor(availBudget * 0.45));
        if (uText) {
          if (uText.length > uCap) hitBlockTruncated = true;
          hitLines.push(`[用户提问] ${sliceCenteredAround(uText, base, uCap)}`);
        }
        if (aText) {
          const aCap = Math.min(2000, Math.floor(availBudget * 0.45), availBudget - (hitLines[0]?.length || 0) - 20);
          if (aCap < 60 || aText.length > aCap) hitBlockTruncated = true;
          if (aCap >= 60) hitLines.push(`[助手回复] ${clipStr(aText, aCap)}`);
        }
      }
      putBlockText(hitBlockPos * 2, hitLines.join('\n'));

      // Priority 2: 按确定性 turnIndex 补齐同会话其余 Block 的用户原话 + 紧邻下一轮 Block 的助手追答
      const nextBlockPos = hitBlockPos + 1 < activeBlocks.length ? hitBlockPos + 1 : -1;
      const nextBlockAssist = nextBlockPos >= 0 && activeBlocks[nextBlockPos].assistantNodeId
        ? String(nodeById.get(activeBlocks[nextBlockPos].assistantNodeId!)?.content || '').trim()
        : '';
      const otherBlockPositions: number[] = [];
      for (let bi = 0; bi < activeBlocks.length; bi += 1) {
        if (bi === hitBlockPos) continue;
        const bu = activeBlocks[bi].userNodeId ? String(nodeById.get(activeBlocks[bi].userNodeId!)?.content || '').trim() : '';
        if (bu) otherBlockPositions.push(bi);
      }

      let rem = availBudget - used;
      if (otherBlockPositions.length && rem >= 100) {
        const reserveNextAssist = nextBlockAssist && rem > 1300 ? Math.min(1000, Math.floor(rem * 0.35)) : 0;
        let userBudget = rem - reserveNextAssist;
        for (let k = 0; k < otherBlockPositions.length; k += 1) {
          const bi = otherBlockPositions[k];
          const left = otherBlockPositions.length - k;
          const rawU = String(nodeById.get(activeBlocks[bi].userNodeId!)?.content || '').replace(/\s+/g, ' ').trim();
          const share = Math.max(120, Math.min(480, Math.floor((userBudget - 10 * left) / left)));
          const cap = Math.min(share, userBudget - 10);
          if (cap >= 60) {
            const spent = putBlockText(bi * 2, `[用户] ${clipStr(rawU, cap)}`);
            userBudget -= spent;
          }
        }
      }

      rem = availBudget - used;
      if (nextBlockAssist && rem >= 140) {
        putBlockText(nextBlockPos * 2 + 1, `[助手回复] ${clipStr(nextBlockAssist, Math.min(1100, rem - 14))}`);
      }

      rem = availBudget - used;
      if (role === 'user' && hitBlockPos - 1 >= 0 && rem >= 160) {
        const prevBlock = activeBlocks[hitBlockPos - 1];
        const prevAssist = prevBlock.assistantNodeId
          ? String(nodeById.get(prevBlock.assistantNodeId)?.content || '').trim()
          : '';
        if (prevAssist) {
          putBlockText((hitBlockPos - 1) * 2 + 1, `[助手回复] ${clipStr(prevAssist, Math.min(550, rem - 14))}`);
        }
      }

      const ordered = [...selected.entries()].sort((a, b) => a[0] - b[0]);
      return {
        text: `${detailSnapHead}${ordered.map((e) => e[1]).join('\n')}${detailHint}`,
        truncated: hitBlockTruncated,
        blockId: hitBlock.id,
        totalChars: rawBlockTotal,
      };
    }
  }

  // 2. 兜底路径（如仅构造 searchChunks 行的单元测试）：拼补 [chunkIndex-1, chunkIndex+1] 邻块
  const db = getDb();
  const prevIdx = hit.chunkIndex - 1;
  const nextIdx = hit.chunkIndex + 1;
  let neighbors: Array<{ chunkIndex: number; content: string }> = [];

  if (db.kind === 'sqlite' && db.queryRaw) {
    const rows = db.queryRaw(
      `SELECT chunkIndex, kind, content FROM searchChunks
       WHERE nodeId = ? AND chunkIndex IN (?, ?)`,
      hit.nodeId,
      prevIdx,
      nextIdx,
    ) as Array<{ chunkIndex: number; kind: string; content: string }>;
    neighbors = rows
      .filter((r) => r.kind === 'message')
      .map((r) => ({ chunkIndex: Number(r.chunkIndex), content: String(r.content || '') }))
      .sort((a, b) => a.chunkIndex - b.chunkIndex);
  } else {
    const rows = (db.all('searchChunks', { nodeId: hit.nodeId }) as StoredSearchChunk[])
      .filter((r) => r.kind === 'message' && (r.chunkIndex === prevIdx || r.chunkIndex === nextIdx))
      .sort((a, b) => Number(a.chunkIndex ?? 0) - Number(b.chunkIndex ?? 0));
    neighbors = rows.map((r) => ({ chunkIndex: Number(r.chunkIndex ?? 0), content: String(r.content || '') }));
  }

  let stitched = base;
  const prevChunk = neighbors.find((n) => n.chunkIndex === prevIdx)?.content.trim();
  if (prevChunk) {
    const room = Math.min(320, maxTotalChars - stitched.length - 2);
    if (room > 40) {
      const ext = prevChunk.length > room ? `…${prevChunk.slice(-(room - 1))}` : prevChunk;
      stitched = `${ext}\n${stitched}`;
    }
  }
  const nextChunk = neighbors.find((n) => n.chunkIndex === nextIdx)?.content.trim();
  if (nextChunk) {
    const room = Math.min(600, maxTotalChars - stitched.length - 2);
    if (room > 40) {
      let cleanedNext = nextChunk;
      const probeLen = Math.min(40, stitched.length, cleanedNext.length);
      if (probeLen >= 12) {
        const tailProbe = stitched.slice(-80);
        const dupAt = tailProbe.indexOf(cleanedNext.slice(0, probeLen));
        if (dupAt >= 0) {
          const overlapLen = tailProbe.length - dupAt;
          if (overlapLen < cleanedNext.length) cleanedNext = cleanedNext.slice(overlapLen).trim();
        }
      }
      if (cleanedNext) {
        const ext = cleanedNext.length > room ? `${cleanedNext.slice(0, room - 1)}…` : cleanedNext;
        stitched = `${stitched}\n${ext}`;
      }
    }
  }

  return { text: stitched, truncated: false, blockId: hit.blockId || null, totalChars: stitched.length };
}

function buildRecallDiagnostics(res: Awaited<ReturnType<typeof hybridSearchChunks>>): RecallDiagnostics {
  let rawTopVecSim = 0;
  let maxRerankScore = 0;
  const strongSess = new Set<string>();
  for (const h of res.hits) {
    if (h.vecSim > rawTopVecSim) rawTopVecSim = h.vecSim;
    if (h.vecSim >= 0.56) strongSess.add(h.sessionId);
    if ((h.rerankScore ?? 0) > maxRerankScore) maxRerankScore = h.rerankScore ?? 0;
  }
  return {
    rawHitCount: res.hits.length,
    rawTopVecSim: Number(rawTopVecSim.toFixed(4)),
    strongVecSessions: strongSess.size,
    maxRerankScore: Number(maxRerankScore.toFixed(4)),
    usedVector: res.usedVector,
    usedRerank: res.usedRerank,
  };
}

export async function recallCrossSessionMemory(opts: {
  query: string;
  excludeSessionId?: string | null;
  allowedSessionIds?: ReadonlySet<string> | null;
  allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
  limit?: number;
  maxChars?: number;
  useRerank?: boolean;
  exposeEscapeHatch?: boolean;
  chronologicalOrder?: boolean;
  dateFrom?: string | null;
  dateTo?: string | null;
  nowMs?: number;
}): Promise<{ items: RecallItem[]; promptBlock: string; stats?: RecallDiagnostics }> {
  const q = String(opts.query || '').trim();
  if (q.length < 2) return { items: [], promptBlock: '' };

  const aggregation = isAggregationQuery(q);
  const evolution = isEvolutionQuery(q);
  const defaultLim = aggregation ? AGGREGATION_LIMIT : DEFAULT_LIMIT;
  const limit = Math.max(1, Math.min(12, opts.limit || defaultLim));
  const defaultMaxChars = aggregation ? AGGREGATION_MAX_CHARS : DEFAULT_MAX_CHARS;
  const maxChars = Math.max(400, Math.min(20_000, opts.maxChars || defaultMaxChars));

  const autoWindow = !opts.dateFrom && !opts.dateTo ? parseTemporalWindow(q, opts.nowMs) : { dateFrom: '', dateTo: '' };
  const dateFrom = opts.dateFrom || autoWindow.dateFrom || null;
  const dateTo = opts.dateTo || autoWindow.dateTo || null;
  const allowCurNodes = opts.allowCurrentSessionNodeIds && opts.allowCurrentSessionNodeIds.size
    ? opts.allowCurrentSessionNodeIds
    : null;

  const runSearch = (df: string | null, dt: string | null) =>
    hybridSearchChunks(q, {
      limit: Math.max(limit * 5, 24),
      excludeSessionId: opts.excludeSessionId || null,
      allowedSessionIds: opts.allowedSessionIds || null,
      allowCurrentSessionNodeIds: allowCurNodes,
      useRerank: opts.useRerank,
      includeSuperseded: evolution,
      dateFrom: df,
      dateTo: dt,
    });

  const collectPicked = (res: Awaited<ReturnType<typeof hybridSearchChunks>>) => {
    const out: Array<{ item: RecallItem; hit: SearchChunkHit; extraHit?: SearchChunkHit }> = [];
    const seenSessions = new Set<string>();
    for (const h of res.hits) {
      if (!passesRecallGate(h, {
        usedVector: res.usedVector,
        usedRerank: res.usedRerank,
        contentTermCount: res.contentTermCount,
        aggregation,
        anchored: out.length > 0,
      })) continue;

      if (seenSessions.has(h.sessionId)) {
        // 确定性同会话异 Block 合并：Top-1 会话若存在属于不同 blockId 的独立高置信命中（如初稿→修订终版），并入同一条目
        if (
          out.length > 0 &&
          out[0].hit.sessionId === h.sessionId &&
          !out[0].extraHit &&
          h.kind === 'message' &&
          h.nodeId &&
          h.nodeId !== out[0].hit.nodeId
        ) {
          const strongExtra = res.usedRerank
            ? (h.rerankScore ?? 0) >= 0.45
            : (h.strictHit || h.vecSim >= 0.65);
          if (strongExtra) {
            const bidA = out[0].hit.blockId || resolveNodeBlockId(h.sessionId, out[0].hit.nodeId);
            const bidB = h.blockId || resolveNodeBlockId(h.sessionId, h.nodeId);
            const sameBlock = Boolean(bidA && bidB && bidA === bidB);
            if (!sameBlock) out[0].extraHit = h;
          }
        }
        continue;
      }

      if (out.length >= limit) continue;
      seenSessions.add(h.sessionId);
      const sourceDate = h.sourceDate || formatDateYmd(h.sourceCreatedAt || h.updatedAt);
      out.push({
        item: {
          chunkId: h.chunkId,
          sessionId: h.sessionId,
          sessionTitle: h.sessionTitle,
          nodeId: h.nodeId,
          blockId: h.blockId || null,
          turnIndex: h.turnIndex ?? null,
          kind: h.kind,
          snippet: h.snippet,
          score: h.reranked && h.rerankScore !== undefined ? h.rerankScore : h.score,
          matchType: h.matchType,
          sourceDate: sourceDate || undefined,
          sourceCreatedAt: h.sourceCreatedAt || h.updatedAt || 0,
          section: h.section || undefined,
          reranked: h.reranked || undefined,
          rerankScore: h.rerankScore,
          supersededByBlockId: h.supersededByBlockId || null,
        },
        hit: h,
      });
    }
    return out;
  };

  const firstRes = await runSearch(dateFrom, dateTo);
  let stats = buildRecallDiagnostics(firstRes);
  let picked = collectPicked(firstRes);
  // 若自动时间窗过滤过严导致召回不足 2 条，自动回退无时间窗补全（严防边界日期误漏）
  if ((dateFrom || dateTo) && !opts.dateFrom && !opts.dateTo && picked.length < Math.min(2, limit)) {
    const broadRes = await runSearch(null, null);
    const broadStats = buildRecallDiagnostics(broadRes);
    stats = {
      rawHitCount: Math.max(stats.rawHitCount, broadStats.rawHitCount),
      rawTopVecSim: Math.max(stats.rawTopVecSim, broadStats.rawTopVecSim),
      strongVecSessions: Math.max(stats.strongVecSessions, broadStats.strongVecSessions),
      maxRerankScore: Math.max(stats.maxRerankScore, broadStats.maxRerankScore),
      usedVector: stats.usedVector || broadStats.usedVector,
      usedRerank: stats.usedRerank || broadStats.usedRerank,
    };
    const broadPicked = collectPicked(broadRes);
    const seen = new Set(picked.map((p) => p.item.sessionId));
    for (const bp of broadPicked) {
      if (seen.has(bp.item.sessionId)) continue;
      seen.add(bp.item.sessionId);
      picked.push(bp);
      if (picked.length >= limit) break;
    }
  }

  if (!picked.length) return { items: [], promptBlock: '', stats };

  const lines: string[] = [
    '【跨会话历史参考】以下是用户此前在其他对话中留下的高相关历史片段或工作记忆（每条均标明记录日期与相关度排名；若不同日期的记录存在状态、数量、位置、偏好、预算或方案变更，请以较新日期的事实为准作答；若与当前对话的最新要求冲突，一律以当前对话为准）：',
  ];
  let budget = maxChars;
  const accepted: RecallItem[] = [];
  const perRestFloor = Math.min(1600, Math.floor(maxChars / Math.max(1, picked.length * 1.4)));

  interface RenderedRecallEntry {
    item: RecallItem;
    relRank: number;
    sourceTs: number;
    sourceDate: string;
    kindLabel: string;
    secTag: string;
    linkTag: string;
    truncated: boolean;
    superseded: boolean;
    finalEntry: string;
  }
  const renderedEntries: RenderedRecallEntry[] = [];

  // 第一步：严格按相关性降序分配字数预算，确保高相关证据优先拿满预算
  for (let i = 0; i < picked.length; i += 1) {
    const { item, hit, extraHit } = picked[i];
    const kindLabel = item.kind === 'memory' ? '工作记忆' : '历史消息';
    const exposeEscapeHatch = opts.exposeEscapeHatch !== false;
    const secTag = item.section && item.section !== '工作记忆' ? ` · ${item.section}` : '';
    const linkTag = `link: sessionId=${item.sessionId}${item.blockId ? ` blockId=${item.blockId}` : ''}`;
    const estHeadLen = 128 + (item.sessionTitle?.length || 0) + secTag.length + linkTag.length;
    const estRoom = budget - estHeadLen;
    if (estRoom < 60) break;

    const reserveForRest = (picked.length - 1 - i) * perRestFloor;
    const itemCap = Math.min(estRoom, i === 0 ? 4500 : 3200, Math.max(perRestFloor, estRoom - reserveForRest));

    const nodeScope = opts.excludeSessionId && hit.sessionId === opts.excludeSessionId ? allowCurNodes : null;
    let body = '';
    const truncatedRefs: Array<{ blockId: string; totalChars: number }> = [];
    const pushTruncatedRef = (blockId: string | null, totalChars: number) => {
      if (!blockId || truncatedRefs.some((r) => r.blockId === blockId)) return;
      truncatedRefs.push({ blockId, totalChars });
    };

    if (extraHit) {
      const s = getSession(hit.sessionId);
      const orderMap = new Map<string, number>();
      if (s) pathOf(s).forEach((n, idx) => orderMap.set(n.id, idx));
      const pair = [hit, extraHit].sort((a, b) => {
        const ia = a.nodeId ? (orderMap.get(a.nodeId) ?? 0) : 0;
        const ib = b.nodeId ? (orderMap.get(b.nodeId) ?? 0) : 0;
        return ia - ib;
      });
      const halfBudget = Math.min(Math.floor((itemCap - 8) / 2), 2200);
      const r1 = stitchAdjacentChunksWithMeta(pair[0], halfBudget, nodeScope, exposeEscapeHatch);
      const p1 = r1.text.trim();
      if (r1.truncated) pushTruncatedRef(r1.blockId, r1.totalChars);
      const r2 = stitchAdjacentChunksWithMeta(pair[1], Math.min(itemCap - p1.length - 6, 2200), nodeScope, exposeEscapeHatch);
      const p2 = r2.text.trim();
      if (r2.truncated) pushTruncatedRef(r2.blockId, r2.totalChars);
      body = [p1, p2].filter(Boolean).join('\n---\n');
    } else {
      const r = stitchAdjacentChunksWithMeta(hit, itemCap, nodeScope, exposeEscapeHatch);
      body = String(r.text || item.snippet || '').trim();
      if (r.truncated || body.length > estRoom) {
        pushTruncatedRef(r.blockId || item.blockId || null, Math.max(r.totalChars, body.length));
      }
    }

    const room = budget - estHeadLen;
    if (room < 60) break;

    if (body.length > room && !truncatedRefs.length && (item.blockId || hit.blockId)) {
      pushTruncatedRef(item.blockId || hit.blockId || null, body.length);
    }

    const truncNote = truncatedRefs.length
      ? exposeEscapeHatch
        ? `\n[截断提示: ${truncatedRefs.map((r) => `blockId=${r.blockId}（原文共 ${r.totalChars} 字）`).join('，')}，上方已截断；如需完整原文做精细规划或核验，可调用 memory_read_block(blockId="${truncatedRefs[0].blockId}", offset=0) 分页读全（或传 match="关键词" 全文核验）]`
        : `\n[截断提示: ${truncatedRefs.map((r) => `blockId=${r.blockId}（原文共 ${r.totalChars} 字）`).join('，')}，以上为局部截取，未展示完整内容，切勿凭局部断言某项不存在]`
      : '';
    const bodyRoom = truncNote && room > truncNote.length + 80 ? room - truncNote.length : room;
    const clippedBody = body.length > bodyRoom ? `${body.slice(0, Math.max(40, bodyRoom - 1))}…` : body;
    const finalEntry = truncNote && room > truncNote.length + 80 ? `${clippedBody}${truncNote}` : clippedBody;
    budget -= estHeadLen + finalEntry.length;
    accepted.push(item);
    renderedEntries.push({
      item,
      relRank: i + 1,
      sourceTs: item.sourceCreatedAt || hit.sourceCreatedAt || hit.updatedAt || 0,
      sourceDate: item.sourceDate || '',
      kindLabel,
      secTag,
      linkTag,
      truncated: truncatedRefs.length > 0,
      superseded: Boolean(item.supersededByBlockId),
      finalEntry,
    });
  }

  // 第二步：分完预算后附加双视角时间轴，并对跨多日期的证据按时间升序呈现（旧 → 新），保留相关度排名标牌
  const timelineHeader = buildTimelineHeader(
    renderedEntries.map((e) => ({
      relRank: e.relRank,
      labelPrefix: '历史',
      sourceDate: e.sourceDate || undefined,
      sourceCreatedAt: e.sourceTs || undefined,
      title: e.item.sessionTitle || '历史对话',
      superseded: e.superseded,
    })),
  );
  if (timelineHeader) lines.push(timelineHeader);

  const shouldChrono = opts.chronologicalOrder !== false && Boolean(timelineHeader);
  const displayEntries = shouldChrono
    ? [...renderedEntries].sort((a, b) => {
        if (a.sourceTs && b.sourceTs && a.sourceTs !== b.sourceTs) return a.sourceTs - b.sourceTs;
        if (a.sourceDate !== b.sourceDate) return a.sourceDate.localeCompare(b.sourceDate);
        return a.relRank - b.relRank;
      })
    : renderedEntries;

  for (let idx = 0; idx < displayEntries.length; idx += 1) {
    const e = displayEntries[idx];
    const dateTag = e.sourceDate ? `[${e.sourceDate}] ` : '';
    const badges: string[] = [`相关度第${e.relRank}${e.relRank === 1 ? '·最相关' : ''}`];
    if (shouldChrono && idx === displayEntries.length - 1) badges.push('最新记录');
    if (e.superseded) badges.push('已被后续更新取代');
    badges.push(e.truncated ? '局部截断' : '完整呈现');
    const header = `\n[历史#${e.relRank} · ${dateTag}《${e.item.sessionTitle}》${e.secTag} · ${e.kindLabel} | ${e.linkTag} | ${badges.join(' · ')}]\n`;
    lines.push(`${header}${e.finalEntry}`);
  }

  return {
    items: accepted,
    promptBlock: accepted.length ? lines.join('') : '',
    stats,
  };
}
