/**
 * 流前 Agentic 多步历史检索子循环（Retrieval v3.3 · 纯图书管理员架构）。
 *
 * 核心分工不变式：
 *   1. 子代理（非思考快速模型）只当「图书管理员」：通过 `search_history` 与 `read_session` 定位并筛选
 *      真正相关的历史会话（输出结构化 JSON `selected` 与 `noEvidence`），绝不写二手散文总结、绝不做算术、
 *      绝不替主模型下结论，避免非思考模型的二手推断锚定或污染主模型；
 *   2. 高保真一手原话直呈主模型：所有被选中的会话统一通过多轮原话渲染器（合并同会话多轮命中、保留配对问答、
 *      补齐同场其余 user 轮与尾轮、公平分桶 18K 预算）原样交由主代理独立推理、计算与裁决；
 *   3. 严格采纳拒答与去噪：子代理确认 `noEvidence: true` 时返回空召回，不再将未精排的粗排噪音倒灌给主模型；
 *   4. 硬安全预算：最多 4 轮、10 次工具调用、24 秒超时、支持已压缩当前会话水位线前节点按需召回、异常 fail-open 回退 Stage 0。
 */
import { getConfig, getDb } from './host.js';
import { errorMessage, isAbortError } from './errors.js';
import {
  buildTimelineHeader,
  hasNestedRelationCue,
  isComplexHistoryQuery,
  isEvolutionQuery,
  recallCrossSessionMemory,
  shouldEscalateFromStage0,
} from './rag-recall.js';
import { applySearchSortBy, hybridSearchChunks, type SearchChunkHit, type SearchSortBy } from './search.js';
import { getSession, listSessionHeads, pathOf } from './host.js';
import { getBlock, listBlockDetails, readBlockDetail, resolveNodeBlockId, searchBlockDetails } from './block-store.js';
import { formatDateYmd, parseSearchQuery } from './tokenizer.js';
import { recordUsage } from './host.js';
import {
  buildProfileSourceGroundings,
  formatCoreProfileDigestForPrompt,
  getCoreProfileDigest,
  matchProfileFacts,
} from './user-profile.js';
import { extractJsonObject, isDeepSeekModel, resolveEndpointUrl, SAFE_ID_RE, VALID_DETAIL_KINDS } from './utils.js';
import type { BlockDetailKind, ChatNode, ProfileRecallItem, RecallItem, RecallTraceStep } from './types.js';

const MAX_ROUNDS = 4;
const MAX_TOOL_CALLS = 10;
const TOTAL_TIMEOUT_MS = 24_000;
const TOTAL_PROMPT_BUDGET = 20_000;

function agenticRecallModel(): string {
  return (process.env.AGENTIC_RECALL_MODEL || 'deepseek-flash').trim() || 'deepseek-flash';
}

const AGENT_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'search_history',
      description: '检索用户的历史对话片段（按会话去重并附真实日期）。面对盘点、计数或容易用不同具体名词表达的话题，应并发发出 2-3 条含具体同义词/下位词的子查询，必要时带上 dateFrom/dateTo 时间范围。',
      parameters: {
        type: 'object',
        properties: {
          query: {
            type: 'string',
            description: '聚焦实体的搜索词（可包含具体示例/同义词/下位词，如搜植物时拆出"绿植 盆栽 多肉 龟背竹 虎皮兰"）',
          },
          dateFrom: {
            type: 'string',
            description: '可选起始日期 YYYY-MM-DD（对相对时间如"上个月/最近两周"建议多给 7 天缓冲）',
          },
          dateTo: {
            type: 'string',
            description: '可选结束日期 YYYY-MM-DD',
          },
          role: {
            type: 'string',
            enum: ['user', 'assistant', 'all'],
            description: '默认 user（查用户本人的经历/购买/习惯/事实）；若明确追问"助手上次说了什么/推荐了什么/写的方案或表格"传 assistant 或 all',
          },
          limit: {
            type: 'integer',
            description: '返回的不同历史会话数（默认 8，上限 12）',
          },
          sortBy: {
            type: 'string',
            enum: ['relevance', 'time_asc', 'time_desc'],
            description: '可选排序视角：默认 relevance（相关度）；排查先后顺序或偏好演变过程传 time_asc；查最近最新变更传 time_desc',
          },
        },
        required: ['query'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'read_session',
      description: '按 sessionId 读取某条历史会话的活跃路径轮次原文（包含用户发言、助手回复与关联外部细节 detailId 指针），用于核实精确数量、日期或跨轮细节。',
      parameters: {
        type: 'object',
        properties: {
          sessionId: { type: 'string', description: 'search_history 返回的 sessionId' },
          focus: { type: 'string', description: '可选关注关键词，用于优先截取相关轮次' },
        },
        required: ['sessionId'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'read_detail',
      description: '按 detailId 懒加载某条历史问答 Block 挂载的 Tier 3 外部细节冷快照（联网搜索 URL/来源、MCP/工具原始输出、网页无障碍树快照、历史附件原文或工作台数据）。支持 focus 居中截取、offset/limit 精确翻页，或传 match 对原件 100% 全文核验关键词是否存在。',
      parameters: {
        type: 'object',
        properties: {
          detailId: { type: 'string', description: 'read_session 或 search_details 返回的 detailId（形如 dt-...）' },
          focus: { type: 'string', description: '可选关注关键词（未传 offset/match 时用于居中截取超长外部输出）' },
          offset: { type: 'integer', minimum: 0, description: '可选精确分页起始字符偏移量（传 0 从头看，或传 nextOffset 续读）' },
          limit: { type: 'integer', minimum: 500, maximum: 6000, description: '可选单次最多读取字符数（默认 4000，最大 6000）' },
          match: { type: 'string', description: '可选全文精确核验关键词（大小写不敏感，支持 | 分隔多词）；100% 扫描原件并返回命中数与上下文行，适合查具体选项/数字或证伪假前提' },
        },
        required: ['detailId'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'search_details',
      description: '直接按关键词全库反查全部已归档的 Tier 3 外部细节冷快照（网页无障碍树、下拉菜单/弹窗状态变化、工具输出、终端日志、附件或工作台）。其中「状态变化（新展开菜单/弹窗/值翻转）」权重最高（4×），可一秒从数百个相似页面中锁死真正触发交互或包含目标字段的 detailId，随后用 read_detail 精读核验。',
      parameters: {
        type: 'object',
        properties: {
          query: {
            type: 'string',
            description: '聚焦实体的搜索词（如按钮/下拉项/弹窗名、表单字段、报错文字或附件关键词）',
          },
          kind: {
            type: 'string',
            enum: ['web_search', 'tool_call', 'mcp_tool', 'attachment', 'surface', 'reasoning'],
            description: '可选：限定细节类型',
          },
          limit: {
            type: 'integer',
            minimum: 1,
            maximum: 12,
            description: '返回最多条数（默认 8，上限 12）',
          },
        },
        required: ['query'],
      },
    },
  },
];

const AGENT_SYSTEM_PROMPT = `你是跨会话历史记忆「图书管理员」。你的唯一职责是在主模型作答前，通过调用 search_history、search_details、read_session 和 read_detail 工具定位并筛选出真正相关的历史会话与细节，把干净的一手原文交由主模型独立推理。

检索策略：
1. 首轮可并发调用 2-3 次 search_history 或 search_details：
   - 若用户追问**具体的网页界面元素、下拉菜单选项、弹窗内容、表单字段/状态、报错文本、工具原始输出或附件细节**，或当 search_history 命中过多相似页面、线索偏弱时，**优先调用 search_details 直接全库反查 Tier 3 冷箱**（状态变化/步间增量权重更高，可直接定位到唯一触发交互的 detailId）；
   - 若涉及盘点/计数/汇总（如「买过几种植物 / 看过几个医生 / 做过几个项目」），请拆出不同的具体下位词或表述角度分别调用 search_history；
   - 若涉及相对时间（如「上个月 / 最近两周 / 今年」），结合今天日期推算宽松的 dateFrom/dateTo（多留 7 天缓冲）；
   - 若涉及两跳事件（如「看医生前一天几点睡的」），第一轮先定位锚点事件拿到准确日期，第二轮再带日期窗查关联事件；
   - 若追问助手曾给出的表格、清单、排班或方案，请在 search_history 传 role="all" 或 "assistant"，并对命中的长会话调用 read_session 核对尾轮终版。
2. 审阅返回的带日期片段与冷箱反查结果：若某候选会话可能藏有跨轮细节、长表格或修订版，用 read_session 精读确认；对 search_details 或 read_session 给出的目标 detailId，用 read_detail 按需打开（超长快照可用 offset 翻页或用 match 做 100% 全文关键词核验）；确认足够后立刻结束工具调用。
   - **高效收口原则**：若首轮或第 2 轮已命中高相关会话或精确全词冷箱（精确全词命中 >= 1）并确认了核心线索，**立刻结束工具调用输出 JSON**，不要继续发散探索或重复搜索已命中的主题（下游主模型自带只读核验工具可按需补查）；若连续 2 次冷箱反查精确全词命中均为 0，不要继续盲搜冷箱，直接基于已有线索收口。
3. **最终只输出单个合法 JSON 对象（严禁 Markdown 代码块围栏、严禁长篇散文总结、严禁自行算加减或下最终结论、严禁编造不存在的 sessionId/blockId/detailId — 程序只信任你返回的真实编号并直接从原件搬运）**：
   {"selected":[{"sessionId":"最相关会话的sessionId","blockIds":["可选命中blockId"],"detailIds":["可选相关detailId"],"focus":"可选：1-4个核心关键词便于定位原话"}],"noEvidence":false}
4. 筛选准则：
   - 按相关程度从高到低排列 selected（最多 10 条），**剔除明显无关的检索噪音会话与无效 detailId**；
   - 凡是包含相关事实、数字、日期或可能有助于主模型核验的候选会话与 detailId，宁可放入 selected 交由主模型判断，切勿擅自做算术或按边界日期提前排除；
   - **只有当你确认检索到的所有片段与冷箱都与用户所问的主题、实体或前提完全无关（历史中不存在可回答该问题的记录）时**，才返回 {"selected":[],"noEvidence":true}。`;

interface DsToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}

interface DsMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | null;
  tool_calls?: DsToolCall[];
  tool_call_id?: string;
}

export function shouldUseAgenticRecall(
  query: string,
  opts?: {
    excludeSessionId?: string | null;
    allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
    forceAgentic?: boolean;
  },
): boolean {
  const cfg = getConfig();
  if (!cfg.apiKey) return false;
  if (!opts?.forceAgentic && cfg.agenticRecall === false) return false;
  if (!opts?.forceAgentic && !isComplexHistoryQuery(query)) return false;

  // 至少有 2 条可检索的历史会话（或当前会话已有压缩水位线前多轮历史）时启动多步检索
  if (opts?.allowCurrentSessionNodeIds && opts.allowCurrentSessionNodeIds.size >= 2) return true;
  const otherSessions = listSessionHeads().filter((s) => s.id !== opts?.excludeSessionId);
  return otherSessions.length >= 2;
}

export interface AgenticRecallResult {
  items: RecallItem[];
  promptBlock: string;
  trace: RecallTraceStep[];
  summary: string;
  usedAgentic: boolean;
  noEvidence?: boolean;
}

interface CollectedSessionEvidence {
  item: RecallItem;
  hitNodeIds: Set<string>;
  hitBlockIds: Set<string>;
  focusTerms: Set<string>;
  readByAgent: boolean;
  readContent?: string;
  readTruncatedBlocks?: Map<string, number>;
  fallbackText?: string;
}

interface CollectedDetailEvidence {
  detailId: string;
  sessionId: string;
  blockId: string;
  text: string;
  segments: Array<{ key: string; text: string }>;
  totalChars: number;
  hasMore: boolean;
  nextOffset: number | null;
  verifiedFull?: boolean;
  totalMatches?: number;
}

function buildRecallItemFromHit(h: SearchChunkHit): RecallItem {
  const sourceDate = h.sourceDate || formatDateYmd(h.sourceCreatedAt || h.updatedAt);
  return {
    chunkId: h.chunkId,
    sessionId: h.sessionId,
    sessionTitle: h.sessionTitle,
    nodeId: h.nodeId,
    blockId: h.blockId || null,
    turnIndex: h.turnIndex ?? null,
    kind: h.kind,
    snippet: h.snippet,
    score: h.score,
    matchType: h.matchType,
    sourceDate: sourceDate || undefined,
    sourceCreatedAt: h.sourceCreatedAt || h.updatedAt || 0,
    section: h.section || undefined,
    reranked: h.reranked || undefined,
    rerankScore: h.rerankScore,
    supersededByBlockId: h.supersededByBlockId || null,
  };
}

function addFocusTerms(target: Set<string>, text: string): void {
  const s = String(text || '').trim();
  if (!s) return;
  for (const t of parseSearchQuery(s).bm25Terms) {
    if (t.length >= 2) target.add(t);
  }
  for (const w of s.split(/[\s,，、/;；:：()（）]+/)) {
    const clean = w.trim().toLowerCase();
    if (clean.length >= 2 && clean.length <= 32) target.add(clean);
  }
}

/** 围绕匹配关键词居中截取超长轮次；若无词命中则保留头尾（防止长方案/表格末尾的预算与终版结论被腰斩） */
function sliceCenteredAroundTokens(text: string, tokens: string[], budget: number): string {
  if (text.length <= budget) return text;
  const lower = text.toLowerCase();
  const sorted = [...tokens].sort((a, b) => b.length - a.length);
  let matchPos = -1;
  for (const t of sorted) {
    if (t.length < 2) continue;
    const at = lower.indexOf(t.toLowerCase());
    if (at >= 0) {
      matchPos = at;
      break;
    }
  }
  if (matchPos >= 0) {
    const before = Math.floor(budget * 0.35);
    let start = Math.max(0, matchPos - before);
    let end = Math.min(text.length, start + budget);
    if (end - start < budget && start > 0) start = Math.max(0, end - budget);
    return `${start > 0 ? '…' : ''}${text.slice(start, end).trim()}${end < text.length ? '…' : ''}`;
  }
  const headLen = Math.floor(budget * 0.55);
  const tailLen = Math.max(120, budget - headLen - 5);
  return `${text.slice(0, headLen).trim()}\n…\n${text.slice(-tailLen).trim()}`;
}

/**
 * 统一的高保真多轮会话证据渲染器（消除 Stage 2 单轮失明与同会话覆盖）：
 *   - 若子代理已显式调用 read_session，直接使用其 P1 优先精读结果；
 *   - 否则合并该会话全部命中的 hitNodeIds + 配对轮 + 同场其余全部 user 轮 + 紧邻追答与末 2 轮，按原对话时序输出。
 */
function renderSessionEvidenceWithMeta(
  sessionId: string,
  entry: CollectedSessionEvidence,
  budget: number,
  allowedNodeIds?: ReadonlySet<string> | null,
): { text: string; truncatedBlocks: Map<string, number> } {
  const truncatedBlocks = new Map<string, number>();
  if (entry.readTruncatedBlocks) {
    for (const [bid, chars] of entry.readTruncatedBlocks.entries()) {
      truncatedBlocks.set(bid, chars);
    }
  }
  if (entry.readByAgent && entry.readContent) {
    const over = entry.readContent.length > budget;
    if (over && truncatedBlocks.size === 0) {
      const fallbackBid = [...entry.hitBlockIds][0] || entry.item.blockId || null;
      if (fallbackBid) truncatedBlocks.set(fallbackBid, entry.readContent.length);
    }
    return {
      text: over ? `${entry.readContent.slice(0, Math.max(80, budget - 1))}…` : entry.readContent,
      truncatedBlocks,
    };
  }

  const sess = getSession(sessionId);
  if (!sess) {
    const raw = String(entry.fallbackText || entry.item.snippet || '').trim();
    return { text: raw.slice(0, budget), truncatedBlocks };
  }
  let nodes: ChatNode[] = pathOf(sess);
  if (allowedNodeIds) {
    nodes = nodes.filter((n) => allowedNodeIds.has(n.id));
  }
  if (!nodes.length) {
    const raw = String(entry.fallbackText || entry.item.snippet || '').trim();
    return { text: raw.slice(0, budget), truncatedBlocks };
  }

  const focusList = [...entry.focusTerms];
  const nonEmptyIndices: number[] = [];
  const rawTexts: string[] = [];
  for (let i = 0; i < nodes.length; i += 1) {
    const raw = String(nodes[i].content || '').replace(/\s+/g, ' ').trim();
    rawTexts.push(raw);
    if (raw) nonEmptyIndices.push(i);
  }
  if (!nonEmptyIndices.length) {
    const raw = String(entry.fallbackText || entry.item.snippet || '').trim();
    return { text: raw.slice(0, budget), truncatedBlocks };
  }

  const markNodeTruncated = (nodeIdx: number) => {
    const n = nodes[nodeIdx];
    if (!n) return;
    const bid = resolveNodeBlockId(sess.id, n.id);
    if (!bid) return;
    const blk = getBlock(bid);
    let total = rawTexts[nodeIdx].length;
    if (blk) {
      const uLen = blk.userNodeId ? String(nodes.find((x) => x.id === blk.userNodeId)?.content || '').trim().length : 0;
      const aLen = blk.assistantNodeId ? String(nodes.find((x) => x.id === blk.assistantNodeId)?.content || '').trim().length : 0;
      total = Math.max(total, uLen + aLen);
    }
    truncatedBlocks.set(bid, Math.max(truncatedBlocks.get(bid) || 0, total));
  };

  const selected = new Map<number, string>();
  let used = 0;
  const addTurn = (idx: number, cap: number): number => {
    if (selected.has(idx) || idx < 0 || idx >= nodes.length || cap < 40) return 0;
    const raw = rawTexts[idx];
    if (!raw) return 0;
    const n = nodes[idx];
    const d = formatDateYmd(n.createdAt || sess.updatedAt);
    const prefix = `[#${idx + 1} ${n.role === 'user' ? '用户' : '助手'}${d ? ` ${d}` : ''}] `;
    const textCap = Math.min(cap, budget - used - prefix.length - 1);
    if (textCap < 40) {
      markNodeTruncated(idx);
      return 0;
    }
    if (raw.length > textCap) markNodeTruncated(idx);
    const clipped = sliceCenteredAroundTokens(raw, focusList, textCap);
    const line = `${prefix}${clipped}`;
    selected.set(idx, line);
    used += line.length + 1;
    return line.length + 1;
  };

  // Priority 1: 合并全部 search_history 命中轮次 + 配对问答轮
  const hitIndices: number[] = [];
  for (let i = 0; i < nodes.length; i += 1) {
    if (entry.hitNodeIds.has(nodes[i].id)) hitIndices.push(i);
  }
  if (!hitIndices.length) {
    const firstUser = nonEmptyIndices.find((i) => nodes[i].role === 'user');
    hitIndices.push(firstUser ?? nonEmptyIndices[0]);
  }

  const hasOtherTurns = nonEmptyIndices.length > 2;
  const p1TurnCap = hasOtherTurns ? Math.min(1800, Math.floor(budget * 0.45)) : Math.min(2800, budget);
  const p1PairCap = hasOtherTurns ? Math.min(1400, Math.floor(budget * 0.35)) : Math.min(2600, budget);
  const followUpAssistIndices: number[] = [];

  for (const hi of hitIndices) {
    const role = nodes[hi].role;
    if (role === 'user') {
      addTurn(hi, p1TurnCap);
      if (hi + 1 < nodes.length && nodes[hi + 1].role === 'assistant') addTurn(hi + 1, p1PairCap);
      if (hi + 3 < nodes.length && nodes[hi + 3].role === 'assistant') followUpAssistIndices.push(hi + 3);
    } else if (role === 'assistant') {
      if (hi - 1 >= 0 && nodes[hi - 1].role === 'user') addTurn(hi - 1, Math.min(700, p1PairCap));
      addTurn(hi, p1TurnCap);
      if (hi + 2 < nodes.length && nodes[hi + 2].role === 'assistant') followUpAssistIndices.push(hi + 2);
    } else {
      addTurn(hi, p1TurnCap);
    }
  }

  // Priority 2: 同会话其余全部 user 轮（为紧邻追答与末轮预留保底空间）
  const otherUsers = nonEmptyIndices.filter((i) => !selected.has(i) && nodes[i].role === 'user');
  const tailIndices = nonEmptyIndices.slice(-2).filter((i) => !selected.has(i));
  const extraAssists = [...new Set([...followUpAssistIndices, ...tailIndices.filter((i) => nodes[i].role === 'assistant')])]
    .filter((i) => !selected.has(i) && i >= 0 && i < nodes.length);

  let rem = budget - used;
  if (otherUsers.length && rem >= 100) {
    const reserveAssist = extraAssists.length && rem > 1200 ? Math.min(900, Math.floor(rem * 0.32)) : 0;
    let userBudget = rem - reserveAssist;
    for (let k = 0; k < otherUsers.length; k += 1) {
      const idx = otherUsers[k];
      const left = otherUsers.length - k;
      const share = Math.max(120, Math.min(520, Math.floor((userBudget - 24 * left) / left)));
      const spent = addTurn(idx, Math.min(share, userBudget - 24));
      userBudget -= spent;
    }
  }

  // Priority 3: 紧邻追答助手轮 + 会话末 2 轮（防止未调 read_session 时漏掉修订尾表）
  for (const ai of extraAssists) {
    rem = budget - used;
    if (rem < 140) break;
    addTurn(ai, Math.min(1100, rem - 24));
  }

  const ordered = [...selected.entries()].sort((a, b) => a[0] - b[0]);
  return { text: ordered.map((e) => e[1]).join('\n'), truncatedBlocks };
}

/** 解析图书管理员子代理的结构化筛选结果（支持 JSON 精准选集/拒答，并兼容非 JSON 兜底） */
function parseAgentSelection(
  rawText: string,
  collectedBySession: Map<string, CollectedSessionEvidence>,
  collectedDetails: Map<string, CollectedDetailEvidence>,
  excludeSid: string | null,
  allowedSessions: ReadonlySet<string> | null,
  allowCurrentNodes: ReadonlySet<string> | null,
): { selected: CollectedSessionEvidence[]; selectedDetailIds: string[]; noEvidence: boolean } {
  const canUseSession = (sid: string): boolean => {
    if (!sid) return false;
    if (sid === excludeSid) return Boolean(allowCurrentNodes && allowCurrentNodes.size > 0);
    if (allowedSessions && !allowedSessions.has(sid)) return false;
    return true;
  };

  const ensureEntry = (sid: string, focus?: string, blockIds?: string[]): CollectedSessionEvidence | null => {
    if (!canUseSession(sid)) return null;
    let entry = collectedBySession.get(sid);
    if (!entry) {
      const sess = getSession(sid);
      if (!sess) return null;
      let nodes = pathOf(sess);
      if (sid === excludeSid && allowCurrentNodes) {
        nodes = nodes.filter((n) => allowCurrentNodes.has(n.id));
      }
      if (!nodes.length) return null;
      const firstUser = nodes.find((n) => n.role === 'user') || nodes[0];
      const d = formatDateYmd(firstUser.createdAt || sess.updatedAt);
      entry = {
        item: {
          chunkId: `${sess.id}:${firstUser.id}:0`,
          sessionId: sess.id,
          sessionTitle: sess.title || '新对话',
          nodeId: firstUser.id,
          blockId: resolveNodeBlockId(sess.id, firstUser.id),
          kind: 'message',
          snippet: String(firstUser.content || '').slice(0, 88),
          score: 1.0,
          matchType: 'hybrid',
          sourceDate: d || undefined,
          sourceCreatedAt: firstUser.createdAt || sess.updatedAt || 0,
        },
        hitNodeIds: new Set<string>([firstUser.id]),
        hitBlockIds: new Set<string>(),
        focusTerms: new Set<string>(),
        readByAgent: false,
      };
      collectedBySession.set(sid, entry);
    }
    if (focus) addFocusTerms(entry.focusTerms, focus);
    if (Array.isArray(blockIds)) {
      for (const bid of blockIds) {
        const cleanBid = String(bid || '').trim();
        if (!cleanBid) continue;
        entry.hitBlockIds.add(cleanBid);
        const blk = getBlock(cleanBid);
        if (blk?.userNodeId) entry.hitNodeIds.add(blk.userNodeId);
        if (blk?.assistantNodeId) entry.hitNodeIds.add(blk.assistantNodeId);
      }
    }
    return entry;
  };

  const parsed = extractJsonObject(rawText);
  if (parsed) {
    const rawList = Array.isArray(parsed.selected)
      ? parsed.selected
      : (Array.isArray(parsed.selectedSessionIds) ? parsed.selectedSessionIds : null);
    const explicitNoEvidence = parsed.noEvidence === true;
    const resolved: CollectedSessionEvidence[] = [];
    const seen = new Set<string>();
    const pickedDetails: string[] = [];
    const seenDetails = new Set<string>();
    let explicitDetailFieldProvided = Array.isArray(parsed.detailIds);

    const isValidDetailId = (did: string): boolean => {
      if (!did || !SAFE_ID_RE.test(did)) return false;
      if (collectedDetails.has(did)) return true;
      try {
        const row = getDb().get('blockDetails', { id: did }) as Record<string, unknown> | null;
        if (!row || typeof row.sessionId !== 'string') return false;
        if (!canUseSession(row.sessionId)) return false;
        if (row.sessionId === excludeSid) {
          return typeof row.nodeId === 'string' && Boolean(allowCurrentNodes?.has(row.nodeId));
        }
        return true;
      } catch {
        return false;
      }
    };

    if (Array.isArray(parsed.detailIds)) {
      for (const rawDid of parsed.detailIds) {
        const did = String(rawDid || '').trim();
        if (did && !seenDetails.has(did) && isValidDetailId(did)) {
          seenDetails.add(did);
          pickedDetails.push(did);
        }
      }
    }

    if (rawList) {
      for (const item of rawList) {
        let sid = '';
        let focus = '';
        let blockIds: string[] | undefined;
        let detailIds: string[] = [];
        if (typeof item === 'string') {
          sid = item.trim();
        } else if (item && typeof item === 'object') {
          const rec = item as Record<string, unknown>;
          sid = String(rec.sessionId || rec.id || '').trim();
          focus = String(rec.focus || '').trim();
          if (Array.isArray(rec.blockIds)) blockIds = rec.blockIds.map((x) => String(x || '').trim()).filter(Boolean);
          if (Array.isArray(rec.detailIds)) {
            explicitDetailFieldProvided = true;
            detailIds = rec.detailIds.map((x) => String(x || '').trim()).filter(Boolean);
          }
        }
        for (const did of detailIds) {
          if (did && !seenDetails.has(did) && isValidDetailId(did)) {
            seenDetails.add(did);
            pickedDetails.push(did);
          }
        }
        if (!sid || seen.has(sid)) continue;
        const entry = ensureEntry(sid, focus, blockIds);
        if (entry) {
          seen.add(sid);
          resolved.push(entry);
        }
      }
    }

    // 若管理员在 JSON 中未显式提供 detailIds（或提供的均无效），才自动补齐所选会话中已读过的外部细节；
    // 若管理员已显式指定有效 detailIds，则尊重其筛选，绝不把已排查排除的噪音箱子硬塞给主模型。
    if (!explicitDetailFieldProvided || pickedDetails.length === 0) {
      const selectedSids = new Set(resolved.map((e) => e.item.sessionId));
      for (const d of collectedDetails.values()) {
        if (selectedSids.has(d.sessionId) && !seenDetails.has(d.detailId)) {
          seenDetails.add(d.detailId);
          pickedDetails.push(d.detailId);
        }
      }
    }

    if (resolved.length > 0 || pickedDetails.length > 0) {
      return { selected: resolved.slice(0, 10), selectedDetailIds: pickedDetails.slice(0, 6), noEvidence: false };
    }
    if (explicitNoEvidence) {
      return { selected: [], selectedDetailIds: [], noEvidence: true };
    }
  }

  // 非 JSON 兜底（兼容旧式文本回复或达到最大轮次强制终止）
  const text = String(rawText || '').trim();
  const mentioned: CollectedSessionEvidence[] = [];
  const seenMention = new Set<string>();
  if (text) {
    for (const [sid, entry] of collectedBySession.entries()) {
      if (text.includes(sid) && !seenMention.has(sid)) {
        seenMention.add(sid);
        mentioned.push(entry);
      }
    }
  }
  if (mentioned.length > 0) {
    for (const [sid, entry] of collectedBySession.entries()) {
      if (entry.readByAgent && !seenMention.has(sid)) {
        seenMention.add(sid);
        mentioned.push(entry);
      }
    }
    const selSids = new Set(mentioned.map((e) => e.item.sessionId));
    const detIds = [...collectedDetails.values()].filter((d) => selSids.has(d.sessionId)).map((d) => d.detailId).slice(0, 6);
    return { selected: mentioned.slice(0, 10), selectedDetailIds: detIds, noEvidence: false };
  }

  const anyRead = [...collectedBySession.values()].some((e) => e.readByAgent) || collectedDetails.size > 0;
  if (!anyRead && /(?:未找到(?:明确)?相关的历史记录|未查到.*相关.*记录|no relevant (?:past |conversation )?(?:records?|history|evidence) found)/i.test(text)) {
    return { selected: [], selectedDetailIds: [], noEvidence: true };
  }

  const fallback = [...collectedBySession.values()]
    .sort((a, b) => (Number(b.readByAgent) - Number(a.readByAgent)) || (b.item.score - a.item.score))
    .slice(0, 10);
  const fbSids = new Set(fallback.map((e) => e.item.sessionId));
  const detIds = [...collectedDetails.values()].filter((d) => fbSids.has(d.sessionId)).map((d) => d.detailId).slice(0, 6);
  return { selected: fallback, selectedDetailIds: detIds, noEvidence: fallback.length === 0 && detIds.length === 0 };
}

/** 运行流前多步历史检索子循环（失败或超时自动返回 null 供调用方无缝降级单轮召回） */
export async function runAgenticRecall(opts: {
  query: string;
  excludeSessionId?: string | null;
  allowedSessionIds?: ReadonlySet<string> | null;
  allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
  nowMs?: number;
  maxRounds?: number;
  maxToolCalls?: number;
  timeoutMs?: number;
  exposeEscapeHatch?: boolean;
  seedEvidence?: { items: RecallItem[]; promptBlock: string } | null;
  signal?: AbortSignal;
  onTrace?: (step: RecallTraceStep) => void;
}): Promise<AgenticRecallResult | null> {
  const cfg = getConfig();
  if (!cfg.apiKey) return null;
  const q = String(opts.query || '').trim();
  if (q.length < 2) return null;

  const maxRounds = Math.max(1, Math.min(5, opts.maxRounds ?? MAX_ROUNDS));
  const maxCalls = Math.max(1, Math.min(12, opts.maxToolCalls ?? MAX_TOOL_CALLS));
  const timeoutMs = Math.max(2000, Math.min(35_000, opts.timeoutMs ?? TOTAL_TIMEOUT_MS));
  const todayYmd = formatDateYmd(opts.nowMs || Date.now());
  const excludeSid = opts.excludeSessionId || null;
  const allowedSessions = opts.allowedSessionIds ?? null;
  const allowCurrentNodes = opts.allowCurrentSessionNodeIds && opts.allowCurrentSessionNodeIds.size
    ? opts.allowCurrentSessionNodeIds
    : null;
  if (allowedSessions && allowedSessions.size === 0 && !allowCurrentNodes) {
    return { items: [], promptBlock: '', trace: [], summary: '', usedAgentic: false, noEvidence: true };
  }

  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  const onAbort = () => ctl.abort();
  opts.signal?.addEventListener('abort', onAbort, { once: true });
  if (opts.signal?.aborted) ctl.abort();

  const endpoint = resolveEndpointUrl(String(cfg.baseUrl || 'https://api.deepseek.com'), 'chat/completions', /\/chat\/completions$/i);
  const model = agenticRecallModel();

  const hasSeed = Boolean(opts.seedEvidence && opts.seedEvidence.items.length > 0 && opts.seedEvidence.promptBlock.trim());
  const seedUserBlock = hasSeed
    ? `\n\n【Stage 0 初筛已命中的第 1 跳线索（可能仍缺少后续桥接跳）】\n${opts.seedEvidence!.promptBlock.slice(0, 4200)}\n\n【多跳续查要求】\n1. 先从上方第 1 跳线索中找出最新生效的中间实体/桥接概念（若同一实体有不同日期的更新记录，必须以最新日期为准；切勿靠常识脑补中间实体的属性，可能与历史记录冲突）；\n2. 立刻用该中间实体作为关键词调用 search_history 追查第 2 跳（若仍指向另一中间实体则继续追查第 3 跳，每一跳都要注意最新日期覆盖旧记录）；\n3. 最终 JSON 的 selected 中，请同时保留第 1 跳与后续每一跳的关键会话 sessionId，让主模型看到完整推理链。`
    : '';

  const messages: DsMessage[] = [
    { role: 'system', content: AGENT_SYSTEM_PROMPT },
    { role: 'user', content: `今天日期：${todayYmd}\n用户提问：${q}${seedUserBlock}` },
  ];

  const trace: RecallTraceStep[] = [];
  const collectedBySession = new Map<string, CollectedSessionEvidence>();
  const collectedDetails = new Map<string, CollectedDetailEvidence>();
  if (hasSeed) {
    for (const sit of opts.seedEvidence!.items) {
      if (!sit?.sessionId || collectedBySession.has(sit.sessionId)) continue;
      const fTerms = new Set<string>();
      addFocusTerms(fTerms, q);
      collectedBySession.set(sit.sessionId, {
        item: sit,
        hitNodeIds: new Set<string>(sit.nodeId ? [sit.nodeId] : []),
        hitBlockIds: new Set<string>(sit.blockId ? [sit.blockId] : []),
        focusTerms: fTerms,
        readByAgent: false,
        fallbackText: sit.snippet,
      });
    }
  }
  let totalCalls = 0;
  let summary = '';
  let focusedSessionHit = false;
  let focusedDetailHit = false;
  let consecutiveZeroStrictDetails = 0;
  let successfulReadCount = 0;
  let earlyExitTriggered = false;

  const callModel = async (withTools: boolean) => {
    const body: Record<string, unknown> = {
      model,
      stream: false,
      temperature: 0,
      messages,
    };
    if (isDeepSeekModel(model)) {
      body.thinking = { type: 'disabled' };
    }
    if (withTools) {
      body.tools = AGENT_TOOLS;
      body.tool_choice = 'auto';
    }
    const res = await fetch(endpoint, {
      method: 'POST',
      signal: ctl.signal,
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${cfg.apiKey}`,
      },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const raw = await res.text().catch(() => '');
      throw new Error(`Agentic 检索调用返回 ${res.status}${raw ? `：${raw.slice(0, 140)}` : ''}`);
    }
    const json = (await res.json()) as {
      choices?: Array<{ message?: DsMessage }>;
      usage?: unknown;
    };
    if (json.usage) {
      recordUsage({
        sessionId: excludeSid,
        source: 'recall',
        model,
        usage: json.usage,
      });
    }
    return json.choices?.[0]?.message || null;
  };

  try {
    for (let round = 0; round <= maxRounds; round += 1) {
      const allowTools = !earlyExitTriggered && round < maxRounds && totalCalls < maxCalls;
      if (earlyExitTriggered && !allowTools) {
        messages.push({
          role: 'user',
          content: '检索证据已充分，工具已关闭。请立即仅输出最终筛选 JSON（{"selected":[...],"noEvidence":false}），禁止输出工具调用或散文。',
        });
      }
      const msg = await callModel(allowTools);
      if (!msg) break;
      messages.push({
        role: 'assistant',
        content: msg.content ?? '',
        ...(Array.isArray(msg.tool_calls) && msg.tool_calls.length ? { tool_calls: msg.tool_calls } : {}),
      });

      const calls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
      if (!calls.length || !allowTools) {
        summary = String(msg.content || '').trim();
        break;
      }

      let roundHadSearch = false;
      for (const tc of calls) {
        if (totalCalls >= maxCalls) {
          messages.push({
            role: 'tool',
            tool_call_id: tc.id,
            content: '已达到单轮检索上限，请立即输出筛选结果 JSON（{"selected":[...],"noEvidence":false}）。',
          });
          continue;
        }
        totalCalls += 1;
        let args: Record<string, unknown> = {};
        try {
          const parsed = JSON.parse(tc.function?.arguments || '{}');
          if (parsed && typeof parsed === 'object') args = parsed as Record<string, unknown>;
        } catch { /* ignore bad args */ }

        if (tc.function?.name === 'search_history') {
          roundHadSearch = true;
          const subQ = String(args.query || q).trim().slice(0, 160);
          const df = /^\d{4}-\d{2}-\d{2}$/.test(String(args.dateFrom || '')) ? String(args.dateFrom) : null;
          const dt = /^\d{4}-\d{2}-\d{2}$/.test(String(args.dateTo || '')) ? String(args.dateTo) : null;
          const explicitRole = typeof args.role === 'string' && args.role.trim().length > 0;
          const roleArg = String(args.role || 'user').toLowerCase();
          const roleFilter: 'user' | 'assistant' | null = roleArg === 'all' ? null : (roleArg === 'assistant' ? 'assistant' : 'user');
          const lim = Math.max(4, Math.min(12, Number(args.limit) || 8));
          const rawSortBy = String(args.sortBy || 'relevance').trim().toLowerCase();
          const sortBy: SearchSortBy = rawSortBy === 'time_asc' || rawSortBy === 'time_desc' ? rawSortBy : 'relevance';
          const includeSuperseded = isEvolutionQuery(q) || isEvolutionQuery(subQ);

          const res = await hybridSearchChunks(subQ, {
            limit: lim * 2,
            excludeSessionId: excludeSid,
            allowedSessionIds: allowedSessions,
            allowCurrentSessionNodeIds: allowCurrentNodes,
            dateFrom: df,
            dateTo: dt,
            role: roleFilter,
            useRerank: false,
            sortBy,
            includeSuperseded,
          });
          // 若仅查 user 命中偏少（< 3 块）或默认查 user 时顶命中偏弱（可能答案在助手推荐/表格中），自动放宽全角色补齐
          const hasStrongUserHit = res.hits.some((h) => h.vecSim >= 0.54 || h.strictHit);
          const weakDefaultUser = !explicitRole && roleFilter === 'user' && !hasStrongUserHit;
          if (roleFilter === 'user' && (res.hits.length < 3 || weakDefaultUser)) {
            const broad = await hybridSearchChunks(subQ, {
              limit: lim * 2,
              excludeSessionId: excludeSid,
              allowedSessionIds: allowedSessions,
              allowCurrentSessionNodeIds: allowCurrentNodes,
              dateFrom: df,
              dateTo: dt,
              role: null,
              useRerank: false,
              sortBy,
              includeSuperseded,
            });
            const seenCid = new Set(res.hits.map((h) => h.chunkId));
            for (const bh of broad.hits) {
              if (!seenCid.has(bh.chunkId)) res.hits.push(bh);
            }
            if (sortBy === 'time_asc' || sortBy === 'time_desc') {
              res.hits = applySearchSortBy(res.hits, sortBy);
            } else {
              res.hits.sort((a, b) => (b.score - a.score) || (b.updatedAt - a.updatedAt));
            }
          }

          const sessLines: string[] = [];
          const seenLocalSess = new Set<string>();
          for (const h of res.hits) {
            // 同会话多轮命中时合并 hitNodeIds、hitBlockIds 与 focusTerms，绝不互相覆盖丢弃
            let entry = collectedBySession.get(h.sessionId);
            if (!entry) {
              entry = {
                item: buildRecallItemFromHit(h),
                hitNodeIds: new Set<string>(),
                hitBlockIds: new Set<string>(),
                focusTerms: new Set<string>(),
                readByAgent: false,
                fallbackText: h.content,
              };
              addFocusTerms(entry.focusTerms, q);
              collectedBySession.set(h.sessionId, entry);
            } else if (h.score > entry.item.score && !entry.readByAgent) {
              entry.item = buildRecallItemFromHit(h);
              entry.fallbackText = h.content;
            }
            if (h.nodeId) entry.hitNodeIds.add(h.nodeId);
            if (h.blockId) entry.hitBlockIds.add(h.blockId);
            addFocusTerms(entry.focusTerms, subQ);

            if (seenLocalSess.has(h.sessionId)) continue;
            seenLocalSess.add(h.sessionId);
            const dateStr = h.sourceDate || formatDateYmd(h.sourceCreatedAt || h.updatedAt) || '未知日期';
            const cleanBody = sliceCenteredAroundTokens(
              String(h.content || '').replace(/\s+/g, ' ').trim(),
              parseSearchQuery(subQ).bm25Terms,
              640,
            );
            const blk = h.blockId ? getBlock(h.blockId) : null;
            const blkTag = h.blockId ? ` | blockId=${h.blockId}` : '';
            const turnTag = typeof h.turnIndex === 'number' && h.turnIndex >= 0 ? ` | turn=#${h.turnIndex + 1}` : '';
            const detTag = blk?.hasDetails && blk.detailSummary ? ` [外部细节: ${blk.detailSummary}]` : '';
            const supTag = h.supersededByBlockId ? ' [已被后续更新取代]' : '';
            sessLines.push(`${sessLines.length + 1}. [sessionId=${h.sessionId}${blkTag}${turnTag} | ${dateStr} | 《${h.sessionTitle}》]${supTag} ${cleanBody}${detTag}`);
            if (sessLines.length >= lim) break;
          }

          // 日期窗兜底列举：若指定了 dateFrom/dateTo 但语义/词法命中不足 3 条，直接按时间窗列出候选会话供子代理检视
          if ((df || dt) && sessLines.length < 3) {
            const minYmd = df || '0000-01-01';
            const maxYmd = dt || '9999-12-31';
            const candidateIds = allowedSessions
              ? [...allowedSessions]
              : listSessionHeads().map((h) => h.id);
            const windowMatches: Array<{ sid: string; title: string; dateStr: string; firstNodeId: string; preview: string }> = [];
            for (const sid of candidateIds) {
              if (!sid || seenLocalSess.has(sid)) continue;
              if (sid === excludeSid && !allowCurrentNodes) continue;
              const sess = getSession(sid);
              if (!sess) continue;
              let nodes = pathOf(sess);
              if (sid === excludeSid && allowCurrentNodes) {
                nodes = nodes.filter((n) => allowCurrentNodes.has(n.id));
              }
              if (!nodes.length) continue;
              const hitNode = nodes.find((n) => {
                const ymd = formatDateYmd(n.createdAt || sess.updatedAt);
                return ymd && ymd >= minYmd && ymd <= maxYmd;
              });
              if (!hitNode) continue;
              const userNodes = nodes.filter((n) => n.role === 'user' && String(n.content || '').trim());
              const anchorNode = userNodes[0] || hitNode;
              const dateStr = formatDateYmd(anchorNode.createdAt || hitNode.createdAt || sess.updatedAt);
              const preview = userNodes.slice(0, 2).map((n) => String(n.content || '').replace(/\s+/g, ' ').trim().slice(0, 240)).join(' / ').slice(0, 440)
                || String(hitNode.content || '').replace(/\s+/g, ' ').trim().slice(0, 400);
              windowMatches.push({
                sid,
                title: sess.title || '新对话',
                dateStr,
                firstNodeId: anchorNode.id,
                preview,
              });
            }
            windowMatches.sort((a, b) => a.dateStr.localeCompare(b.dateStr));
            for (const m of windowMatches) {
              if (sessLines.length >= lim) break;
              seenLocalSess.add(m.sid);
              sessLines.push(`${sessLines.length + 1}. [sessionId=${m.sid} | ${m.dateStr} | 《${m.title}》] ${m.preview}`);
              if (!collectedBySession.has(m.sid)) {
                const fTerms = new Set<string>();
                addFocusTerms(fTerms, q);
                addFocusTerms(fTerms, subQ);
                collectedBySession.set(m.sid, {
                  item: {
                    chunkId: `${m.sid}:${m.firstNodeId}:0`,
                    sessionId: m.sid,
                    sessionTitle: m.title,
                    nodeId: m.firstNodeId,
                    kind: 'message',
                    snippet: m.preview.slice(0, 88),
                    score: 0.5,
                    matchType: 'hybrid',
                    sourceDate: m.dateStr || undefined,
                  },
                  hitNodeIds: new Set<string>([m.firstNodeId]),
                  hitBlockIds: new Set<string>(),
                  focusTerms: fTerms,
                  readByAgent: false,
                  fallbackText: m.preview,
                });
              }
            }
          }

          const finalTopHit = res.hits[0];
          const secondSessHit = finalTopHit
            ? res.hits.find((h) => h.sessionId !== finalTopHit.sessionId)
            : undefined;
          if (
            finalTopHit
            && (
              (sessLines.length <= 2 && (finalTopHit.strictHit || finalTopHit.vecSim >= 0.60))
              || (finalTopHit.strictHit && (!secondSessHit || finalTopHit.score >= secondSessHit.score * 1.35))
              || (finalTopHit.vecSim >= 0.72 && (!secondSessHit || finalTopHit.vecSim - secondSessHit.vecSim >= 0.06))
            )
          ) {
            focusedSessionHit = true;
          }

          const step: RecallTraceStep = {
            round: round + 1,
            tool: 'search_history',
            query: subQ,
            ...(df ? { dateFrom: df } : {}),
            ...(dt ? { dateTo: dt } : {}),
            hitCount: sessLines.length,
          };
          trace.push(step);
          opts.onTrace?.(step);

          messages.push({
            role: 'tool',
            tool_call_id: tc.id,
            content: sessLines.length ? sessLines.join('\n') : '（本次检索未命中相关历史会话）',
          });
        } else if (tc.function?.name === 'read_session') {
          const targetSid = String(args.sessionId || '').trim();
          const focus = String(args.focus || '').trim().toLowerCase();
          let outText = '（会话不存在或不可访问）';
          let hitCount = 0;

          const allowThisSession = Boolean(
            targetSid
            && (targetSid !== excludeSid || Boolean(allowCurrentNodes))
            && (!allowedSessions || allowedSessions.has(targetSid)),
          );
          if (allowThisSession) {
            const sess = getSession(targetSid);
            if (sess) {
              let nodes = pathOf(sess);
              if (targetSid === excludeSid && allowCurrentNodes) {
                nodes = nodes.filter((n) => allowCurrentNodes.has(n.id));
              }
              const focusTokens = focus
                ? [...new Set([
                    ...parseSearchQuery(focus).bm25Terms,
                    ...focus.split(/[\s,，、/;；]+/).filter((w) => w.length >= 2),
                  ])]
                : [];
              const nonEmptyIndices: number[] = [];
              const rawTexts: string[] = [];
              const matchedIndices = new Set<number>();

              for (let ni = 0; ni < nodes.length; ni += 1) {
                const raw = String(nodes[ni].content || '').replace(/\s+/g, ' ').trim();
                rawTexts.push(raw);
                if (!raw) continue;
                nonEmptyIndices.push(ni);
                if (focusTokens.length) {
                  const low = raw.toLowerCase();
                  if (focusTokens.some((t) => low.includes(t))) matchedIndices.add(ni);
                }
              }

              // 优先级分层：
              //   P1: focus 词命中轮 + 其配对轮（user↔assistant）+ 会话末 2 轮（终版修订/排班表/最终结论常在尾部）
              //   P2: 其余全部 user 轮次（以及短会话 <=12 轮的其余助手轮）
              //   P3: 长会话剩余助手轮次（不因长度 >800 静默丢弃，按剩余预算保留头尾）
              const tailIndices = new Set<number>(nonEmptyIndices.slice(-2));
              const p1 = new Set<number>();
              for (const ni of matchedIndices) {
                p1.add(ni);
                if (nodes[ni].role === 'assistant' && ni > 0 && rawTexts[ni - 1]) p1.add(ni - 1);
                if (nodes[ni].role === 'user' && ni + 1 < nodes.length && rawTexts[ni + 1]) p1.add(ni + 1);
              }
              for (const ni of tailIndices) p1.add(ni);

              const p2: number[] = [];
              const p3: number[] = [];
              for (const ni of nonEmptyIndices) {
                if (p1.has(ni)) continue;
                if (nodes[ni].role === 'user' || nonEmptyIndices.length <= 12) p2.push(ni);
                else p3.push(ni);
              }

              const MAX_READ_CHARS = 10_500;
              const selected = new Map<number, string>();
              const readTruncated = new Map<string, number>();
              const recordReadTruncated = (ni: number) => {
                const bid = resolveNodeBlockId(sess.id, nodes[ni].id);
                if (!bid) return;
                const blk = getBlock(bid);
                let total = rawTexts[ni].length;
                if (blk) {
                  const uLen = blk.userNodeId ? String(nodes.find((x) => x.id === blk.userNodeId)?.content || '').trim().length : 0;
                  const aLen = blk.assistantNodeId ? String(nodes.find((x) => x.id === blk.assistantNodeId)?.content || '').trim().length : 0;
                  total = Math.max(total, uLen + aLen);
                }
                readTruncated.set(bid, Math.max(readTruncated.get(bid) || 0, total));
              };
              let chars = 0;
              const addTurn = (ni: number, turnCap: number) => {
                if (selected.has(ni)) return;
                const raw = rawTexts[ni];
                if (!raw) return;
                const n = nodes[ni];
                const d = formatDateYmd(n.createdAt || sess.updatedAt);
                const clipped = sliceCenteredAroundTokens(raw, focusTokens, turnCap);
                const piece = `[#${ni + 1} ${n.role === 'user' ? '用户' : '助手'}${d ? ` ${d}` : ''}] ${clipped}`;
                if (chars + piece.length > MAX_READ_CHARS && selected.size > 0) {
                  recordReadTruncated(ni);
                  return;
                }
                if (raw.length > turnCap) recordReadTruncated(ni);
                selected.set(ni, piece);
                chars += piece.length + 1;
              };

              for (const ni of [...p1].sort((a, b) => a - b)) addTurn(ni, 2800);
              for (const ni of p2) addTurn(ni, 1600);
              for (const ni of p3) addTurn(ni, 1200);

              const orderedIndices = [...selected.keys()].sort((a, b) => a - b);
              const lines = orderedIndices.map((ni) => selected.get(ni)!);
              // 为包含 Tier 3 冷细节的轮次附加轻量 detailId 指针，供图书管理员按需调用 read_detail
              const shownDetailIds = new Set<string>();
              const detailPointerLines: string[] = [];
              for (const ni of orderedIndices) {
                const bid = resolveNodeBlockId(sess.id, nodes[ni].id);
                if (!bid) continue;
                for (const dm of listBlockDetails(bid)) {
                  if (shownDetailIds.has(dm.id)) continue;
                  shownDetailIds.add(dm.id);
                  detailPointerLines.push(`[外部细节指针: detailId=${dm.id} | blockId=${dm.blockId} | ${dm.kind} | ${dm.toolName} | ${dm.title}]`);
                }
              }
              hitCount = lines.length;
              outText = `[会话《${sess.title || '新对话'}》 | sessionId=${sess.id}]\n${lines.join('\n')}${detailPointerLines.length ? `\n${detailPointerLines.join('\n')}` : ''}`;

              // 存入主模型核对内容时优先保留 P1（匹配轮 + 尾轮），避免砍掉会话末尾修订版
              const MAX_STORED = 5600;
              let storedContent = lines.join('\n');
              if (storedContent.length > MAX_STORED) {
                const keptForStore = new Map<number, string>();
                let sc = 0;
                const pushStore = (ni: number) => {
                  const piece = selected.get(ni);
                  if (!piece || keptForStore.has(ni)) return;
                  if (sc + piece.length + 1 > MAX_STORED && keptForStore.size > 0) {
                    recordReadTruncated(ni);
                    return;
                  }
                  keptForStore.set(ni, piece);
                  sc += piece.length + 1;
                };
                for (const ni of orderedIndices) if (p1.has(ni)) pushStore(ni);
                for (const ni of orderedIndices) if (!p1.has(ni)) pushStore(ni);
                storedContent = [...keptForStore.keys()].sort((a, b) => a - b).map((ni) => keptForStore.get(ni)!).join('\n');
              }

              const existing = collectedBySession.get(sess.id);
              if (existing) {
                existing.item.score = Math.max(existing.item.score, 1.5);
                existing.readByAgent = true;
                existing.readContent = storedContent;
                existing.readTruncatedBlocks = readTruncated;
                if (focus) addFocusTerms(existing.focusTerms, focus);
              } else if (nodes.length) {
                const firstUser = nodes.find((n) => n.role === 'user') || nodes[0];
                const d = formatDateYmd(firstUser.createdAt || sess.updatedAt);
                const fTerms = new Set<string>();
                addFocusTerms(fTerms, q);
                if (focus) addFocusTerms(fTerms, focus);
                collectedBySession.set(sess.id, {
                  item: {
                    chunkId: `${sess.id}:${firstUser.id}:0`,
                    sessionId: sess.id,
                    sessionTitle: sess.title || '新对话',
                    nodeId: firstUser.id,
                    blockId: resolveNodeBlockId(sess.id, firstUser.id),
                    kind: 'message',
                    snippet: String(firstUser.content || '').slice(0, 88),
                    score: 1.5,
                    matchType: 'hybrid',
                    sourceDate: d || undefined,
                  },
                  hitNodeIds: new Set<string>([firstUser.id]),
                  hitBlockIds: new Set<string>(),
                  focusTerms: fTerms,
                  readByAgent: true,
                  readContent: storedContent,
                  readTruncatedBlocks: readTruncated,
                });
              }
            }
          }

          const step: RecallTraceStep = {
            round: round + 1,
            tool: 'read_session',
            sessionId: targetSid,
            hitCount,
          };
          if (hitCount > 0) successfulReadCount += 1;
          trace.push(step);
          opts.onTrace?.(step);

          messages.push({ role: 'tool', tool_call_id: tc.id, content: outText });
        } else if (tc.function?.name === 'read_detail') {
          const detailId = String(args.detailId || '').trim();
          const focus = String(args.focus || '').trim();
          const match = typeof args.match === 'string' ? args.match.trim().slice(0, 160) : '';
          const rawOff = args.offset !== undefined && args.offset !== null && args.offset !== '' ? Number(args.offset) : NaN;
          const offset = Number.isFinite(rawOff) && rawOff >= 0 ? Math.floor(rawOff) : undefined;
          const rawLim = args.limit !== undefined && args.limit !== null && args.limit !== '' ? Number(args.limit) : NaN;
          const limit = Number.isFinite(rawLim) && rawLim > 0 ? Math.max(500, Math.min(6000, Math.floor(rawLim))) : 4000;
          const loaded = detailId
            ? readBlockDetail(detailId, {
                focus: focus || undefined,
                offset,
                limit,
                maxChars: limit,
                match: match || undefined,
                excludeSessionId: excludeSid,
                allowedSessionIds: allowedSessions,
                allowCurrentSessionNodeIds: allowCurrentNodes,
              })
            : null;
          if (loaded) {
            const segKey = match
              ? `match:${match.toLowerCase()}`
              : offset !== undefined
                ? `off:${offset}:${limit}`
                : `focus:${focus.toLowerCase()}`;
            const prev = collectedDetails.get(loaded.meta.id);
            if (prev) {
              if (!prev.segments.some((sg) => sg.key === segKey)) {
                prev.segments.push({ key: segKey, text: loaded.text });
              }
              let merged = prev.segments.map((sg) => sg.text).join('\n\n');
              if (merged.length > 8000) merged = `${merged.slice(0, 7999)}…`;
              prev.text = merged;
              prev.totalChars = loaded.totalChars;
              prev.hasMore = loaded.hasMore;
              prev.nextOffset = loaded.nextOffset;
              if (loaded.verifiedFull) {
                prev.verifiedFull = true;
                prev.totalMatches = loaded.totalMatches;
              }
            } else {
              collectedDetails.set(loaded.meta.id, {
                detailId: loaded.meta.id,
                sessionId: loaded.meta.sessionId,
                blockId: loaded.meta.blockId,
                text: loaded.text,
                segments: [{ key: segKey, text: loaded.text }],
                totalChars: loaded.totalChars,
                hasMore: loaded.hasMore,
                nextOffset: loaded.nextOffset,
                verifiedFull: loaded.verifiedFull,
                totalMatches: loaded.totalMatches,
              });
            }
          }
          const step: RecallTraceStep = {
            round: round + 1,
            tool: 'read_detail',
            ...(loaded ? { sessionId: loaded.meta.sessionId, blockId: loaded.meta.blockId } : {}),
            detailId,
            hitCount: loaded ? 1 : 0,
          };
          if (loaded) successfulReadCount += 1;
          trace.push(step);
          opts.onTrace?.(step);
          messages.push({
            role: 'tool',
            tool_call_id: tc.id,
            content: loaded ? loaded.text : '（外部细节快照不存在或不可访问）',
          });
        } else if (tc.function?.name === 'search_details') {
          roundHadSearch = true;
          const subQ = String(args.query || q).trim().slice(0, 160);
          const kindRaw = typeof args.kind === 'string' ? args.kind.trim() : '';
          const kind = VALID_DETAIL_KINDS.has(kindRaw as BlockDetailKind) ? (kindRaw as BlockDetailKind) : null;
          const lim = Math.max(1, Math.min(12, Number(args.limit) || 8));

          const hits = searchBlockDetails(subQ, {
            kind,
            limit: lim,
            excludeSessionId: excludeSid,
            allowedSessionIds: allowedSessions,
            allowCurrentSessionNodeIds: allowCurrentNodes,
          });

          const outLines: string[] = [];
          for (let i = 0; i < hits.length; i += 1) {
            const h = hits[i];
            let entry = collectedBySession.get(h.sessionId);
            if (!entry) {
              const fTerms = new Set<string>();
              addFocusTerms(fTerms, q);
              addFocusTerms(fTerms, subQ);
              entry = {
                item: {
                  chunkId: `${h.sessionId}:detail:${h.blockId}`,
                  sessionId: h.sessionId,
                  sessionTitle: h.sessionTitle,
                  nodeId: h.nodeId || h.blockId,
                  blockId: h.blockId,
                  kind: 'message',
                  snippet: h.snippet.slice(0, 88),
                  score: Math.max(0.6, Math.min(1.45, 0.7 + h.score * 0.05)),
                  matchType: 'fts',
                  sourceDate: h.sourceDate || undefined,
                },
                hitNodeIds: new Set<string>(h.nodeId ? [h.nodeId] : []),
                hitBlockIds: new Set<string>([h.blockId]),
                focusTerms: fTerms,
                readByAgent: false,
                fallbackText: h.snippet,
              };
              const blk = getBlock(h.blockId);
              if (blk?.userNodeId) entry.hitNodeIds.add(blk.userNodeId);
              if (blk?.assistantNodeId) entry.hitNodeIds.add(blk.assistantNodeId);
              collectedBySession.set(h.sessionId, entry);
            } else {
              entry.hitBlockIds.add(h.blockId);
              const blk = getBlock(h.blockId);
              if (blk?.userNodeId) entry.hitNodeIds.add(blk.userNodeId);
              if (blk?.assistantNodeId) entry.hitNodeIds.add(blk.assistantNodeId);
              addFocusTerms(entry.focusTerms, subQ);
            }

            const deltaBadge = h.matchedInDelta ? ' [状态变化命中]' : '';
            const modeBadge = h.matchMode === 'relaxed'
              ? ` [部分词匹配 ${h.matchedTerms ?? '?'}/${h.totalTerms ?? '?'}]`
              : '';
            const dateStr = h.sourceDate ? ` | ${h.sourceDate}` : '';
            outLines.push(
              `${i + 1}. [detailId=${h.detailId} | sessionId=${h.sessionId} | blockId=${h.blockId}${dateStr} | ${h.toolName} | ${h.title}]${deltaBadge}${modeBadge} ${h.snippet}`,
            );
          }

          const strictCount = hits.filter((h) => h.matchMode === 'strict').length;
          const relaxedCount = hits.length - strictCount;
          if (strictCount >= 1) {
            if (strictCount <= 3) focusedDetailHit = true;
            consecutiveZeroStrictDetails = 0;
          } else {
            consecutiveZeroStrictDetails += 1;
          }
          const headerLine = hits.length
            ? strictCount === 0
              ? `[冷箱反查 query="${subQ}" | 精确全词命中: 0 条（全库无同时包含全部关键词的冷快照）；以下仅列最接近的 ${hits.length} 条部分词匹配]`
              : `[冷箱反查 query="${subQ}" | 精确全词命中: ${strictCount} 条${relaxedCount ? ` + 部分词补充 ${relaxedCount} 条` : ''}]`
            : '';

          const step: RecallTraceStep = {
            round: round + 1,
            tool: 'search_details',
            query: subQ,
            hitCount: hits.length,
          };
          trace.push(step);
          opts.onTrace?.(step);

          const zeroStrictHint = consecutiveZeroStrictDetails >= 2
            ? '\n（提示：连续多次冷箱反查精确全词命中为 0，请勿继续重复搜冷箱，直接基于已有会话/片段或返回 noEvidence 结束检索。）'
            : '';
          messages.push({
            role: 'tool',
            tool_call_id: tc.id,
            content: outLines.length
              ? `${headerLine}\n${outLines.join('\n')}${zeroStrictHint}`
              : `（冷箱全文关键词反查精确全词命中 0 条；可换更短核心实体词或改用 search_history）${zeroStrictHint}`,
          });
        } else {
          messages.push({ role: 'tool', tool_call_id: tc.id, content: '不支持的工具名称' });
        }
      }

      // 高置信早停（抗同质化大库干扰）：
      //   仅当第 2 轮（round >= 1）起本轮为纯确认精读（!roundHadSearch）且已拿到至少 1 次精读，
      //   并且前期锁定了窄范围精确冷箱（1-3 条）或拉开显著分差的 Top-1 会话时，才提前收口；
      //   若候选池高度拥挤（如 500 条相似 ServiceNow 页面同时命中 7-8 条），保留第 3-4 轮继续深挖。
      if (
        !hasSeed
        && opts.exposeEscapeHatch !== false
        && round >= 1
        && !roundHadSearch
        && successfulReadCount >= 1
        && (focusedDetailHit || focusedSessionHit)
      ) {
        earlyExitTriggered = true;
      }
    }

    if (!collectedBySession.size && !collectedDetails.size) {
      return { items: [], promptBlock: '', trace, summary, usedAgentic: true, noEvidence: true };
    }

    const selection = parseAgentSelection(
      summary,
      collectedBySession,
      collectedDetails,
      excludeSid,
      allowedSessions,
      allowCurrentNodes,
    );
    if (selection.noEvidence || (!selection.selected.length && !selection.selectedDetailIds.length)) {
      return {
        items: [],
        promptBlock: '',
        trace,
        summary,
        usedAgentic: true,
        noEvidence: true,
      };
    }

    const exposeEscapeHatch = opts.exposeEscapeHatch !== false;
    const finalEntries = [...selection.selected];
    // 种子续查模式下保底保留第 1 跳最核心的 1-2 条种子会话，防止子代理只填第 2/3 跳而丢失推理链起点
    if (hasSeed && finalEntries.length > 0 && finalEntries.length < 10) {
      const chosenSids = new Set(finalEntries.map((e) => e.item.sessionId));
      let preserved = 0;
      for (const sit of opts.seedEvidence!.items) {
        if (!sit?.sessionId || chosenSids.has(sit.sessionId)) continue;
        const seededEntry = collectedBySession.get(sit.sessionId);
        if (seededEntry) {
          finalEntries.push(seededEntry);
          chosenSids.add(sit.sessionId);
          preserved += 1;
          if (preserved >= 2 || finalEntries.length >= 10) break;
        }
      }
    }
    const lines: string[] = [
      '【跨会话深度检索证据】系统已通过多步历史检索筛选出以下高相关历史会话原文（每条均标明真实记录日期、原件链接坐标与完整/截断状态；若不同日期存在变更请以较新日期为准；同一事件被多次提及请勿重复计数；请直接依据下方原始对话独立核对所有数字、日期、加减计算与前提是否成立；若某证据标注「局部截断」，切勿仅凭残缺片段断言某项不存在）：',
    ];
    let budget = TOTAL_PROMPT_BUDGET;
    const detailReserve = selection.selectedDetailIds.length
      ? Math.min(8800, selection.selectedDetailIds.length * 4200)
      : 0;
    let sessionBudget = Math.max(4000, budget - detailReserve);
    const acceptedItems: RecallItem[] = [];
    const perRestFloor = Math.min(1800, Math.floor(sessionBudget / Math.max(1, finalEntries.length * 1.3)));

    const selectedDetailIdSet = new Set<string>(selection.selectedDetailIds);
    interface RenderedStage2Entry {
      item: RecallItem;
      relRank: number;
      sourceTs: number;
      sourceDate: string;
      linkTag: string;
      statusBadge: string;
      superseded: boolean;
      finalEntry: string;
    }
    const renderedSessionEntries: RenderedStage2Entry[] = [];

    // 第一步：严格按子代理筛选/相关度顺序分配字数预算，确保核心证据优先拿满预算
    for (let i = 0; i < finalEntries.length; i += 1) {
      const entry = finalEntries[i];
      const it = entry.item;
      const primaryBid = it.blockId || [...entry.hitBlockIds][0] || '';
      const estHeadLen = 148 + (it.sessionTitle?.length || 0) + it.sessionId.length + primaryBid.length;
      const estRoom = sessionBudget - estHeadLen;
      if (estRoom < 120 && i > 0) break;

      const reserveForRest = (finalEntries.length - 1 - i) * perRestFloor;
      const entryCap = Math.min(
        Math.max(120, estRoom),
        entry.readByAgent ? 5600 : 3800,
        Math.max(perRestFloor, estRoom - reserveForRest),
      );
      const nodeScope = it.sessionId === excludeSid ? allowCurrentNodes : null;
      const rendered = renderSessionEvidenceWithMeta(it.sessionId, entry, Math.max(120, entryCap), nodeScope);
      const body = rendered.text.trim();
      if (!body) continue;

      const isTrunc = rendered.truncatedBlocks.size > 0 || body.length > Math.max(120, estRoom);
      const statusBadge = isTrunc
        ? '局部截断（未展示全貌，切勿凭局部断言某项不存在）'
        : '完整呈现';
      const linkTag = `link: sessionId=${it.sessionId}${primaryBid ? ` blockId=${primaryBid}` : ''}`;
      const room = sessionBudget - estHeadLen;
      if (room < 120 && i > 0) break;

      if (body.length > room && rendered.truncatedBlocks.size === 0) {
        const fbBid = [...entry.hitBlockIds][0] || it.blockId || (it.nodeId ? resolveNodeBlockId(it.sessionId, it.nodeId) : null);
        if (fbBid) rendered.truncatedBlocks.set(fbBid, body.length);
      }

      const footers: string[] = [];
      if (rendered.truncatedBlocks.size > 0) {
        const truncList = [...rendered.truncatedBlocks.entries()]
          .slice(0, 4)
          .map(([bid, chars]) => `blockId=${bid}（共 ${chars} 字）`)
          .join('，');
        if (exposeEscapeHatch) {
          footers.push(
            `[截断提示: ${truncList} — 如需完整原文或核验，可调用 memory_read_block(blockId, offset=0 或 match="关键词")，或调 memory_list_session_blocks(sessionId="${it.sessionId}") 查看同会话目录]`,
          );
        } else {
          footers.push(`[截断提示: ${truncList}，以上为局部截取，未展示完整内容，切勿凭局部断言某项不存在]`);
        }
      }
      // 仅收集本条命中 Block 上尚未被图书管理员展开的 Tier 3 外部细节指针
      const candidateBlockIds = new Set<string>([
        ...entry.hitBlockIds,
        ...rendered.truncatedBlocks.keys(),
        ...(it.blockId ? [it.blockId] : []),
      ]);
      const unexpandedDetails: Array<{ id: string; toolName: string; title: string }> = [];
      const seenDet = new Set<string>();
      for (const bid of candidateBlockIds) {
        for (const dm of listBlockDetails(bid)) {
          if (selectedDetailIdSet.has(dm.id) || seenDet.has(dm.id)) continue;
          seenDet.add(dm.id);
          unexpandedDetails.push({ id: dm.id, toolName: dm.toolName, title: dm.title });
          if (unexpandedDetails.length >= 4) break;
        }
        if (unexpandedDetails.length >= 4) break;
      }
      if (unexpandedDetails.length && exposeEscapeHatch) {
        footers.push(
          `[未展开外部细节: ${unexpandedDetails.map((d) => `detailId=${d.id}(${d.toolName}:${d.title.slice(0, 30)})`).join(' ; ')} — 可调 memory_read_detail(detailId, offset=0 或 match="关键词") 读取核验]`,
        );
      }

      const footerStr = footers.length ? `\n${footers.join('\n')}` : '';
      const bodyRoom = footerStr && room > footerStr.length + 80 ? room - footerStr.length : room;
      const clippedBody = body.length > bodyRoom ? `${body.slice(0, Math.max(60, bodyRoom - 1))}…` : body;
      const finalEntry = footerStr && room > footerStr.length + 80 ? `${clippedBody}${footerStr}` : clippedBody;
      const used = estHeadLen + finalEntry.length;
      sessionBudget -= used;
      budget -= used;
      acceptedItems.push(it);
      renderedSessionEntries.push({
        item: it,
        relRank: i + 1,
        sourceTs: it.sourceCreatedAt || getSession(it.sessionId)?.updatedAt || 0,
        sourceDate: it.sourceDate || '',
        linkTag,
        statusBadge,
        superseded: Boolean(it.supersededByBlockId),
        finalEntry,
      });
    }

    // 第二步：分完预算后附加双视角时间轴，并对跨多日期的证据按时间升序呈现（旧 → 新），保留相关度排名标牌
    const timelineHeader = buildTimelineHeader(
      renderedSessionEntries.map((e) => ({
        relRank: e.relRank,
        labelPrefix: '证据',
        sourceDate: e.sourceDate || undefined,
        sourceCreatedAt: e.sourceTs || undefined,
        title: e.item.sessionTitle || '历史对话',
        superseded: e.superseded,
      })),
    );
    if (timelineHeader) lines.push(timelineHeader);

    const shouldChrono = Boolean(timelineHeader);
    const displaySessionEntries = shouldChrono
      ? [...renderedSessionEntries].sort((a, b) => {
          if (a.sourceTs && b.sourceTs && a.sourceTs !== b.sourceTs) return a.sourceTs - b.sourceTs;
          if (a.sourceDate !== b.sourceDate) return a.sourceDate.localeCompare(b.sourceDate);
          return a.relRank - b.relRank;
        })
      : renderedSessionEntries;

    for (let idx = 0; idx < displaySessionEntries.length; idx += 1) {
      const e = displaySessionEntries[idx];
      const dateTag = e.sourceDate ? `[${e.sourceDate}] ` : '';
      const badges: string[] = [`相关度第${e.relRank}${e.relRank === 1 ? '·最相关' : ''}`];
      if (shouldChrono && idx === displaySessionEntries.length - 1) badges.push('最新记录');
      if (e.superseded) badges.push('已被后续更新取代');
      badges.push(e.statusBadge);
      const head = `\n[证据#${e.relRank} · ${dateTag}《${e.item.sessionTitle}》 | ${e.linkTag} | ${badges.join(' · ')}]\n`;
      lines.push(head + e.finalEntry);
    }

    // 按需注入被图书管理员明确选中的 Tier 3 外部细节冷快照（已强制携带非实时标签与原件链接）
    for (const did of selection.selectedDetailIds) {
      if (budget < 240) break;
      const cached = collectedDetails.get(did) || (() => {
        const r = readBlockDetail(did, {
          focus: q,
          maxChars: Math.min(4400, budget - 32),
          excludeSessionId: excludeSid,
          allowedSessionIds: allowedSessions,
          allowCurrentSessionNodeIds: allowCurrentNodes,
        });
        return r
          ? {
              detailId: r.meta.id,
              sessionId: r.meta.sessionId,
              blockId: r.meta.blockId,
              text: r.text,
              segments: [{ key: 'lazy', text: r.text }],
              totalChars: r.totalChars,
              hasMore: r.hasMore,
              nextOffset: r.nextOffset,
              verifiedFull: r.verifiedFull,
              totalMatches: r.totalMatches,
            }
          : null;
      })();
      if (!cached) continue;
      const estDetHeadLen = 130 + cached.sessionId.length + cached.blockId.length + did.length;
      const detOver = cached.hasMore || cached.text.length > Math.max(160, budget - estDetHeadLen);
      const detStatus = cached.verifiedFull
        ? `已全文核验（共 ${cached.totalChars} 字）`
        : detOver
          ? `局部截断（共 ${cached.totalChars} 字，未展示全貌）`
          : `已完整呈现（共 ${cached.totalChars} 字，无截断）`;
      const detHead = `\n[外部细节证据 | link: sessionId=${cached.sessionId} blockId=${cached.blockId} detailId=${did} | ${detStatus}]\n`;
      const room = budget - detHead.length;
      if (room < 160) break;
      const detNote = detOver
        ? exposeEscapeHatch
          ? `\n[外部细节截断提示: detailId=${did} 原文共 ${cached.totalChars} 字；可调 memory_read_detail(detailId="${did}", offset=${cached.nextOffset ?? 0} 或 match="关键词") 核验/翻页读全]`
          : `\n[外部细节截断提示: detailId=${did} 原文共 ${cached.totalChars} 字，以上为局部截取，未展示完整内容，切勿凭局部断言某项不存在]`
        : '';
      const detBodyRoom = detNote && room > detNote.length + 80 ? room - detNote.length : room;
      const clippedDet = cached.text.length > detBodyRoom ? `${cached.text.slice(0, detBodyRoom - 1)}…` : cached.text;
      const finalDet = detNote && room > detNote.length + 80 ? `${clippedDet}${detNote}` : clippedDet;
      lines.push(detHead + finalDet);
      budget -= detHead.length + finalDet.length;
      if (!acceptedItems.some((x) => x.sessionId === cached.sessionId)) {
        const s = getSession(cached.sessionId);
        acceptedItems.push({
          chunkId: `${cached.sessionId}:detail:${cached.blockId}`,
          sessionId: cached.sessionId,
          sessionTitle: s?.title || '历史对话',
          nodeId: cached.blockId,
          blockId: cached.blockId,
          kind: 'message',
          snippet: cached.text.slice(0, 88),
          score: 1.4,
          matchType: 'hybrid',
          sourceDate: s ? formatDateYmd(s.updatedAt) : undefined,
        });
      }
    }

    return {
      items: acceptedItems,
      promptBlock: acceptedItems.length ? lines.join('') : '',
      trace,
      summary,
      usedAgentic: true,
      noEvidence: acceptedItems.length === 0,
    };
  } catch (err) {
    if (!isAbortError(err)) {
      console.warn(`[agentic-recall] 多步检索降级回单轮召回：${errorMessage(err)}`);
    }
    return null;
  } finally {
    clearTimeout(timer);
    opts.signal?.removeEventListener('abort', onAbort);
  }
}

export interface OrchestratedRecallResult {
  recallBlock: string;
  recallItems: RecallItem[];
  profileFacts: ProfileRecallItem[];
  coreDigest?: string;
  usedAgentic: boolean;
  recallTrace?: RecallTraceStep[];
  abstained: boolean;
}

/**
 * 统一跨会话记忆编排器（唯一事实源，服务与脚本共用）：
 *   1. L1 长期用户画像自动低延迟匹配；
 *   2. L2 跨会话召回（仅 recall=true）：复杂问句优先图书管理员，严格尊重 noEvidence=true 不落回 Stage 0、不双跑 Agentic，
 *      仅在故障/超时返回 null 时 fail-open 降级 Stage 0；常规问句走 Stage 0 精排，信号不足时自适应升级一次图书管理员；
 *   3. L1 → L2 原话无损下钻（按 sourceBlockId / sourceSessionId 补齐动态画像源原话）。
 */
export async function orchestrateCrossSessionRecall(opts: {
  query: string;
  sessionId: string;
  recall: boolean;
  forceAgentic?: boolean;
  exposeEscapeHatch?: boolean;
  allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
  allowedSessionIds?: ReadonlySet<string> | null;
  nowMs?: number;
  maxRounds?: number;
  signal?: AbortSignal;
  onTrace?: (step: RecallTraceStep) => void;
  profileLimit?: number;
}): Promise<OrchestratedRecallResult> {
  const query = String(opts.query || '').trim();
  if (!query) {
    return {
      recallBlock: '',
      recallItems: [],
      profileFacts: [],
      usedAgentic: false,
      abstained: false,
    };
  }

  const blocks: string[] = [];
  let coreDigestText = '';
  let profileFacts: ProfileRecallItem[] = [];
  let profilePromptBlock = '';
  let recallItems: RecallItem[] = [];
  let usedAgentic = false;
  let recallTrace: RecallTraceStep[] | undefined;
  let agenticAbstained = false;

  // 0. 极简全局常驻人格/底色卡（≤220 字，零领域词泛问不再饿死；严格遵守 allowedSessionIds 隔离）
  try {
    const coreDigest = getCoreProfileDigest({ allowedSessionIds: opts.allowedSessionIds });
    const corePrompt = formatCoreProfileDigestForPrompt(coreDigest);
    if (coreDigest && corePrompt) {
      coreDigestText = coreDigest.text;
      blocks.push(corePrompt);
    }
  } catch { /* best-effort */ }

  // 1. 独立用户画像/偏好层（置顶保送 + Int8 阈值 0.50，绝不过 QA Rerank 0.20）
  try {
    const prof = await matchProfileFacts(query, {
      limit: opts.profileLimit ?? 5,
      allowedSessionIds: opts.allowedSessionIds,
    });
    if (prof.items.length && prof.promptBlock) {
      profileFacts = prof.items;
      profilePromptBlock = prof.promptBlock;
      blocks.push(prof.promptBlock);
    }
  } catch (err) {
    console.warn(`[profile] 长期画像匹配跳过（${opts.sessionId}）：${errorMessage(err)}`);
  }

  // 2. 跨会话历史片段召回（仅当 recall=true 时触发）
  if (opts.recall === true) {
    try {
      let agenticAttempted = false;
      if (shouldUseAgenticRecall(query, {
        excludeSessionId: opts.sessionId,
        allowCurrentSessionNodeIds: opts.allowCurrentSessionNodeIds,
        forceAgentic: !!opts.forceAgentic,
      })) {
        agenticAttempted = true;
        const ag = await runAgenticRecall({
          query,
          excludeSessionId: opts.sessionId,
          allowCurrentSessionNodeIds: opts.allowCurrentSessionNodeIds,
          allowedSessionIds: opts.allowedSessionIds,
          nowMs: opts.nowMs,
          maxRounds: opts.maxRounds,
          exposeEscapeHatch: opts.exposeEscapeHatch,
          signal: opts.signal,
          onTrace: opts.onTrace,
        });
        if (ag && ag.items.length && ag.promptBlock) {
          recallItems = ag.items;
          usedAgentic = true;
          recallTrace = ag.trace;
          blocks.push(ag.promptBlock);
        } else if (ag && ag.noEvidence) {
          // 图书管理员明确判定查无实据：绝不倒灌 Stage 0 粗排噪音，绝不二次拉起 Agentic
          agenticAbstained = true;
          usedAgentic = true;
          recallTrace = ag.trace;
        }
      }

      if (!recallItems.length && !agenticAbstained) {
        const recalled = await recallCrossSessionMemory({
          query,
          excludeSessionId: opts.sessionId,
          allowCurrentSessionNodeIds: opts.allowCurrentSessionNodeIds,
          allowedSessionIds: opts.allowedSessionIds,
          nowMs: opts.nowMs,
          exposeEscapeHatch: opts.exposeEscapeHatch,
        });
        if (recalled.items.length && recalled.promptBlock) {
          // 隐式关系链多跳续查：保留 Stage 0 精排锚定的第 1 跳作为种子，无缝拉起 Stage 2 追查第 2/3 跳；失败时安全回退第 1 跳
          if (
            !agenticAttempted
            && getConfig().agenticRecall !== false
            && hasNestedRelationCue(query)
            && shouldUseAgenticRecall(query, {
              excludeSessionId: opts.sessionId,
              allowCurrentSessionNodeIds: opts.allowCurrentSessionNodeIds,
              forceAgentic: true,
            })
          ) {
            const ag = await runAgenticRecall({
              query,
              excludeSessionId: opts.sessionId,
              allowCurrentSessionNodeIds: opts.allowCurrentSessionNodeIds,
              allowedSessionIds: opts.allowedSessionIds,
              nowMs: opts.nowMs,
              maxRounds: opts.maxRounds,
              exposeEscapeHatch: opts.exposeEscapeHatch,
              seedEvidence: { items: recalled.items, promptBlock: recalled.promptBlock },
              signal: opts.signal,
              onTrace: opts.onTrace,
            });
            if (ag && ag.items.length && ag.promptBlock) {
              recallItems = ag.items;
              usedAgentic = true;
              recallTrace = ag.trace;
              blocks.push(ag.promptBlock);
            } else {
              recallItems = recalled.items;
              blocks.push(recalled.promptBlock);
            }
          } else {
            recallItems = recalled.items;
            blocks.push(recalled.promptBlock);
          }
        } else if (
          !agenticAttempted
          && getConfig().agenticRecall !== false
          && shouldEscalateFromStage0(recalled.stats, query)
          && shouldUseAgenticRecall(query, {
            excludeSessionId: opts.sessionId,
            allowCurrentSessionNodeIds: opts.allowCurrentSessionNodeIds,
            forceAgentic: true,
          })
        ) {
          const ag = await runAgenticRecall({
            query,
            excludeSessionId: opts.sessionId,
            allowCurrentSessionNodeIds: opts.allowCurrentSessionNodeIds,
            allowedSessionIds: opts.allowedSessionIds,
            nowMs: opts.nowMs,
            maxRounds: opts.maxRounds,
            exposeEscapeHatch: opts.exposeEscapeHatch,
            signal: opts.signal,
            onTrace: opts.onTrace,
          });
          if (ag && ag.items.length && ag.promptBlock) {
            recallItems = ag.items;
            usedAgentic = true;
            recallTrace = ag.trace;
            blocks.push(ag.promptBlock);
          } else if (ag && ag.noEvidence) {
            agenticAbstained = true;
            usedAgentic = true;
            recallTrace = ag.trace;
          }
        }
      }
    } catch (err) {
      console.warn(`[recall] 跨会话召回跳过（${opts.sessionId}）：${errorMessage(err)}`);
    }
  }

  // 3. L1 画像指针 → L2 原话无损下钻（日常聊天轻量 2 会话，开 recall 放宽 4 会话）
  if (profileFacts.length && profilePromptBlock) {
    try {
      const coveredSids = new Set<string>([opts.sessionId, ...recallItems.map((it) => it.sessionId)]);
      const profGrounding = buildProfileSourceGroundings(profileFacts, {
        excludeSessionIds: coveredSids,
        maxSessions: opts.recall ? 4 : 2,
        maxTotalChars: opts.recall ? 5200 : 2400,
      });
      if (profGrounding) {
        const profIdx = blocks.indexOf(profilePromptBlock);
        if (profIdx >= 0) blocks.splice(profIdx + 1, 0, profGrounding);
        else blocks.unshift(profGrounding);
      }
    } catch (err) {
      console.warn(`[profile] 画像溯源原话补全跳过（${opts.sessionId}）：${errorMessage(err)}`);
    }
  }

  return {
    recallBlock: blocks.join('\n\n'),
    recallItems,
    profileFacts,
    ...(coreDigestText ? { coreDigest: coreDigestText } : {}),
    usedAgentic,
    recallTrace,
    abstained: agenticAbstained,
  };
}
