/**
 * 自动 / 手动记忆压缩引擎。
 *
 * 原则：
 *   1. 使用轻量快速模型（默认 `deepseek-flash`，关闭思考模式）提炼结构化 `WorkingMemory` JSON；
 *   2. 严格保留最近若干轮原始消息原文（默认 4 条），避免刚说完的细节失真；
 *   3. 强制保留用户手动置顶的 `pinnedNotes`，并在增量合并时尽量不丢弃历史硬性约束与排除项；
 *   4. 深度模式（Hermes）压缩后会同步换代 Hermes 线程（`hermesGen + 1`、`deepSeedPending = true`），
 *      但绝不删除本地消息，并平滑迁移活跃工作台的 `hermesGen` 使其继续可交互。
 */
import crypto from 'node:crypto';
import { getConfig } from './host.js';
import { errorMessage, isAbortError } from './errors.js';
import { inTx } from './host.js';
import { bumpHermesFloor, getSession, pathOf, updateSession } from './host.js';
import { computeSessionContextBudget, normalizeUsage } from './host.js';
import { recordUsage } from './host.js';
import {
  activeCheckpointForPath,
  emptyWorkingMemory,
  formatWorkingMemoryForPrompt,
  hasMemoryContent,
  normalizeWorkingMemory,
  saveMemoryCheckpoint,
  toBudgetCheckpointHint,
} from './memory.js';
import type { ChatNode, MemoryCheckpoint, SessionTree, WorkingMemory } from './types.js';

const COMPACT_TIMEOUT_MS = 25_000;

function compactModel(): string {
  return (process.env.COMPACT_MODEL || 'deepseek-flash').trim() || 'deepseek-flash';
}

const COMPACT_SYSTEM_PROMPT = `你是 Workbot 的对话工作记忆提炼引擎。你的职责是将较早的对话记录与已有工作记忆增量合并为高密度的结构化 JSON，确保后续对话在大幅减少 Token 的同时，绝不丢失关键目标、硬性约束、已核实数据与已排除选项。

请严格输出单个合法 JSON 对象（不要输出 Markdown 围栏或多余解释），字段 schema 如下：
{
  "goal": "当前核心任务或目标（1-2 句，精炼准确）",
  "constraints": ["硬性约束、预算上限、忌口、技术栈/环境要求、输出格式偏好等（每条简明扼要）"],
  "verifiedFacts": ["已确认的客观事实、数据结论、关键文件路径、版本号、接口契约、已拍板方案等"],
  "exclusions": ["用户明确拒绝的选项、踩过的坑、不可行的方案（避免助手后续重复推荐）"],
  "openQuestions": ["尚未最终拍板的歧义项或待办问题"],
  "rollingSummary": "被压缩区间的对话脉络简述（200-450 字以内，按时间/议题串起关键转折）"
}

压缩准则：
1. 增量保真：已有工作记忆中的 constraints / verifiedFacts / exclusions 除非被更新的用户消息明确推翻或取代，否则必须保留并合并去重。
2. 具体数字、专有名词、金额、日期、文件路径、代码标识必须原样保留，不要泛化成模糊表述。
3. 寒暄、重复试探、中间废话、冗长客套直接丢弃；若对话已解决某 openQuestion，将其结论迁入 verifiedFacts 并移出 openQuestions。
4. 全文默认使用中文（保留原专有英文术语/标识符）。`;

function serializeNodesForCompact(nodes: ChatNode[], maxChars = 40_000): string {
  const parts: string[] = [];
  let total = 0;
  for (let i = 0; i < nodes.length; i += 1) {
    const n = nodes[i];
    const who = n.role === 'user' ? '用户' : '助手';
    const raw = String(n.content || '').trim();
    const piece = raw.length > 2_400 ? `${raw.slice(0, 2_400)}…（原文共 ${raw.length} 字）` : raw;
    const files = Array.isArray(n.files) && n.files.length
      ? ` [附件: ${(n.files as { name?: string }[]).map((f) => f?.name).filter(Boolean).slice(0, 4).join('、')}]`
      : '';
    const line = `[#${i + 1} ${who}]${files}\n${piece}`;
    if (total + line.length > maxChars && parts.length > 0) {
      parts.push(`…（中间省略 ${nodes.length - i} 条较早内容以符合单次压缩上限）`);
      break;
    }
    parts.push(line);
    total += line.length;
  }
  return parts.join('\n\n');
}

function extractJsonObject(text: string): Record<string, unknown> | null {
  const raw = String(text || '').trim();
  if (!raw) return null;
  const fenced = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1].trim() : raw;
  try {
    const parsed = JSON.parse(candidate);
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed as Record<string, unknown>;
  } catch { /* try brace slice */ }
  const first = candidate.indexOf('{');
  const last = candidate.lastIndexOf('}');
  if (first >= 0 && last > first) {
    try {
      const parsed = JSON.parse(candidate.slice(first, last + 1));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed as Record<string, unknown>;
    } catch { /* ignore */ }
  }
  return null;
}

/** 仅在 LLM 返回格式损坏或无可用结果时兜底，确保手动/自动压缩永不把已有记忆抹空 */
function fallbackMergeMemory(prev: WorkingMemory, nodes: ChatNode[]): WorkingMemory {
  const snippets = nodes.slice(-6).map((n) => {
    const who = n.role === 'user' ? '用户' : '助手';
    return `${who}：${String(n.content || '').replace(/\s+/g, ' ').trim().slice(0, 110)}`;
  });
  const summary = [prev.rollingSummary, snippets.join('；')].filter(Boolean).join('\n').slice(0, 680);
  const firstUser = nodes.find((n) => n.role === 'user')?.content || '';
  return normalizeWorkingMemory(
    {
      ...prev,
      goal: prev.goal || firstUser.replace(/\s+/g, ' ').trim().slice(0, 120),
      rollingSummary: summary,
    },
    prev.pinnedNotes,
  );
}

export interface CompactResult {
  checkpoint: MemoryCheckpoint;
  beforeTokens: number;
  afterTokens: number;
  savedTokens: number;
  compactedCount: number;
  hermesRotated: boolean;
  hermesGen: number;
  usedFallback: boolean;
}

export async function compactSessionMemory(opts: {
  session: SessionTree;
  trigger: 'auto' | 'manual' | 'rewind' | 'handoff';
  focus?: string;
  keepRecentTurns?: number;
  /** 自动压缩挂在用户刚落库的新提问前，跳过末尾那条尚未回答的 userNode */
  excludeTailNodeId?: string | null;
  /** 活跃工作台摘要列表（可选），帮助记忆记住已有工作台 */
  activeSurfaceTitles?: string[];
  /** 深度模式换代后迁移活跃工作台代际的回调，避免循环依赖 workbench */
  onHermesRotate?: (sessionId: string, nextGen: number) => void;
  signal?: AbortSignal;
}): Promise<CompactResult> {
  const cfg = getConfig();
  const session = getSession(opts.session.id) || opts.session;
  const fullPath = pathOf(session);
  const effectivePath = opts.excludeTailNodeId && fullPath.length && fullPath[fullPath.length - 1].id === opts.excludeTailNodeId
    ? fullPath.slice(0, -1)
    : fullPath;

  const prevCp = activeCheckpointForPath(session, effectivePath.length ? effectivePath[effectivePath.length - 1].id : null);
  const prevMemory = prevCp ? prevCp.memory : emptyWorkingMemory();

  let startIdx = 0;
  if (prevCp?.watermarkNodeId) {
    const prevIdx = effectivePath.findIndex((n) => n.id === prevCp.watermarkNodeId);
    if (prevIdx >= 0) startIdx = prevIdx + 1;
  }
  const uncompacted = effectivePath.slice(startIdx);
  const desiredKeep = typeof opts.keepRecentTurns === 'number' && opts.keepRecentTurns >= 0
    ? Math.floor(opts.keepRecentTurns)
    : 4;
  // 手动压缩时如果未压缩消息 >= 2 但 <= desiredKeep，允许保留最近 1-2 条（或 0 条）以完成用户诉求
  const keepCount = opts.trigger === 'manual'
    ? (uncompacted.length > desiredKeep ? desiredKeep : Math.max(0, Math.min(desiredKeep, uncompacted.length - 2)))
    : desiredKeep;

  const toCompact = uncompacted.slice(0, Math.max(0, uncompacted.length - keepCount));
  if (toCompact.length < 2) {
    throw Object.assign(
      new Error(`当前未压缩历史不足（仅 ${uncompacted.length} 条），暂无需压缩`),
      { status: 400, isUserError: true },
    );
  }

  const newWatermarkNodeId = toCompact[toCompact.length - 1].id;
  const beforeBudget = computeSessionContextBudget(session, toBudgetCheckpointHint(prevCp));
  const beforeTokens = beforeBudget.usedTokens;

  const apiKey = (process.env.COMPACT_API_KEY || cfg.apiKey || '').trim();
  const baseUrl = (process.env.COMPACT_BASE_URL || cfg.baseUrl || 'https://api.deepseek.com').trim().replace(/\/+$/, '');
  const model = compactModel();

  if (!apiKey) {
    throw Object.assign(new Error('未配置 API Key，无法执行记忆压缩'), { status: 400, isUserError: true });
  }

  const userParts: string[] = [];
  if (hasMemoryContent(prevMemory)) {
    userParts.push(`已有工作记忆（请在此基础上增量合并，勿丢硬约束）：\n${JSON.stringify({
      goal: prevMemory.goal,
      constraints: prevMemory.constraints,
      verifiedFacts: prevMemory.verifiedFacts,
      exclusions: prevMemory.exclusions,
      openQuestions: prevMemory.openQuestions,
      rollingSummary: prevMemory.rollingSummary,
    })}`);
  }
  if (opts.activeSurfaceTitles?.length) {
    userParts.push(`当前会话活跃工作台：${opts.activeSurfaceTitles.join('、')}`);
  }
  if (opts.focus?.trim()) {
    userParts.push(`用户指定的本次压缩保留重点：${opts.focus.trim().slice(0, 400)}`);
  }
  userParts.push(`本次待压缩的对话片段（共 ${toCompact.length} 条）：\n${serializeNodesForCompact(toCompact)}`);

  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), COMPACT_TIMEOUT_MS);
  const onAbort = () => ctl.abort();
  opts.signal?.addEventListener('abort', onAbort, { once: true });
  if (opts.signal?.aborted) ctl.abort();

  let nextMemory: WorkingMemory | null = null;
  let usedFallback = false;

  try {
    const res = await fetch(`${baseUrl}/chat/completions`, {
      method: 'POST',
      signal: ctl.signal,
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model,
        stream: false,
        thinking: { type: 'disabled' },
        temperature: 0.1,
        max_tokens: 1800,
        messages: [
          { role: 'system', content: COMPACT_SYSTEM_PROMPT },
          { role: 'user', content: userParts.join('\n\n') },
        ],
      }),
    });
    if (!res.ok) {
      const raw = await res.text().catch(() => '');
      throw new Error(`压缩模型返回 HTTP ${res.status}${raw ? `：${raw.slice(0, 180)}` : ''}`);
    }
    const body = (await res.json()) as { choices?: { message?: { content?: string } }[]; usage?: unknown };
    const usage = normalizeUsage(body?.usage);
    if (usage) {
      recordUsage({
        sessionId: session.id,
        nodeId: newWatermarkNodeId,
        source: 'compact',
        model,
        usage,
      });
    }
    const content = body?.choices?.[0]?.message?.content || '';
    const parsed = extractJsonObject(content);
    if (parsed) {
      // 强制保留用户手动置顶笔记，并对已有约束做安全兜底
      nextMemory = normalizeWorkingMemory(parsed, prevMemory.pinnedNotes);
    } else {
      usedFallback = true;
      nextMemory = fallbackMergeMemory(prevMemory, toCompact);
    }
  } catch (err) {
    if (isAbortError(err)) {
      throw new Error(opts.signal?.aborted ? '记忆压缩已取消' : '记忆压缩超时');
    }
    throw new Error(`记忆压缩失败：${errorMessage(err)}`);
  } finally {
    clearTimeout(timer);
    opts.signal?.removeEventListener('abort', onAbort);
  }

  const totalCompactedCount = (prevCp?.compactedCount || 0) + toCompact.length;
  const now = Date.now();
  const previewCp: MemoryCheckpoint = {
    id: crypto.randomUUID(),
    sessionId: session.id,
    watermarkNodeId: newWatermarkNodeId,
    memory: nextMemory,
    trigger: opts.trigger,
    beforeTokens,
    afterTokens: 0,
    compactedCount: totalCompactedCount,
    createdAt: now,
    updatedAt: now,
  };
  const afterBudget = computeSessionContextBudget(session, toBudgetCheckpointHint(previewCp));
  // 估算值在尚未经过新一轮实测前，以「压缩后剩余消息 + 工作记忆体量」核算真实节省
  const afterTokens = Math.min(beforeTokens, afterBudget.usedTokens);
  previewCp.afterTokens = afterTokens;
  const savedTokens = Math.max(0, beforeTokens - afterTokens);

  let hermesRotated = false;
  let nextGen = session.hermesGen || 0;

  inTx(() => {
    saveMemoryCheckpoint(previewCp);
    const live = getSession(session.id);
    if (live?.hermesId) {
      // 深度模式同步换代 Hermes 线程以释放服务端上下文，但保留全部本地消息与活跃工作台
      nextGen = (live.hermesGen || 0) + 1;
      const base = `cb-${live.id}`;
      updateSession(live.id, {
        hermesId: `${base}-r${nextGen}`,
        hermesGen: nextGen,
        forceHermes: true,
        deepSeedPending: true,
      });
      bumpHermesFloor(live.id, nextGen);
      opts.onHermesRotate?.(live.id, nextGen);
      hermesRotated = true;
    }
  });

  return {
    checkpoint: previewCp,
    beforeTokens,
    afterTokens,
    savedTokens,
    compactedCount: totalCompactedCount,
    hermesRotated,
    hermesGen: nextGen,
    usedFallback,
  };
}
