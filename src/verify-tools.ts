/**
 * 只读记忆核验（Verify）工具包：供下游主模型按证据链接（sessionId / blockId / detailId）
 * 进行无损翻页、100% 全文关键词核验与同会话目录导航。
 *
 * 安全不变式：
 *   - 严格只读，绝不修改任何会话、索引或外部细节；
 *   - 所有读取均强制遵守调用方传入的 MemoryVerifyScope（excludeSessionId / allowedSessionIds / allowCurrentSessionNodeIds）；
 *   - 严格白名单校验 ID 与数值边界，防止路径穿越或单次返回体膨胀。
 */
import { listSessionBlockIndex, readBlockDetail, readBlockFull, searchBlockDetails } from './block-store.js';
import type { BlockDetailKind } from './types.js';

const VALID_DETAIL_KINDS = new Set<BlockDetailKind>([
  'web_search',
  'tool_call',
  'mcp_tool',
  'attachment',
  'surface',
  'reasoning',
]);

const SAFE_ID_RE = /^[A-Za-z0-9_-]{1,128}$/;

export interface MemoryVerifyScope {
  excludeSessionId?: string | null;
  allowedSessionIds?: ReadonlySet<string> | null;
  allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
}

export interface MemoryVerifyToolResult {
  ok: boolean;
  tool: string;
  text: string;
  meta?: Record<string, unknown>;
}

export const MEMORY_VERIFY_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'memory_read_block',
      description:
        '按 blockId 读取历史问答 Block 原文（支持 offset/limit 无损分页，或传 match 对原件 100% 全文精确核验关键词是否存在）。' +
        '当证据标注「局部截断」或需核对某项事实/前提是否成立时调用。',
      parameters: {
        type: 'object',
        properties: {
          blockId: {
            type: 'string',
            description: '证据链接或会话目录给出的 blockId（必填）。',
          },
          offset: {
            type: 'integer',
            minimum: 0,
            description: '精确分页起始字符偏移量（默认 0；续读传上次返回的 nextOffset）。',
          },
          limit: {
            type: 'integer',
            minimum: 500,
            maximum: 16000,
            description: '单次最多返回字符数（默认 8000，上限 16000）。',
          },
          part: {
            type: 'string',
            enum: ['all', 'user', 'assistant'],
            description: '读取范围：all（完整 Q↔A，默认）、user、assistant。',
          },
          match: {
            type: 'string',
            description:
              '可选：对原件 100% 全文扫描核验关键词（大小写不敏感，支持用 | 分隔多个词）；命中返回行上下文，0 命中明确证明全文不存在。',
          },
          includeNeighbors: {
            type: 'boolean',
            description: '是否附带同会话上一轮/下一轮 Block 预览与 blockId（默认 false）。',
          },
        },
        required: ['blockId'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'memory_read_detail',
      description:
        '按 detailId 读取 Tier 3 外部细节冷快照（如工具输出、网页无障碍树快照、长附件、工作台数据）。' +
        '传 match 可在 100% 原件全文中一次性核验某字段/选项是否存在（最适合证伪假前提与查找完整选项列表）；' +
        '传 offset/limit 可无损分页看全；都不传则按 focus 居中截取。',
      parameters: {
        type: 'object',
        properties: {
          detailId: {
            type: 'string',
            description: '证据链接或会话目录给出的 detailId（形如 dt-...，必填）。',
          },
          offset: {
            type: 'integer',
            minimum: 0,
            description: '精确分页起始字符偏移量（传 0 从头看，或传 nextOffset 续读）。',
          },
          limit: {
            type: 'integer',
            minimum: 500,
            maximum: 16000,
            description: '单次最多返回字符数（默认 8000，上限 16000）。',
          },
          focus: {
            type: 'string',
            description: '可选聚焦关键词（未传 offset/match 时居中截取）。',
          },
          match: {
            type: 'string',
            description:
              '可选：对冷快照 100% 原文按行精确核验关键词（支持 | 分隔多词，如 "SSD|TB|300" 或 "Amortiz"）；' +
              '返回全部匹配数与上下文行，0 命中即严格证明原件全文不存在该词。',
          },
        },
        required: ['detailId'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'memory_list_session_blocks',
      description:
        '按 sessionId 列出该历史会话活跃路径上的全部轮次/页面 Block 目录（含每轮 blockId、简短预览及挂载的 detailId 列表）。' +
        '当当前打开的片段不是目标页面或需要查看同会话其他步骤/冷快照时调用。',
      parameters: {
        type: 'object',
        properties: {
          sessionId: {
            type: 'string',
            description: '证据链接给出的 sessionId（必填）。',
          },
        },
        required: ['sessionId'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'memory_search_details',
      description:
        '按关键词直接全库检索全部已归档的 Tier 3 外部细节冷快照（网页无障碍树、下拉菜单/弹窗状态变化、工具输出、终端日志、长附件、工作台数据）。' +
        '状态变化（新展开菜单/弹窗/值翻转）权重最高；当流前召回遗漏目标页面/冷箱，或需全库排查某控件/选项/报错是否存在时调用，随后用 memory_read_detail 核验。',
      parameters: {
        type: 'object',
        properties: {
          query: {
            type: 'string',
            description: '聚焦实体的关键词（如控件名、下拉选项、弹窗标题、报错短语或字段名，必填）。',
          },
          kind: {
            type: 'string',
            enum: ['web_search', 'tool_call', 'mcp_tool', 'attachment', 'surface', 'reasoning'],
            description: '可选：限定细节类型过滤。',
          },
          limit: {
            type: 'integer',
            minimum: 1,
            maximum: 15,
            description: '最多返回命中条数（默认 8，上限 15）。',
          },
        },
        required: ['query'],
      },
    },
  },
] as const;

function parseArgsObject(rawArgs: unknown): Record<string, unknown> | null {
  if (rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs)) {
    return rawArgs as Record<string, unknown>;
  }
  if (typeof rawArgs === 'string') {
    const trimmed = rawArgs.trim();
    if (!trimmed) return {};
    try {
      const parsed = JSON.parse(trimmed);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return parsed as Record<string, unknown>;
      }
    } catch {
      return null;
    }
  }
  return null;
}

function clampInt(val: unknown, min: number, max: number): number | undefined {
  if (val === undefined || val === null || val === '') return undefined;
  const n = Number(val);
  if (!Number.isFinite(n)) return undefined;
  return Math.max(min, Math.min(max, Math.floor(n)));
}

export function executeMemoryVerifyTool(
  name: string,
  rawArgs: unknown,
  scope?: MemoryVerifyScope,
): MemoryVerifyToolResult {
  const args = parseArgsObject(rawArgs);
  if (!args) {
    return { ok: false, tool: name, text: '参数解析失败：需要合法 JSON 对象。' };
  }

  if (name === 'memory_read_block') {
    const blockId = String(args.blockId || '').trim();
    if (!blockId || !SAFE_ID_RE.test(blockId)) {
      return { ok: false, tool: name, text: '无效的 blockId（仅允许字母、数字、下划线与连字符）。' };
    }
    const offset = clampInt(args.offset, 0, 10_000_000);
    const limit = clampInt(args.limit, 500, 16_000) ?? 8_000;
    const partRaw = String(args.part || 'all').trim().toLowerCase();
    const part: 'all' | 'user' | 'assistant' =
      partRaw === 'user' || partRaw === 'assistant' ? partRaw : 'all';
    const match = typeof args.match === 'string' ? args.match.trim().slice(0, 160) : '';
    const includeNeighbors = args.includeNeighbors === true;

    const res = readBlockFull(blockId, {
      part,
      offset,
      limit,
      match: match || undefined,
      includeNeighbors,
      excludeSessionId: scope?.excludeSessionId,
      allowedSessionIds: scope?.allowedSessionIds,
      allowCurrentSessionNodeIds: scope?.allowCurrentSessionNodeIds,
    });
    if (!res) {
      return { ok: false, tool: name, text: `未找到或无权访问 blockId=${blockId}。` };
    }
    return {
      ok: true,
      tool: name,
      text: res.text,
      meta: {
        blockId: res.blockId,
        sessionId: res.sessionId,
        totalChars: res.totalChars,
        hasMore: res.hasMore,
        nextOffset: res.nextOffset,
        verifiedFull: res.verifiedFull,
        totalMatches: res.totalMatches,
      },
    };
  }

  if (name === 'memory_read_detail') {
    const detailId = String(args.detailId || '').trim();
    if (!detailId || !SAFE_ID_RE.test(detailId)) {
      return { ok: false, tool: name, text: '无效的 detailId（仅允许字母、数字、下划线与连字符）。' };
    }
    const offset = clampInt(args.offset, 0, 10_000_000);
    const limit = clampInt(args.limit, 500, 16_000) ?? 8_000;
    const focus = typeof args.focus === 'string' ? args.focus.trim().slice(0, 160) : '';
    const match = typeof args.match === 'string' ? args.match.trim().slice(0, 160) : '';

    const res = readBlockDetail(detailId, {
      offset,
      limit,
      focus: focus || undefined,
      match: match || undefined,
      excludeSessionId: scope?.excludeSessionId,
      allowedSessionIds: scope?.allowedSessionIds,
      allowCurrentSessionNodeIds: scope?.allowCurrentSessionNodeIds,
    });
    if (!res) {
      return { ok: false, tool: name, text: `未找到或无权访问 detailId=${detailId}。` };
    }
    return {
      ok: true,
      tool: name,
      text: res.text,
      meta: {
        detailId: res.meta.id,
        sessionId: res.meta.sessionId,
        blockId: res.meta.blockId,
        totalChars: res.totalChars,
        hasMore: res.hasMore,
        nextOffset: res.nextOffset,
        verifiedFull: res.verifiedFull,
        totalMatches: res.totalMatches,
      },
    };
  }

  if (name === 'memory_list_session_blocks') {
    const sessionId = String(args.sessionId || '').trim();
    if (!sessionId || !SAFE_ID_RE.test(sessionId)) {
      return { ok: false, tool: name, text: '无效的 sessionId（仅允许字母、数字、下划线与连字符）。' };
    }
    const entries = listSessionBlockIndex(sessionId, scope);
    if (!entries.length) {
      return { ok: false, tool: name, text: `会话 sessionId=${sessionId} 无可访问的 Block 目录或不存在。` };
    }
    const cap = 60;
    const shown = entries.slice(0, cap);
    const lines = [
      `[会话 Block 目录 | sessionId=${sessionId} | 共 ${entries.length} 轮${entries.length > cap ? `（展示前 ${cap} 轮）` : '（已完整列出）'}]`,
    ];
    for (const e of shown) {
      const turnTag = e.turnIndex >= 0 ? `#${e.turnIndex + 1}` : '?';
      const detTag = e.detailIds.length
        ? ` | detailIds=[${e.detailIds.join(', ')}]${e.detailSummary ? ` (${e.detailSummary.slice(0, 80)})` : ''}`
        : '';
      const qPrev = e.userPreview ? `Q: ${e.userPreview.slice(0, 100)}` : '';
      const aPrev = e.assistantPreview ? `A: ${e.assistantPreview.slice(0, 100)}` : '';
      lines.push(`- turn ${turnTag} | blockId=${e.blockId} | ${[qPrev, aPrev].filter(Boolean).join(' / ')}${detTag}`);
    }
    return {
      ok: true,
      tool: name,
      text: lines.join('\n'),
      meta: { sessionId, count: entries.length },
    };
  }

  if (name === 'memory_search_details') {
    const query = String(args.query || '').trim().slice(0, 160);
    if (!query) {
      return { ok: false, tool: name, text: '无效的 query：请提供非空搜索关键词。' };
    }
    const kindRaw = typeof args.kind === 'string' ? args.kind.trim() : '';
    const kind = VALID_DETAIL_KINDS.has(kindRaw as BlockDetailKind) ? (kindRaw as BlockDetailKind) : null;
    const limit = clampInt(args.limit, 1, 15) ?? 8;

    const hits = searchBlockDetails(query, {
      kind,
      limit,
      excludeSessionId: scope?.excludeSessionId,
      allowedSessionIds: scope?.allowedSessionIds,
      allowCurrentSessionNodeIds: scope?.allowCurrentSessionNodeIds,
    });
    if (!hits.length) {
      return {
        ok: true,
        tool: name,
        text: `[冷箱全文关键词反查 | query="${query}" | 精确全词命中: 0 条（全库可访问外部细节中未检索到匹配项）]`,
        meta: { query, count: 0, strictCount: 0 },
      };
    }
    const strictCount = hits.filter((h) => h.matchMode === 'strict').length;
    const relaxedCount = hits.length - strictCount;
    const headerSummary = strictCount === 0
      ? `精确全词命中: 0 条（全库可访问冷快照中无同时包含全部关键词的记录）；以下仅列出最接近的 ${hits.length} 条部分词宽松匹配供参考`
      : `精确全词命中: ${strictCount} 条${relaxedCount ? ` + 部分词补充 ${relaxedCount} 条` : ''}`;
    const lines = [
      `[冷箱全文关键词反查 | query="${query}" | ${headerSummary} | 可调 memory_read_detail(detailId, match="...") 或 offset=0 精读核验]`,
    ];
    for (let i = 0; i < hits.length; i += 1) {
      const h = hits[i];
      const deltaBadge = h.matchedInDelta ? ' [状态变化命中]' : '';
      const modeBadge = h.matchMode === 'relaxed'
        ? ` [部分词匹配 ${h.matchedTerms ?? '?'}/${h.totalTerms ?? '?'}]`
        : '';
      const dateStr = h.sourceDate ? ` | ${h.sourceDate}` : '';
      lines.push(
        `${i + 1}. detailId=${h.detailId} | sessionId=${h.sessionId} | blockId=${h.blockId}${dateStr} | ${h.toolName} | ${h.title}${deltaBadge}${modeBadge}\n   ${h.snippet}`,
      );
    }
    return {
      ok: true,
      tool: name,
      text: lines.join('\n'),
      meta: {
        query,
        count: hits.length,
        strictCount,
        detailIds: hits.map((h) => h.detailId),
      },
    };
  }

  return { ok: false, tool: name, text: `不支持的只读核验工具：${name}` };
}
