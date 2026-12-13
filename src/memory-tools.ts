/**
 * 5 unified read-only memory tools exposed directly to the main LLM (CONTRACT-V2 §2.4):
 *   1. `memory_search`             — three-way deterministic search (trigger + content + entity)
 *   2. `memory_timeline`           — chronological directory & entity evolution timeline
 *   3. `memory_read_block`         — lossless full Q↔A / reasoning read (offset/limit or 100% match)
 *   4. `memory_search_attachments` — keyword search over cold external attachments (`attachment_fts`)
 *   5. `memory_read_attachment`    — lossless read of cold external attachments (offset/limit, focus, or match)
 *
 * Strictly read-only; enforces caller-provided `MemoryToolScope` (`excludeBlockIds`, `excludeSessionId`, `allowedSessionIds`).
 */
import {
  listTimelineBlocks,
  readBlockAttachment,
  readBlockFull,
  searchBlockAttachments,
} from './block-store.js';
import { recallForTurn } from './recall.js';
import { normalizeAttachmentKind, SAFE_ID_RE, VALID_ATTACHMENT_KINDS } from './utils.js';
import type { AttachmentKind, ReadBlockPart } from './types.js';

export interface MemoryToolScope {
  excludeBlockIds?: ReadonlySet<string> | null;
  excludeSessionId?: string | null;
  allowedSessionIds?: ReadonlySet<string> | null;
}

export interface MemoryToolResult {
  ok: boolean;
  tool: string;
  text: string;
  meta?: Record<string, unknown>;
}

export const MEMORY_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'memory_search',
      description:
        '跨会话检索历史问答 Block（统一合并触发场景、原文混合检索与实体索引，返回紧凑结构化 JSON 块列表）。' +
        '当当前上下文未包含所需历史事实时调用；若返回块标注 truncated!=false 可再用 memory_read_block 读完整原文。',
      parameters: {
        type: 'object',
        properties: {
          query: {
            type: 'string',
            description: '聚焦核心实体或问题意图的搜索词（必填）。',
          },
          entity: {
            type: 'string',
            description: '可选：按具体专名实体（项目名/型号/服务名/人名）精确拉齐跨会话历史块。',
          },
          dateFrom: {
            type: 'string',
            description: '可选：起始日期 YYYY-MM-DD。',
          },
          dateTo: {
            type: 'string',
            description: '可选：结束日期 YYYY-MM-DD。',
          },
          includeSuperseded: {
            type: 'boolean',
            description: '可选：默认 false（优先当前有效版本）；排查旧版或演变过程时传 true。',
          },
          limit: {
            type: 'integer',
            minimum: 1,
            maximum: 15,
            description: '最多返回 Block 条数（默认 8，上限 15）。',
          },
        },
        required: ['query'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'memory_timeline',
      description:
        '按时间顺序浏览历史对话 Block 目录（支持按日期窗口、会话或具体实体过滤，包含版本覆盖标记与挂载附件指针）。' +
        '适合排查时间先后顺序、盘点某实体跨会话演进历史或查看无关键词重合的时间段记录。',
      parameters: {
        type: 'object',
        properties: {
          dateFrom: { type: 'string', description: '可选：起始日期 YYYY-MM-DD。' },
          dateTo: { type: 'string', description: '可选：结束日期 YYYY-MM-DD。' },
          sessionId: { type: 'string', description: '可选：限定单条会话 sessionId。' },
          entity: { type: 'string', description: '可选：限定某个具体实体名。' },
          includeSuperseded: { type: 'boolean', description: '可选：默认 true（展示完整演进脉络）。' },
          order: { type: 'string', enum: ['asc', 'desc'], description: '默认 asc（从旧到新）；查最近动态传 desc。' },
          limit: { type: 'integer', minimum: 1, maximum: 50, description: '返回条数（默认 20，上限 50）。' },
        },
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'memory_read_block',
      description:
        '按 blockId 无损读取历史问答 Block 的完整原文（支持 offset/limit 精确翻页、part=all|user|assistant|reasoning，或传 match 对原件 100% 全文核验关键词）。' +
        '当注入的记忆块标注 truncated!=false 时调用。',
      parameters: {
        type: 'object',
        properties: {
          blockId: { type: 'string', description: '记忆块给出的 blockId（必填）。' },
          part: {
            type: 'string',
            enum: ['all', 'user', 'assistant', 'reasoning'],
            description: '读取范围：all（完整 Q↔A，默认）、user、assistant 或 reasoning（思考过程）。',
          },
          offset: { type: 'integer', minimum: 0, description: '分页起始字符偏移量（默认 0；续读传 nextOffset）。' },
          limit: { type: 'integer', minimum: 500, maximum: 16000, description: '单页最大字符数（默认 8000，上限 16000）。' },
          match: {
            type: 'string',
            description: '可选：对原件 100% 全文扫描核验关键词（大小写不敏感，支持 | 分隔多词）；0 命中严格证明全文不存在。',
          },
          includeNeighbors: {
            type: 'boolean',
            description: '是否附带同会话上一轮/下一轮的 blockId 与预览（默认 false）。',
          },
        },
        required: ['blockId'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'memory_search_attachments',
      description:
        '按关键词反查全部已归档的外部附件冷文件（工具输出、MCP 返回、联网搜索来源、上传文件或工作台快照）。' +
        '定位到 attachmentId 后再调用 memory_read_attachment 精读核验。',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: '聚焦实体的搜索关键词（报错文字、字段名、文件名等，必填）。' },
          kind: {
            type: 'string',
            enum: ['tool_output', 'mcp_output', 'web_search', 'file', 'surface'],
            description: '可选：限定附件类型。',
          },
          limit: { type: 'integer', minimum: 1, maximum: 15, description: '最多返回条数（默认 8，上限 15）。' },
        },
        required: ['query'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'memory_read_attachment',
      description:
        '按 attachmentId 无损读取某条历史 Block 挂载的外部附件冷文件（工具输出、文件原文、搜索来源等）。' +
        '支持 offset/limit 精确分页、focus 居中截取，或传 match 对原件 100% 全文核验关键词是否存在。',
      parameters: {
        type: 'object',
        properties: {
          attachmentId: { type: 'string', description: 'block.attachments 给出的 attachmentId（必填）。' },
          offset: { type: 'integer', minimum: 0, description: '精确分页起始字符偏移量（传 0 从头读，或传 nextOffset 续读）。' },
          limit: { type: 'integer', minimum: 500, maximum: 16000, description: '单次最大字符数（默认 8000，上限 16000）。' },
          focus: { type: 'string', description: '可选：未传 offset/match 时围绕关键词居中截取。' },
          match: {
            type: 'string',
            description: '可选：对附件 100% 原文按行精确核验关键词（支持 | 分隔多词）；0 命中即严格证明原件不存在。',
          },
        },
        required: ['attachmentId'],
      },
    },
  },
] as const;

export const MEMORY_TOOL_NAMES: ReadonlySet<string> = new Set(
  MEMORY_TOOLS.map((t) => t.function.name),
);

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

export async function executeMemoryTool(
  name: string,
  rawArgs: unknown,
  scope?: MemoryToolScope,
): Promise<MemoryToolResult> {
  const args = parseArgsObject(rawArgs);
  if (!args) {
    return { ok: false, tool: name, text: '参数解析失败：需要合法 JSON 对象。' };
  }

  if (name === 'memory_search') {
    const query = String(args.query || '').trim().slice(0, 200);
    if (!query) {
      return { ok: false, tool: name, text: '无效的 query：请提供非空搜索关键词。' };
    }
    const entity = typeof args.entity === 'string' && args.entity.trim() ? args.entity.trim() : null;
    const dateFrom = typeof args.dateFrom === 'string' && args.dateFrom.trim() ? args.dateFrom.trim() : null;
    const dateTo = typeof args.dateTo === 'string' && args.dateTo.trim() ? args.dateTo.trim() : null;
    const includeSuperseded = args.includeSuperseded === true;
    const limit = clampInt(args.limit, 1, 15) ?? 8;

    const rec = await recallForTurn({
      query,
      explicitEntity: entity,
      dateFrom,
      dateTo,
      includeSuperseded,
      maxBlocks: limit,
      excludeBlockIds: scope?.excludeBlockIds,
      excludeSessionId: scope?.excludeSessionId,
      allowedSessionIds: scope?.allowedSessionIds,
    });

    if (!rec.payload || !rec.payload.blocks.length) {
      return {
        ok: true,
        tool: name,
        text: JSON.stringify({ blocks: [] }),
        meta: { count: 0 },
      };
    }
    return {
      ok: true,
      tool: name,
      text: JSON.stringify(rec.payload),
      meta: { count: rec.payload.blocks.length, blockIds: rec.blockIds },
    };
  }

  if (name === 'memory_timeline') {
    const dateFrom = typeof args.dateFrom === 'string' && args.dateFrom.trim() ? args.dateFrom.trim() : null;
    const dateTo = typeof args.dateTo === 'string' && args.dateTo.trim() ? args.dateTo.trim() : null;
    const sessionId = typeof args.sessionId === 'string' && SAFE_ID_RE.test(args.sessionId.trim())
      ? args.sessionId.trim()
      : null;
    const entity = typeof args.entity === 'string' && args.entity.trim() ? args.entity.trim() : null;
    const includeSuperseded = args.includeSuperseded !== false;
    const order = args.order === 'desc' ? 'desc' : 'asc';
    const limit = clampInt(args.limit, 1, 50) ?? 20;

    const entries = listTimelineBlocks({
      dateFrom,
      dateTo,
      sessionId,
      entity,
      includeSuperseded,
      order,
      limit,
      excludeBlockIds: scope?.excludeBlockIds,
      excludeSessionId: scope?.excludeSessionId,
      allowedSessionIds: scope?.allowedSessionIds,
    });

    return {
      ok: true,
      tool: name,
      text: JSON.stringify({ entries }),
      meta: { count: entries.length },
    };
  }

  if (name === 'memory_read_block') {
    const blockId = String(args.blockId || '').trim();
    if (!blockId || !SAFE_ID_RE.test(blockId)) {
      return { ok: false, tool: name, text: '无效的 blockId（仅允许字母、数字、下划线与连字符）。' };
    }
    const offset = clampInt(args.offset, 0, 10_000_000);
    const limit = clampInt(args.limit, 500, 16_000) ?? 8_000;
    const partRaw = String(args.part || 'all').trim().toLowerCase();
    const part: ReadBlockPart =
      partRaw === 'user' || partRaw === 'assistant' || partRaw === 'reasoning' ? partRaw : 'all';
    const match = typeof args.match === 'string' ? args.match.trim().slice(0, 160) : '';
    const includeNeighbors = args.includeNeighbors === true;

    // Deliberately does NOT filter by `excludeBlockIds`: explicit lossless read requested by main LLM always succeeds
    const res = readBlockFull(blockId, {
      part,
      offset,
      limit,
      match: match || undefined,
      includeNeighbors,
      allowedSessionIds: scope?.allowedSessionIds,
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

  if (name === 'memory_search_attachments') {
    const query = String(args.query || '').trim().slice(0, 160);
    if (!query) {
      return { ok: false, tool: name, text: '无效的 query：请提供非空搜索关键词。' };
    }
    const kindRaw = typeof args.kind === 'string' ? args.kind.trim() : '';
    const normKind = kindRaw ? normalizeAttachmentKind(kindRaw) : null;
    const kind: AttachmentKind | null = normKind && VALID_ATTACHMENT_KINDS.has(normKind) ? normKind : null;
    const limit = clampInt(args.limit, 1, 15) ?? 8;

    const hits = searchBlockAttachments(query, {
      kind,
      limit,
      excludeSessionId: scope?.excludeSessionId,
      allowedSessionIds: scope?.allowedSessionIds,
    });
    return {
      ok: true,
      tool: name,
      text: JSON.stringify({ query, hits }),
      meta: { query, count: hits.length, attachmentIds: hits.map((h) => h.attachmentId) },
    };
  }

  if (name === 'memory_read_attachment') {
    const attachmentId = String(args.attachmentId || args.detailId || '').trim();
    if (!attachmentId || !SAFE_ID_RE.test(attachmentId)) {
      return { ok: false, tool: name, text: '无效的 attachmentId（仅允许字母、数字、下划线与连字符）。' };
    }
    const offset = clampInt(args.offset, 0, 10_000_000);
    const limit = clampInt(args.limit, 500, 16_000) ?? 8_000;
    const focus = typeof args.focus === 'string' ? args.focus.trim().slice(0, 160) : '';
    const match = typeof args.match === 'string' ? args.match.trim().slice(0, 160) : '';

    const res = readBlockAttachment(attachmentId, {
      offset,
      limit,
      focus: focus || undefined,
      match: match || undefined,
      allowedSessionIds: scope?.allowedSessionIds,
    });
    if (!res) {
      return { ok: false, tool: name, text: `未找到或无权访问 attachmentId=${attachmentId}。` };
    }
    return {
      ok: true,
      tool: name,
      text: res.text,
      meta: {
        attachmentId: res.meta.id,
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

  return { ok: false, tool: name, text: `不支持的只读记忆工具：${name}` };
}
