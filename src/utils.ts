/**
 * Internal shared pure helpers for memory-manage v2 (zero dependencies, zero side effects).
 */
import type { AttachmentKind } from './types.js';

export const SAFE_ID_RE = /^[A-Za-z0-9_-]{1,160}$/;

export const VALID_ATTACHMENT_KINDS: ReadonlySet<AttachmentKind> = new Set<AttachmentKind>([
  'tool_output',
  'mcp_output',
  'web_search',
  'file',
  'surface',
]);

/** Normalize both v2 AttachmentKind values and legacy v1 BlockDetailKind aliases. */
export function normalizeAttachmentKind(raw: unknown): AttachmentKind {
  const s = String(raw || '').trim().toLowerCase();
  if (s === 'tool_output' || s === 'tool_call') return 'tool_output';
  if (s === 'mcp_output' || s === 'mcp_tool') return 'mcp_output';
  if (s === 'web_search') return 'web_search';
  if (s === 'file' || s === 'attachment') return 'file';
  if (s === 'surface') return 'surface';
  return 'tool_output';
}

export function isLocalUrl(url: string): boolean {
  return /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\]|host\.docker\.internal)(:\d+)?(\/|$)/i.test(url);
}

export const DEFAULT_FAST_LLM_MODEL = 'gpt-4o-mini';

export function resolveFastModel(envOverride: string | undefined, cfgFastModel?: string): string {
  return String(envOverride || '').trim() || String(cfgFastModel || '').trim() || DEFAULT_FAST_LLM_MODEL;
}

export function applyNoThinkingFlag(reqBody: Record<string, unknown>, disableThinking?: boolean): void {
  if (disableThinking === true) {
    reqBody.thinking = { type: 'disabled' };
  }
}

export function isOpenCodeUrl(url: string): boolean {
  if (!url) return false;
  try {
    const host = new URL(url).hostname.toLowerCase();
    return host === 'opencode.ai' || host.endsWith('.opencode.ai');
  } catch {
    return false;
  }
}

/**
 * Build OpenAI-compatible provider HTTP headers.
 * Merges `extraHeaders` and automatically attaches a stable `x-opencode-session` header
 * when targeting OpenCode Go/Zen (`opencode.ai`), which requires it for session routing & KV cache.
 */
export function buildProviderHeaders(opts: {
  baseUrl?: string;
  apiKey?: string;
  extraHeaders?: Record<string, string>;
  sessionId?: string | null;
}): Record<string, string> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (opts.apiKey) headers.Authorization = `Bearer ${opts.apiKey}`;
  if (opts.extraHeaders) {
    for (const [k, v] of Object.entries(opts.extraHeaders)) {
      if (k && typeof v === 'string' && v.trim()) headers[k] = v;
    }
  }
  if (opts.baseUrl && isOpenCodeUrl(opts.baseUrl)) {
    const hasSessionHeader = Object.keys(headers).some((k) => k.toLowerCase() === 'x-opencode-session');
    if (!hasSessionHeader) {
      const raw = String(opts.sessionId || '').trim().replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 64);
      headers['x-opencode-session'] = raw ? (raw.startsWith('ses_') ? raw : `ses_${raw}`) : 'ses_memory_manage';
    }
  }
  return headers;
}

let warnedMissingBaseUrl = false;

export function resolveEndpointUrl(baseUrl: string, suffix: string, alreadyEndsRe?: RegExp): string {
  const clean = String(baseUrl || process.env.OPENAI_BASE_URL || '').trim().replace(/\/+$/, '');
  if (!clean) {
    if (!warnedMissingBaseUrl) {
      warnedMissingBaseUrl = true;
      console.warn('[memory-manage] 未配置 baseUrl 且未设置 OPENAI_BASE_URL，已跳过外部模型请求。');
    }
    return '';
  }
  if (alreadyEndsRe && alreadyEndsRe.test(clean)) return clean;
  return `${clean}/${suffix.replace(/^\/+/, '')}`;
}

export function extractJsonObject(text: string): Record<string, unknown> | null {
  const raw = String(text || '').trim();
  if (!raw) return null;
  const fenced = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1].trim() : raw;
  try {
    const parsed = JSON.parse(candidate);
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch { /* try brace slice */ }
  const first = candidate.indexOf('{');
  const last = candidate.lastIndexOf('}');
  if (first >= 0 && last > first) {
    try {
      const parsed = JSON.parse(candidate.slice(first, last + 1));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return parsed as Record<string, unknown>;
      }
    } catch { /* ignore */ }
  }
  return null;
}

export function normalizeEntityName(raw: string): string {
  return String(raw || '')
    .trim()
    .replace(/^[\s"'`“”‘’()（）[\]【】<>《》.,，。:：;；/\\|+-]+|[\s"'`“”‘’()（）[\]【】<>《》.,，。:：;；/\\|+-]+$/g, '')
    .replace(/\s+/g, ' ')
    .toLowerCase();
}
