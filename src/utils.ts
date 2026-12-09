/**
 * Internal shared pure helpers for memory-manage (zero dependencies, zero side effects).
 */
import type { BlockDetailKind } from './types.js';

export const SAFE_ID_RE = /^[A-Za-z0-9_-]{1,160}$/;

export const VALID_DETAIL_KINDS: ReadonlySet<BlockDetailKind> = new Set<BlockDetailKind>([
  'web_search',
  'tool_call',
  'mcp_tool',
  'attachment',
  'surface',
  'reasoning',
]);

export function isLocalUrl(url: string): boolean {
  return /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\]|host\.docker\.internal)(:\d+)?(\/|$)/i.test(url);
}

export function isDeepSeekModel(model: string): boolean {
  return /^deepseek/i.test(String(model || '').trim());
}

export function resolveEndpointUrl(baseUrl: string, suffix: string, alreadyEndsRe?: RegExp): string {
  const clean = String(baseUrl || '').trim().replace(/\/+$/, '');
  if (!clean) return '';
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
