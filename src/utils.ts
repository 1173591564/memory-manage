/**
 * Internal shared pure helpers for memory-manage (zero dependencies, zero side effects).
 */
import type { BlockDetailKind } from './types.js';

export const SAFE_ID_RE = /^[A-Za-z0-9_-]{1,160}$/;

const EVOLUTION_QUERY_RE =
  /(?:最初|原本|本来|之前为什么|曾经为什么|以前为什么|怎么变|如何演变|怎么演变|演变过程|变化过程|前后变化|改变.*原因|态度变化|偏好变化|为什么改|为何改|以前[喜欢讨厌用吃喝住]|曾经[喜欢讨厌用吃喝住])|\b(?:initially|originally|used\s+to|previously|reason(?:s)?\s+(?:behind|for)\s+(?:previous\s+)?(?:update|change|shift)|why\s+(?:did|have)\s+i\s+(?:change|stop|quit|switch|update)|how\s+(?:has|have|did)\s+my\b.{0,48}\b(?:evolv\w*|chang\w*|shift\w*)|before\s+i\s+(?:switched|changed|updated|moved|stopped)|preference\s+evolution|changed\s+my\s+mind)\b/i;

/** 检测问句是否在追问“历史演变/最初立场/改变原因”（此类问句需豁免 superseded 压制，保留旧版本链路） */
export function isEvolutionQuery(query: string): boolean {
  return EVOLUTION_QUERY_RE.test(String(query || ''));
}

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
