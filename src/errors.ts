/** Safe error extraction helpers (zero dependencies). */

export function errorMessage(err: unknown, fallback = '未知错误'): string {
  if (err instanceof Error) return err.message || err.name || fallback;
  if (typeof err === 'string') return err.trim() || fallback;
  if (err && typeof err === 'object') {
    const message = (err as { message?: unknown }).message;
    if (typeof message === 'string' && message.trim()) return message;
    return fallback;
  }
  if (err === undefined || err === null) return fallback;
  try {
    return String(err);
  } catch {
    return fallback;
  }
}

export function errorName(err: unknown): string {
  if (err instanceof Error) return err.name;
  if (err && typeof err === 'object') {
    const name = (err as { name?: unknown }).name;
    if (typeof name === 'string') return name;
  }
  return '';
}

export function isAbortError(err: unknown): boolean {
  if (errorName(err) === 'AbortError') return true;
  return !!(err && typeof err === 'object' && (err as { aborted?: unknown }).aborted === true);
}
