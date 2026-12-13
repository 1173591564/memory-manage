/**
 * Host dependency-injection contract for memory-manage v2.
 *
 * The engine never imports host-specific singletons (ORM, sessions, config, surfaces, usage).
 * Hosts (Workbot, standalone SQLite runner, CLI, MCP servers) inject capabilities once
 * via `configureMemoryHost(host)`.
 */
import type {
  BudgetCheckpointHint,
  ChatNode,
  ContextBudget,
  SessionChangeEvent,
  SessionTree,
  SurfaceChangeEvent,
  SurfaceLike,
  Usage,
} from './types.js';

export interface Where {
  [column: string]: unknown;
}

export interface MemoryDb {
  readonly kind: string;
  readonly file?: string;
  exec(sql: string): void;
  transaction<T>(fn: () => T): T;
  insert(table: string, row: Record<string, unknown>): void;
  upsert(table: string, row: Record<string, unknown>): void;
  update(table: string, where: Where, patch: Record<string, unknown>): void;
  delete(table: string, where: Where): void;
  deleteAll(table: string): void;
  get(table: string, where: Where): any;
  all(table: string, where?: Where): any[];
  queryRaw?(sql: string, ...params: unknown[]): any[];
  runRaw?(sql: string, ...params: unknown[]): void;
  close(): void;
}

export interface MemoryRuntimeConfig {
  apiKey?: string;
  baseUrl?: string;
  /** Default fast non-thinking LLM model for async structural extraction & L0 compaction. */
  fastModel?: string;
  /** Explicitly send `thinking: { type: 'disabled' }` for models supporting thinking toggle. */
  disableThinking?: boolean;
  /** Optional extra HTTP headers merged into LLM & Embedding requests. */
  extraHeaders?: Record<string, string>;
  embeddingBaseUrl?: string;
  embeddingApiKey?: string;
  embeddingModel?: string;
  /** Optional Matryoshka (MRL) output dimension for Qwen3 / OpenAI embedding models (default 1024 for Qwen3). */
  embeddingDimension?: number;
  rerankBaseUrl?: string;
  rerankApiKey?: string;
  rerankModel?: string;
  /** Model-agnostic recall gate floor for content Cross-Encoder reranker scores (default 0.15). */
  rerankFloor?: number;
  /** Model-agnostic recall gate floor for content vector cosine similarity (default 0.45). */
  vectorFloor?: number;
  /** Relative drop ratio from Top-1 score for admitting secondary content hits (default 0.35). */
  relativeDropRatio?: number;
  /** Cosine threshold for query-to-query trigger recall without lexical overlap (default 0.62). */
  triggerVectorFloor?: number;
  /** Whether async entity+trigger structural extraction runs automatically after turns (default true). */
  structAutoExtract?: boolean;
  autoCompact?: boolean;
  autoCompactThreshold?: number;
}

export interface MemoryHost {
  getDb(): MemoryDb;
  inTx?<T>(fn: () => T): T;
  getDetailsDir(): string;
  getConfig(): MemoryRuntimeConfig;
  getSession(id: string): SessionTree | null;
  listSessionHeads(): Array<{ id: string; title: string; updatedAt: number }>;
  exportSessions(): SessionTree[];
  pathOf(session: SessionTree, upToId?: string | null): ChatNode[];
  updateSession?(id: string, patch: Record<string, unknown>): unknown;
  /** Generic optional hook invoked after a working-memory compaction checkpoint is committed. */
  onCompactionCommitted?(sessionId: string, checkpointId: string): void;
  onSessionChange?(fn: (evt: SessionChangeEvent) => void): void;
  onSessionDrop?(fn: (sessionId: string) => void): void;
  onSurfaceChange?(fn: (evt: SurfaceChangeEvent) => void): void;
  loadSurfaces?(): SurfaceLike[];
  estimateTokens?(text: string): number;
  computeSessionContextBudget?(session: SessionTree, cpHint?: BudgetCheckpointHint | null): ContextBudget;
  normalizeUsage?(raw: unknown): Usage | null;
  recordUsage?(rec: {
    sessionId: string | null;
    nodeId?: string | null;
    source: 'fast' | 'deep' | 'gui' | 'compact' | 'action' | 'profile' | 'recall';
    model: string;
    usage: unknown;
  }): void;
}

let activeHost: MemoryHost | null = null;

/** Register or replace the active MemoryHost adapter. */
export function configureMemoryHost(host: MemoryHost): MemoryHost {
  activeHost = host;
  return host;
}

export function hasMemoryHost(): boolean {
  return activeHost !== null;
}

export function getMemoryHost(): MemoryHost {
  if (!activeHost) {
    throw new Error('memory-manage: MemoryHost has not been configured. Call configureMemoryHost(host) or openStandaloneMemory(...) first.');
  }
  return activeHost;
}

/* ---------- Internal convenience accessors used by engine modules ---------- */

export function getDb(): MemoryDb {
  return getMemoryHost().getDb();
}

export function inTx<T>(fn: () => T): T {
  const h = getMemoryHost();
  return h.inTx ? h.inTx(fn) : h.getDb().transaction(fn);
}

export function getDetailsDir(): string {
  return getMemoryHost().getDetailsDir();
}

export function getConfig(): MemoryRuntimeConfig {
  return getMemoryHost().getConfig();
}

export function getSession(id: string): SessionTree | null {
  return getMemoryHost().getSession(id);
}

export function listSessionHeads(): Array<{ id: string; title: string; updatedAt: number }> {
  return getMemoryHost().listSessionHeads();
}

export function exportSessions(): SessionTree[] {
  return getMemoryHost().exportSessions();
}

export function pathOf(session: SessionTree, upToId?: string | null): ChatNode[] {
  return getMemoryHost().pathOf(session, upToId);
}

export function updateSession(id: string, patch: Record<string, unknown>): unknown {
  return getMemoryHost().updateSession?.(id, patch);
}

export function notifyCompactionCommitted(sessionId: string, checkpointId: string): void {
  getMemoryHost().onCompactionCommitted?.(sessionId, checkpointId);
}

export function onSessionChange(fn: (evt: SessionChangeEvent) => void): void {
  getMemoryHost().onSessionChange?.(fn);
}

export function onSessionDrop(fn: (sessionId: string) => void): void {
  getMemoryHost().onSessionDrop?.(fn);
}

export function onSurfaceChange(fn: (evt: SurfaceChangeEvent) => void): void {
  getMemoryHost().onSurfaceChange?.(fn);
}

export function loadSurfaces(): SurfaceLike[] {
  return getMemoryHost().loadSurfaces ? getMemoryHost().loadSurfaces!() : [];
}

/** Lightweight fallback token estimator when host does not supply one. */
export function estimateTokens(text: string): number {
  const custom = activeHost?.estimateTokens;
  if (custom) return custom(text);
  const s = String(text || '');
  if (!s) return 0;
  let cjk = 0;
  for (let i = 0; i < s.length; i += 1) {
    const code = s.charCodeAt(i);
    if (code >= 0x4e00 && code <= 0x9fff) cjk += 1;
  }
  return Math.ceil(cjk * 1.15 + (s.length - cjk) / 3.8);
}

export function normalizeUsage(raw: unknown): Usage | null {
  const custom = activeHost?.normalizeUsage;
  if (custom) return custom(raw);
  if (!raw || typeof raw !== 'object') return null;
  const u = raw as Record<string, unknown>;
  const p = Number(u.prompt_tokens ?? u.input_tokens ?? 0);
  const c = Number(u.completion_tokens ?? u.output_tokens ?? 0);
  if (!Number.isFinite(p) && !Number.isFinite(c)) return null;
  const prompt_tokens = Number.isFinite(p) && p > 0 ? Math.floor(p) : 0;
  const completion_tokens = Number.isFinite(c) && c > 0 ? Math.floor(c) : 0;
  if (prompt_tokens === 0 && completion_tokens === 0) return null;

  const out: Usage = {
    prompt_tokens,
    completion_tokens,
    total_tokens: prompt_tokens + completion_tokens,
  };
  const ptDetails = u.prompt_tokens_details as { cached_tokens?: unknown } | undefined;
  const rawHit = u.prompt_cache_hit_tokens ?? ptDetails?.cached_tokens;
  const hitNum = rawHit !== undefined && rawHit !== null ? Number(rawHit) : NaN;
  if (Number.isFinite(hitNum) && hitNum >= 0) {
    out.prompt_cache_hit_tokens = Math.floor(hitNum);
  }
  const rawMiss = u.prompt_cache_miss_tokens;
  const missNum = rawMiss !== undefined && rawMiss !== null ? Number(rawMiss) : NaN;
  if (Number.isFinite(missNum) && missNum >= 0) {
    out.prompt_cache_miss_tokens = Math.floor(missNum);
  } else if (out.prompt_cache_hit_tokens !== undefined) {
    out.prompt_cache_miss_tokens = Math.max(0, prompt_tokens - out.prompt_cache_hit_tokens);
  }
  const ctDetails = u.completion_tokens_details as { reasoning_tokens?: unknown } | undefined;
  const rawReasoning = u.reasoning_tokens ?? ctDetails?.reasoning_tokens;
  const reasoningNum = rawReasoning !== undefined && rawReasoning !== null ? Number(rawReasoning) : NaN;
  if (Number.isFinite(reasoningNum) && reasoningNum >= 0) {
    out.reasoning_tokens = Math.floor(reasoningNum);
  }
  return out;
}

export function computeSessionContextBudget(
  session: SessionTree,
  cpHint?: BudgetCheckpointHint | null,
): ContextBudget {
  const custom = activeHost?.computeSessionContextBudget;
  if (custom) return custom(session, cpHint);
  const nodes = pathOf(session);
  const wmIdx = cpHint?.watermarkNodeId ? nodes.findIndex((n) => n.id === cpHint.watermarkNodeId) : -1;
  const tail = wmIdx >= 0 ? nodes.slice(wmIdx + 1) : nodes;
  const usedTokens = (cpHint?.memoryTokens || 0) + tail.reduce((acc, n) => acc + estimateTokens(n.content || ''), 0);
  const contextWindow = 1_000_000;
  const thresholdTokens = 256_000;
  return {
    usedTokens,
    contextWindow,
    ratio: usedTokens / contextWindow,
    level: usedTokens >= thresholdTokens ? 'high' : usedTokens >= thresholdTokens * 0.7 ? 'warn' : 'ok',
    thresholdTokens,
    autoCompactEnabled: false,
    measured: false,
    uncompactedMessages: tail.length,
    watermarkNodeId: cpHint?.watermarkNodeId ?? null,
    compactedCount: cpHint?.compactedCount ?? 0,
    savedTokens: cpHint?.savedTokens ?? 0,
  };
}

export function recordUsage(rec: {
  sessionId: string | null;
  nodeId?: string | null;
  source: 'fast' | 'deep' | 'gui' | 'compact' | 'action' | 'profile' | 'recall';
  model: string;
  usage: unknown;
}): void {
  activeHost?.recordUsage?.(rec);
}

export function sameOriginUrl(a: string, b: string): boolean {
  if (!a || !b) return false;
  try {
    return new URL(a).origin === new URL(b).origin;
  } catch {
    return false;
  }
}
