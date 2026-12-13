/**
 * memory-manage v2 public entry point (CONTRACT-V2).
 *
 * Lean, deterministic structured memory engine (zero runtime dependencies):
 *   - 4 core tables: `blocks`, `memoryIndex` (content/trigger/entity), `blockAttachments`, `turnRecalls`
 *   - L0 branch-safe Working Memory checkpoints (`memory.ts`, `memory-compactor.ts`)
 *   - Two-phase write path: sync hot write + async structural extractor (`search-index.ts`, `struct-extractor.ts`)
 *   - `<200ms` three-way deterministic recall & strict 7-field JSON payload (`search.ts`, `recall.ts`)
 *   - 5 unified read-only tools exposed directly to the main LLM (`memory-tools.ts`)
 */
export * from './types.js';
export * from './errors.js';
export * from './host.js';
export * from './tokenizer.js';
export * from './embeddings.js';
export * from './reranker.js';
export * from './vector-slab.js';
export * from './block-store.js';
export * from './memory.js';
export * from './memory-compactor.js';
export * from './search-index.js';
export * from './struct-extractor.js';
export * from './feedback-store.js';
export * from './neural-ranker.js';
export * from './search.js';
export * from './recall.js';
export * from './memory-tools.js';
export * from './standalone.js';

export { buildProviderHeaders, isOpenCodeUrl, normalizeAttachmentKind, normalizeEntityName } from './utils.js';
