/**
 * memory-manage (mvp-3) public entry point.
 *
 * Four-tier long-term memory engine for LLM agents (zero runtime dependencies):
 *   - L0: Branch-safe Working Memory checkpoints (`memory.ts`, `memory-compactor.ts`)
 *   - L1: Isolated User Profile facts with `sourceBlockId` grounding (`user-profile.ts`)
 *   - L2: Deterministic `Session -> Block(Q<->A)` projection (`block-store.ts`)
 *   - L3: External cold detail JSON archive (`block-store.ts`)
 *   - Index & Retrieval: FTS5 + Int8 VectorSlab + Cross-Encoder Reranker + Pure Librarian
 *     (`tokenizer.ts`, `embeddings.ts`, `reranker.ts`, `vector-slab.ts`, `search-index.ts`,
 *      `search.ts`, `rag-recall.ts`, `agentic-recall.ts`)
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
export * from './search.js';
export * from './rag-recall.js';
export * from './user-profile.js';
export * from './agentic-recall.js';
export * from './feedback-learner.js';
export * from './verify-tools.js';
export * from './standalone.js';
