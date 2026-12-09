/**
 * Shared domain types for memory-manage (zero runtime code).
 * Designed to stay structurally compatible with host chat trees and standalone SQLite storage.
 */

export interface UrlCitation {
  type: 'url_citation';
  url_citation: { url: string; title?: string; start_index: number; end_index: number };
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens?: number;
  reasoning_tokens?: number;
  prompt_cache_hit_tokens?: number;
  prompt_cache_miss_tokens?: number;
  prompt_tokens_details?: { cached_tokens?: number };
  completion_tokens_details?: { reasoning_tokens?: number };
}

export interface ContextBudget {
  usedTokens: number;
  contextWindow: number;
  ratio: number;
  level: 'ok' | 'warn' | 'high';
  thresholdTokens: number;
  autoCompactEnabled: boolean;
  measured: boolean;
  uncompactedMessages: number;
  watermarkNodeId: string | null;
  compactedCount: number;
  savedTokens: number;
}

export interface BudgetCheckpointHint {
  watermarkNodeId: string | null;
  compactedCount: number;
  savedTokens: number;
  memoryTokens: number;
  createdAt?: number;
}

export interface WorkingMemory {
  goal: string;
  constraints: string[];
  verifiedFacts: string[];
  exclusions: string[];
  openQuestions: string[];
  rollingSummary: string;
  pinnedNotes: string[];
}

export interface MemoryCheckpoint {
  id: string;
  sessionId: string;
  watermarkNodeId: string | null;
  memory: WorkingMemory;
  trigger: 'auto' | 'manual' | 'rewind' | 'handoff' | 'edit';
  beforeTokens: number;
  afterTokens: number;
  compactedCount: number;
  createdAt: number;
  updatedAt: number;
}

export interface RecallItem {
  chunkId: string;
  sessionId: string;
  sessionTitle: string;
  nodeId: string | null;
  blockId?: string | null;
  turnIndex?: number | null;
  kind: 'message' | 'memory' | 'surface';
  snippet: string;
  score: number;
  matchType: 'fts' | 'vector' | 'hybrid' | 'memory';
  sourceDate?: string;
  sourceCreatedAt?: number;
  section?: string;
  reranked?: boolean;
  rerankScore?: number;
  supersededByBlockId?: string | null;
}

export type BlockDetailKind = 'web_search' | 'tool_call' | 'mcp_tool' | 'attachment' | 'surface' | 'reasoning';

export interface BlockRecord {
  id: string;
  sessionId: string;
  userNodeId: string | null;
  assistantNodeId: string | null;
  turnIndex: number;
  isActive: boolean;
  hasDetails: boolean;
  detailSummary: string;
  utilityBias?: number;
  utilityCount?: number;
  hubNoiseCount?: number;
  lastHelpfulAt?: number | null;
  supersededByBlockId?: string | null;
  createdAt: number;
  updatedAt: number;
}

export interface BlockDetailMeta {
  id: string;
  sessionId: string;
  blockId: string;
  nodeId: string | null;
  kind: BlockDetailKind;
  toolName: string;
  title: string;
  filePath: string;
  bytes: number;
  sourceCreatedAt: number;
  createdAt: number;
}

export interface ReadBlockFullResult {
  blockId: string;
  sessionId: string;
  sessionTitle: string;
  turnIndex: number;
  sourceDate: string;
  part: 'all' | 'user' | 'assistant';
  userChars: number;
  assistantChars: number;
  totalChars: number;
  shownStart: number;
  shownEnd: number;
  hasMore: boolean;
  nextOffset: number | null;
  prevBlockId: string | null;
  nextBlockId: string | null;
  prevPreview?: string;
  nextPreview?: string;
  details: Array<{
    id: string;
    kind: BlockDetailKind;
    toolName: string;
    title: string;
    bytes: number;
    sourceDate: string;
  }>;
  text: string;
  verifiedFull?: boolean;
  matchQuery?: string;
  totalMatches?: number;
}

export interface ReadBlockDetailResult {
  meta: BlockDetailMeta;
  text: string;
  totalChars: number;
  shownStart: number;
  shownEnd: number;
  hasMore: boolean;
  nextOffset: number | null;
  verifiedFull?: boolean;
  matchQuery?: string;
  totalMatches?: number;
}

export interface BlockDetailSearchHit {
  detailId: string;
  sessionId: string;
  sessionTitle: string;
  blockId: string;
  nodeId: string | null;
  kind: BlockDetailKind;
  toolName: string;
  title: string;
  bytes: number;
  sourceDate: string;
  score: number;
  matchedInDelta: boolean;
  matchMode?: 'strict' | 'relaxed';
  matchedTerms?: number;
  totalTerms?: number;
  snippet: string;
}

export interface SessionBlockIndexEntry {
  blockId: string;
  turnIndex: number;
  sourceDate: string;
  userChars: number;
  assistantChars: number;
  userPreview: string;
  assistantPreview: string;
  hasDetails: boolean;
  detailSummary: string;
  detailIds: string[];
}

export type UserProfileCategory = 'preference' | 'equipment' | 'habit' | 'constraint' | 'identity' | 'project';

export type ProfileFactStatus = 'active' | 'superseded' | 'forgotten';

export interface ProfileFactHistoryEntry {
  fact: string;
  at: string;
  sourceBlockId?: string | null;
}

export interface UserProfileFact {
  id: string;
  category: UserProfileCategory;
  fact: string;
  sourceSessionId: string | null;
  sourceBlockId?: string | null;
  pinned: boolean;
  confidence: number;
  status?: ProfileFactStatus;
  supersededBy?: string | null;
  history?: ProfileFactHistoryEntry[];
  utilityBias?: number;
  utilityCount?: number;
  helpfulCount?: number;
  lastHelpfulAt?: number | null;
  createdAt: number;
  updatedAt: number;
}

export interface ProfileRecallItem {
  id: string;
  category: UserProfileCategory;
  fact: string;
  sourceSessionId?: string | null;
  sourceBlockId?: string | null;
  pinned?: boolean;
  score?: number;
  status?: ProfileFactStatus;
  supersededBy?: string | null;
  history?: ProfileFactHistoryEntry[];
  utilityBias?: number;
}

export interface RecallTraceStep {
  round: number;
  tool: 'search_history' | 'read_session' | 'read_detail' | 'search_details';
  query?: string;
  dateFrom?: string;
  dateTo?: string;
  sessionId?: string;
  blockId?: string;
  detailId?: string;
  hitCount: number;
}

export interface ChatNode {
  id: string;
  parentId: string | null;
  role: 'user' | 'assistant';
  content: string;
  reasoning?: string | null;
  model?: string | null;
  createdAt: number;
  deep?: boolean | null;
  artifactHtml?: string | null;
  tools?: object[] | null;
  files?: object[] | null;
  annotations?: UrlCitation[] | null;
  serverCalls?: object[] | null;
  usage?: Usage | null;
}

export interface ChatSession {
  id: string;
  title: string;
  model: string;
  createdAt: number;
  updatedAt: number;
  leafId: string | null;
  hermesId?: string | null;
  hermesGen?: number | null;
  deepSeedPending?: boolean | null;
}

export interface SessionTree extends ChatSession {
  nodes: ChatNode[];
}

export interface SurfaceActionLike {
  name: string;
  state: string;
  drafts?: object | null;
  [k: string]: unknown;
}

export interface SurfaceLike {
  id: string;
  sessionId: string;
  anchorNodeId?: string | null;
  title: string;
  revision?: number;
  status: 'active' | 'archived' | string;
  createdAt?: string;
  updatedAt?: string;
  data?: Record<string, unknown>;
  computed?: Record<string, unknown> | null;
  actions?: SurfaceActionLike[];
}

export type SessionChangeEvent =
  | { type: 'node_upsert'; sessionId: string; title: string; node: ChatNode }
  | { type: 'nodes_removed'; sessionId: string; nodeIds: string[] }
  | { type: 'session_deleted'; sessionId: string }
  | { type: 'title_updated'; sessionId: string; title: string }
  | { type: 'branch_changed'; sessionId: string }
  | { type: 'sessions_imported' };

export type SurfaceChangeEvent =
  | { type: 'surface_upsert'; surface: SurfaceLike }
  | { type: 'session_removed'; sessionId: string };
