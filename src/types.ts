/**
 * Shared domain types for memory-manage v2 (zero runtime code).
 *
 * Strictly aligned with docs/CONTRACT-V2.md:
 *   - 4 core tables: blocks, memoryIndex, blockAttachments, turnRecalls
 *   - Unified JSON injection contract: TurnMemoryContextPayload
 *   - 5 unified read-only tools for the main LLM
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

/* ---------- Core Table 1: blocks (8 columns) ---------- */

/** 0 = pending async structural extraction, 1 = done, 2 = skipped (short greeting/ack) */
export type BlockIndexedState = 0 | 1 | 2;

export interface BlockRecord {
  id: string;
  sessionId: string;
  userNodeId: string | null;
  assistantNodeId: string | null;
  isActive: boolean;
  supersededBy: string | null;
  indexed: BlockIndexedState;
  createdAt: number;
}

/* ---------- Core Table 2: memoryIndex (8 columns) ---------- */

export type MemoryIndexKind = 'content' | 'trigger' | 'entity';

export interface MemoryIndexRow {
  id: string;
  blockId: string;
  sessionId: string;
  kind: MemoryIndexKind;
  text: string;
  isActive: boolean;
  vec: Uint8Array | null;
  createdAt: number;
}

/* ---------- Core Table 3: blockAttachments (8 columns) ---------- */

export type AttachmentKind = 'tool_output' | 'mcp_output' | 'web_search' | 'file' | 'surface';

export interface BlockAttachmentMeta {
  id: string;
  sessionId: string;
  blockId: string;
  kind: AttachmentKind;
  title: string;
  filePath: string;
  bytes: number;
  createdAt: number;
}

export interface ReadAttachmentResult {
  meta: BlockAttachmentMeta;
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

export interface BlockAttachmentSearchHit {
  attachmentId: string;
  sessionId: string;
  sessionTitle: string;
  blockId: string;
  kind: AttachmentKind;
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

/* ---------- Block Full Read & Timeline ---------- */

export type ReadBlockPart = 'all' | 'user' | 'assistant' | 'reasoning';

export interface ReadBlockFullResult {
  blockId: string;
  sessionId: string;
  sessionTitle: string;
  sourceDate: string;
  status: string;
  part: ReadBlockPart;
  userChars: number;
  assistantChars: number;
  reasoningChars: number;
  totalChars: number;
  shownStart: number;
  shownEnd: number;
  hasMore: boolean;
  nextOffset: number | null;
  prevBlockId: string | null;
  nextBlockId: string | null;
  prevPreview?: string;
  nextPreview?: string;
  attachments: Array<{
    attachmentId: string;
    kind: AttachmentKind;
    title: string;
    bytes: number;
    sourceDate: string;
  }>;
  text: string;
  verifiedFull?: boolean;
  matchQuery?: string;
  totalMatches?: number;
}

export interface TimelineBlockEntry {
  blockId: string;
  sessionId: string;
  sessionTitle: string;
  date: string;
  createdAt: number;
  status: string;
  qPreview: string;
  aPreview: string;
  attachments: InjectedAttachmentRef[];
}

/* ---------- Core Table 4: turnRecalls & Structured JSON Injection ---------- */

export type BlockTruncatedPart = false | 'q' | 'a' | 'qa';

export interface InjectedAttachmentRef {
  attachmentId: string;
  kind: AttachmentKind;
  title: string;
}

export interface InjectedMemoryBlock {
  blockId: string;
  date: string;
  status: string;
  q: string;
  a: string;
  truncated: BlockTruncatedPart;
  attachments: InjectedAttachmentRef[];
}

export interface TurnMemoryContextPayload {
  fetch: {
    truncatedBlock: 'memory_read_block(blockId)';
    attachment: 'memory_read_attachment(attachmentId)';
  };
  blocks: InjectedMemoryBlock[];
}

export interface TurnRecallRecord {
  userNodeId: string;
  sessionId: string;
  blockIds: string[];
  payload: TurnMemoryContextPayload;
}

/* ---------- Recall Diagnostics & UI Summary ---------- */

export type RecallChannel = 'trigger' | 'content' | 'entity' | 'timeline';

export interface RecallDebugHit {
  blockId: string;
  sessionId: string;
  channels: RecallChannel[];
  triggerScore?: number;
  contentScore?: number;
  rerankScore?: number;
  matchedEntity?: string;
  baseScore?: number;
  learnedScore?: number;
  utilityQ?: number;
  protoContrast?: number;
  features?: number[];
}

export type FeedbackLabel = 1 | -1 | 2;
export type FeedbackReason = '' | 'irrelevant' | 'outdated' | 'tool_rescue';

export interface RecallItem {
  blockId: string;
  sessionId: string;
  sessionTitle: string;
  nodeId: string | null;
  snippet: string;
  score: number;
  matchType: 'trigger' | 'fts' | 'vector' | 'hybrid' | 'entity' | 'timeline';
  sourceDate?: string;
  sourceCreatedAt?: number;
  reranked?: boolean;
  rerankScore?: number;
  supersededBy?: string | null;
  /** v2.1 continual learning UI metadata */
  baseScore?: number;
  learnedScore?: number;
  calibrated?: boolean;
  utilityQ?: number;
  wasMissed?: boolean;
  hasImage?: boolean;
  attachmentsCount?: number;
  feedback?: FeedbackLabel | null;
  feedbackReason?: FeedbackReason;
}

/* ---------- v2.1 Multimodal Inputs & Continual Learning ---------- */

export type EmbedInput = string | { text?: string; image?: string };
export type RerankQuery = string | { text?: string; image?: string };
export type RerankDoc = string | { text?: string; image?: string };

export interface MemoryFeedbackRecord {
  id: string;
  userNodeId: string;
  sessionId: string;
  blockId: string;
  queryText: string;
  qVec: Uint8Array | null;
  features: number[];
  baseScore: number;
  label: FeedbackLabel | null;
  reason: FeedbackReason;
  wasMissed: boolean;
  createdAt: number;
  labeledAt: number;
}

export interface RecallExposureSnapshot {
  blockId: string;
  sessionId: string;
  baseScore: number;
  features: number[];
  injected: boolean;
}

export interface ConfusionMatrixMetrics {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  tpr: number;
  fpr: number;
  precision: number;
  f15: number;
  mcc: number;
  auc: number;
  pairwiseAcc: number | null;
}

export type LearnerTier = 0 | 1 | 2;

export interface LearnerStatus {
  tier: LearnerTier;
  activeModel: 'baseline' | 'linear_bayes' | 'residual_mlp';
  alpha: number;
  gateThreshold: number;
  labeledCount: number;
  posCount: number;
  negCount: number;
  outdatedCount: number;
  toolRescueCount: number;
  totalExposures: number;
  toolRescueRate: number;
  lastTrainedAt: number;
  promoted: boolean;
  rejectReason?: string;
  baselineMetrics: ConfusionMatrixMetrics | null;
  learnedMetrics: ConfusionMatrixMetrics | null;
  nextTierThreshold: number;
}

export interface ChatNodeFileLike {
  name?: string;
  fileId?: string;
  purpose?: string;
  isImage?: boolean;
  image?: string;
  [k: string]: unknown;
}

/* ---------- Host Chat Tree & Events ---------- */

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
