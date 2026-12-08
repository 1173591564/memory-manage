#!/usr/bin/env node
/**
 * LongMemEval-V2 Small Minimal Baseline Harness for `memory-manage (mvp-3)`.
 *
 * Uses unmodified `mvp-3` APIs:
 *   - L2 episodic Blocks + L3 cold `accessibility_tree` snapshots (`ingest.mjs`)
 *   - Unified `orchestrateCrossSessionRecall` (`--mode auto | stage0 | agentic`)
 *   - Official `DOMAIN_SYSTEM_PROMPTS`, `qa_eval_metrics` scorer & `LAFS` frontier (`scorer.mjs`)
 *
 * When `--domain all` is passed, runs `enterprise` and `web` in separate child processes so each
 * domain owns a clean `vectorSlab` and hook lifecycle, then merges metrics and computes LAFS Gain.
 */
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import {
  MEMORY_VERIFY_TOOLS,
  executeMemoryVerifyTool,
  getSearchIndexStatus,
  orchestrateCrossSessionRecall,
  recallCrossSessionMemory,
} from '../../dist/index.js';
import { ensureDomainMemory } from './ingest.mjs';
import {
  CATEGORY_MAP,
  DOMAIN_SYSTEM_PROMPTS,
  LLM_EVAL_FUNCTIONS,
  aggregateMetrics,
  computeLafsSummary,
  evalName,
  scorePrediction,
} from './scorer.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function loadEnvFile(envPath) {
  if (!fs.existsSync(envPath)) return;
  for (const raw of fs.readFileSync(envPath, 'utf8').split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq <= 0) continue;
    const k = line.slice(0, eq).trim();
    let v = line.slice(eq + 1).trim();
    if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) {
      v = v.slice(1, -1);
    }
    if (!(k in process.env)) process.env[k] = v;
  }
}

function findDefaultDataRoot() {
  const candidates = [
    path.resolve(process.cwd(), 'data/benchmarks/longmemeval-v2'),
    path.resolve(__dirname, '../../../../data/benchmarks/longmemeval-v2'),
  ];
  for (const c of candidates) {
    if (fs.existsSync(path.join(c, 'questions.jsonl'))) return c;
  }
  return candidates[0];
}

function parseArgs(argv) {
  const opts = {
    domain: 'all',
    mode: 'auto',
    dataRoot: findDefaultDataRoot(),
    cacheRoot: null,
    outputDir: null,
    includeImages: false,
    limit: 0,
    ids: null,
    concurrency: 10,
    recallConcurrency: 6,
    readerModel: null,
    readerBaseUrl: null,
    readerApiKeyEnv: null,
    readerTemperature: null,
    readerTopP: null,
    readerEnableThinking: null,
    judgeModel: null,
    judgeBaseUrl: null,
    judgeApiKeyEnv: null,
    reasoningEffort: 'none',
    maxTokens: 16384,
    readerVerify: false,
    verifyMaxRounds: 3,
    ingestOnly: false,
    skipEmbed: false,
    forceRebuild: false,
    dryRun: false,
    resume: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${a}`);
      i += 1;
      return argv[i];
    };
    if (a === '--domain') opts.domain = next();
    else if (a === '--mode') opts.mode = next();
    else if (a === '--data-root') opts.dataRoot = path.resolve(next());
    else if (a === '--cache-root') opts.cacheRoot = path.resolve(next());
    else if (a === '--output-dir') opts.outputDir = path.resolve(next());
    else if (a === '--include-images') opts.includeImages = true;
    else if (a === '--text-only') opts.includeImages = false;
    else if (a === '--limit') opts.limit = Number.parseInt(next(), 10) || 0;
    else if (a === '--ids') opts.ids = new Set(next().split(',').map((s) => s.trim()).filter(Boolean));
    else if (a === '--concurrency') opts.concurrency = Math.max(1, Number.parseInt(next(), 10) || 1);
    else if (a === '--recall-concurrency') opts.recallConcurrency = Math.max(1, Number.parseInt(next(), 10) || 1);
    else if (a === '--reader-model') opts.readerModel = next();
    else if (a === '--reader-base-url') opts.readerBaseUrl = next();
    else if (a === '--reader-api-key-env') opts.readerApiKeyEnv = next();
    else if (a === '--reader-temperature') opts.readerTemperature = Number(next());
    else if (a === '--reader-top-p') opts.readerTopP = Number(next());
    else if (a === '--reader-enable-thinking') opts.readerEnableThinking = true;
    else if (a === '--reader-disable-thinking') opts.readerEnableThinking = false;
    else if (a === '--judge-model') opts.judgeModel = next();
    else if (a === '--judge-base-url') opts.judgeBaseUrl = next();
    else if (a === '--judge-api-key-env') opts.judgeApiKeyEnv = next();
    else if (a === '--reasoning-effort') opts.reasoningEffort = next();
    else if (a === '--max-tokens') opts.maxTokens = Number.parseInt(next(), 10) || 16384;
    else if (a === '--reader-verify') opts.readerVerify = true;
    else if (a === '--verify-max-rounds') opts.verifyMaxRounds = Math.max(1, Math.min(6, Number.parseInt(next(), 10) || 3));
    else if (a === '--ingest-only') opts.ingestOnly = true;
    else if (a === '--skip-embed') opts.skipEmbed = true;
    else if (a === '--force-rebuild') opts.forceRebuild = true;
    else if (a === '--dry-run') opts.dryRun = true;
    else if (a === '--resume') opts.resume = true;
    else if (a === '--help' || a === '-h') {
      console.log(`Usage: node run-lme-v2-small.mjs [options]
  --domain enterprise|web|all      Domain to evaluate (default: all)
  --mode auto|stage0|agentic       Recall operating mode (default: auto)
  --text-only | --include-images   422 text-only (default) or all 451 with screenshots
  --data-root <dir>                LongMemEval-V2 dataset directory
  --cache-root <dir>               Persistent memory DB cache root
  --output-dir <dir>               Output directory for per_question.jsonl & metrics
  --reader-model <name>            Reader LLM model (default: env LME_V2_READER_MODEL or deepseek-flash)
  --reader-base-url <url>          Optional separate Reader OpenAI-compatible base URL
  --reader-api-key-env <ENV>       Optional env var name holding Reader API key (never pass raw secrets)
  --reader-temperature <float>     Optional Reader temperature (auto 0.6 for Qwen models)
  --reader-top-p <float>           Optional Reader top_p (auto 0.95 for Qwen models)
  --reader-enable-thinking         Send enable_thinking=true (Qwen/SiliconFlow thinking mode)
  --reader-disable-thinking        Send enable_thinking=false
  --judge-model <name>             Judge LLM model (default: env LME_V2_JUDGE_MODEL or deepseek-flash)
  --judge-base-url <url>           Optional separate Judge OpenAI-compatible base URL
  --judge-api-key-env <ENV>        Optional env var name holding Judge API key
  --reasoning-effort none|low|medium|high
  --reader-verify                  Enable read-only verify escape-hatch tools for the reader model
  --verify-max-rounds <n>          Max reader verify tool rounds (default: 3)
  --concurrency <n>                Concurrent QA requests (default: 10)
  --recall-concurrency <n>         Concurrent recall requests (default: 6)
  --limit <n>                      Evaluate only first N questions per domain
  --ids <id1,id2,...>              Evaluate only specific question IDs
  --ingest-only                    Only build L2+L3 DB cache, skip QA
  --skip-embed                     Skip embedding backfill (FTS5-only)
  --force-rebuild                  Rebuild L2+L3 DB cache from scratch
  --resume                         Resume from existing per_question.jsonl
  --dry-run                        Verify data/config/plan with ZERO API calls`);
      process.exit(0);
    } else {
      throw new Error(`Unknown flag: ${a}`);
    }
  }

  if (!['enterprise', 'web', 'all'].includes(opts.domain)) {
    throw new Error(`Invalid --domain: ${opts.domain}`);
  }
  if (!['auto', 'stage0', 'agentic'].includes(opts.mode)) {
    throw new Error(`Invalid --mode: ${opts.mode}`);
  }
  if (!opts.cacheRoot) {
    opts.cacheRoot = path.resolve(opts.dataRoot, '../lme-v2-small-cache');
  }
  if (!opts.outputDir) {
    const tag = `${opts.mode}${opts.readerVerify ? '-verify' : ''}-${opts.includeImages ? 'all451' : 'text422'}`;
    opts.outputDir = path.resolve(opts.dataRoot, `runs/mvp3-baseline-${tag}`);
  }
  return opts;
}

function resolveRuntimeConfig() {
  // Load .env from cwd or chatbot workspace root if present
  loadEnvFile(path.resolve(process.cwd(), '.env'));
  loadEnvFile(path.resolve(__dirname, '../../../../.env'));
  return {
    baseUrl: (process.env.DEEPSEEK_BASE_URL || process.env.OPENAI_BASE_URL || 'https://api.deepseek.com').replace(/\/+$/, ''),
    apiKey: process.env.DEEPSEEK_API_KEY || process.env.OPENAI_API_KEY || '',
    embeddingBaseUrl: (process.env.EMBEDDING_BASE_URL || '').replace(/\/+$/, ''),
    embeddingApiKey: process.env.EMBEDDING_API_KEY || '',
    embeddingModel: process.env.EMBEDDING_MODEL || '',
    rerankBaseUrl: (process.env.RERANK_BASE_URL || '').replace(/\/+$/, ''),
    rerankApiKey: process.env.RERANK_API_KEY || '',
    rerankModel: process.env.RERANK_MODEL || '',
  };
}

function loadQuestionsAndHaystack(dataRoot, domain, includeImages, limit, ids) {
  const qPath = path.join(dataRoot, 'questions.jsonl');
  const hPath = path.join(dataRoot, 'haystacks/lme_v2_small.json');
  const allQuestions = fs
    .readFileSync(qPath, 'utf8')
    .trim()
    .split(/\r?\n/)
    .filter(Boolean)
    .map((l) => JSON.parse(l));
  const haystackMap = JSON.parse(fs.readFileSync(hPath, 'utf8'));

  let filtered = allQuestions.filter((q) => q.domain === domain);
  if (!includeImages) filtered = filtered.filter((q) => !q.image);
  if (ids) filtered = filtered.filter((q) => ids.has(q.id));
  if (limit > 0) filtered = filtered.slice(0, limit);

  // Small tier: all questions within a domain share one ordered 100-trajectory haystack
  const domainAll = allQuestions.filter((q) => q.domain === domain);
  const sharedHaystackIds = domainAll.length ? haystackMap[domainAll[0].id] : [];
  if (!sharedHaystackIds || !sharedHaystackIds.length) {
    throw new Error(`No haystack found for domain=${domain}`);
  }
  return { questions: filtered, sharedHaystackIds };
}

function imageToDataUrl(dataRoot, relImg) {
  const full = path.join(dataRoot, relImg);
  if (!fs.existsSync(full)) throw new Error(`Missing question screenshot: ${full}`);
  const ext = path.extname(full).toLowerCase();
  const mime = ext === '.jpg' || ext === '.jpeg' ? 'image/jpeg' : ext === '.webp' ? 'image/webp' : 'image/png';
  return `data:${mime};base64,${fs.readFileSync(full).toString('base64')}`;
}

async function callChatCompletion({
  baseUrl,
  apiKey,
  model,
  messages,
  maxTokens = 16384,
  reasoningEffort = 'none',
  enableThinking = null,
  temperature,
  topP,
  tools,
  timeoutMs = 360_000,
  onRateLimit,
}) {
  if (!apiKey) throw new Error('Missing API key (set DEEPSEEK_API_KEY, OPENAI_API_KEY, or --reader-api-key-env)');
  const endpoint = baseUrl.endsWith('/v1') ? `${baseUrl}/chat/completions` : `${baseUrl}/v1/chat/completions`;
  const body = { model, messages, max_tokens: maxTokens };
  if (typeof enableThinking === 'boolean') {
    body.enable_thinking = enableThinking;
  } else if (reasoningEffort && reasoningEffort !== 'none') {
    body.reasoning_effort = reasoningEffort;
  } else if (reasoningEffort === 'none') {
    body.thinking = { type: 'disabled' };
  }
  if (typeof temperature === 'number' && Number.isFinite(temperature)) body.temperature = temperature;
  if (typeof topP === 'number' && Number.isFinite(topP)) body.top_p = topP;
  if (Array.isArray(tools) && tools.length) {
    body.tools = tools;
    body.tool_choice = 'auto';
  }

  let lastErr = null;
  const maxAttempts = 6;
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    try {
      const resp = await fetch(endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (!resp.ok) {
        const txt = await resp.text().catch(() => '');
        const err = new Error(`HTTP ${resp.status}: ${txt.slice(0, 240)}`);
        if (resp.status === 429) {
          const ra = Number(resp.headers.get('retry-after'));
          if (Number.isFinite(ra) && ra > 0) err.retryAfterMs = Math.min(30_000, Math.round(ra * 1000));
          onRateLimit?.();
        }
        throw err;
      }
      const data = await resp.json();
      const msg = data?.choices?.[0]?.message || {};
      const content = typeof msg.content === 'string' ? msg.content.trim() : '';
      const reasoningContent = typeof msg.reasoning_content === 'string' ? msg.reasoning_content : undefined;
      const toolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
      const promptTokens = Number(data?.usage?.prompt_tokens || 0);
      const cacheHit = Number(
        data?.usage?.prompt_cache_hit_tokens
          ?? data?.usage?.prompt_tokens_details?.cached_tokens
          ?? 0,
      );
      const cacheMiss = Number(
        data?.usage?.prompt_cache_miss_tokens
          ?? Math.max(0, promptTokens - cacheHit),
      );
      const usage = {
        prompt_tokens: promptTokens,
        prompt_cache_hit_tokens: cacheHit,
        prompt_cache_miss_tokens: cacheMiss,
        completion_tokens: Number(data?.usage?.completion_tokens || 0),
        total_tokens: Number(data?.usage?.total_tokens || 0),
        reasoning_tokens: Number(data?.usage?.completion_tokens_details?.reasoning_tokens || 0),
      };
      return { content, reasoningContent, toolCalls, usage };
    } catch (err) {
      lastErr = err;
      const msg = String(err?.message || err).slice(0, 160);
      if (attempt < maxAttempts - 1) {
        const isRateLimit = /\b429\b/.test(msg);
        const delayMs = isRateLimit
          ? (err?.retryAfterMs || Math.min(20_000, 2500 * Math.pow(2, attempt)))
          : Math.min(12_000, 1000 * Math.pow(2, attempt));
        console.warn(`[lme-v2][retry] model=${model} attempt=${attempt + 1}/${maxAttempts - 1} wait=${delayMs}ms err=${msg}`);
        await new Promise((r) => setTimeout(r, delayMs));
      }
    }
  }
  throw lastErr;
}

const READER_VERIFY_SYSTEM_ADDENDUM =
  '\n\nYou have 4 read-only memory verification tools (`memory_search_details`, `memory_read_detail`, `memory_read_block`, `memory_list_session_blocks`) ' +
  'corresponding to the archived L3 cold snapshots and the `sessionId`, `blockId`, and `detailId` links shown in the Memory context. ' +
  'Strategy: (1) If a relevant `detailId` is already present in the Memory context, prefer calling `memory_read_detail(detailId, match="...")` (100% full-text scan) or `offset=0` (clean full page/diff) FIRST instead of issuing broad searches; ' +
  '(2) Call `memory_search_details(query)` with 2–4 concise entity keywords (never full sentences) when the Memory context is empty or missed the target page/dropdown/dialog — do NOT repeat more than 2 searches; if exact matches are 0 (`精确全词命中: 0 条`), inspect the closest page directly via `memory_read_detail` to verify or refute the premise; ' +
  '(3) When an evidence block is already marked complete (`完整呈现` / `已完整呈现`) and directly answers the question, answer immediately without extra tool calls. ' +
  'Never fabricate information; always put your final answer inside \\boxed{}.';

async function runReaderWithOptionalVerify({
  readerBaseUrl,
  readerApiKey,
  readerModel,
  readerTemperature,
  readerTopP,
  readerEnableThinking,
  messages,
  maxTokens,
  reasoningEffort,
  readerVerify,
  verifyMaxRounds,
  verifyScope,
  onRateLimit,
}) {
  const accUsage = {
    prompt_tokens: 0,
    prompt_cache_hit_tokens: 0,
    prompt_cache_miss_tokens: 0,
    completion_tokens: 0,
    total_tokens: 0,
    reasoning_tokens: 0,
  };
  const addUsage = (u) => {
    accUsage.prompt_tokens += Number(u?.prompt_tokens || 0);
    accUsage.prompt_cache_hit_tokens += Number(u?.prompt_cache_hit_tokens || 0);
    accUsage.prompt_cache_miss_tokens += Number(u?.prompt_cache_miss_tokens || 0);
    accUsage.completion_tokens += Number(u?.completion_tokens || 0);
    accUsage.total_tokens += Number(u?.total_tokens || 0);
    accUsage.reasoning_tokens += Number(u?.reasoning_tokens || 0);
  };

  if (!readerVerify) {
    const res = await callChatCompletion({
      baseUrl: readerBaseUrl,
      apiKey: readerApiKey,
      model: readerModel,
      messages,
      maxTokens,
      reasoningEffort,
      enableThinking: readerEnableThinking,
      temperature: readerTemperature,
      topP: readerTopP,
      onRateLimit,
    });
    addUsage(res.usage);
    return { content: res.content, usage: accUsage, verifyCalls: [], verifyDurationSec: 0 };
  }

  const conv = [...messages];
  const verifyCalls = [];
  const maxToolCalls = 6;
  let totalToolCalls = 0;
  let verifyDurationSec = 0;

  for (let round = 0; round < verifyMaxRounds; round += 1) {
    const allowTools = totalToolCalls < maxToolCalls;
    const t0 = performance.now();
    const res = await callChatCompletion({
      baseUrl: readerBaseUrl,
      apiKey: readerApiKey,
      model: readerModel,
      messages: conv,
      maxTokens,
      reasoningEffort,
      enableThinking: readerEnableThinking,
      temperature: readerTemperature,
      topP: readerTopP,
      tools: allowTools ? MEMORY_VERIFY_TOOLS : undefined,
      onRateLimit,
    });
    addUsage(res.usage);

    if (!res.toolCalls.length || !allowTools) {
      return { content: res.content, usage: accUsage, verifyCalls, verifyDurationSec };
    }

    const assistantMsg = {
      role: 'assistant',
      content: res.content || '',
      tool_calls: res.toolCalls,
    };
    if (res.reasoningContent !== undefined) {
      assistantMsg.reasoning_content = res.reasoningContent;
    }
    conv.push(assistantMsg);

    for (const tc of res.toolCalls) {
      const fnName = tc?.function?.name || '';
      const rawArgs = tc?.function?.arguments || '{}';
      let parsedSummary = {};
      try {
        const obj = typeof rawArgs === 'string' ? JSON.parse(rawArgs) : rawArgs;
        if (obj && typeof obj === 'object') parsedSummary = obj;
      } catch { /* ignore */ }

      let toolOut;
      if (totalToolCalls >= maxToolCalls) {
        toolOut = { ok: false, tool: fnName, text: '已达到单题核验调用上限，请基于已有核验证据给出最终 \\boxed{} 答案。' };
      } else {
        totalToolCalls += 1;
        toolOut = executeMemoryVerifyTool(fnName, rawArgs, verifyScope);
      }
      verifyCalls.push({
        round: round + 1,
        name: fnName,
        tool: fnName,
        args: parsedSummary,
        targetId: parsedSummary.detailId || parsedSummary.blockId || parsedSummary.sessionId || '',
        query: parsedSummary.query || '',
        match: parsedSummary.match || '',
        offset: parsedSummary.offset ?? null,
        ok: Boolean(toolOut.ok),
        totalMatches: toolOut.meta?.totalMatches ?? toolOut.meta?.count ?? null,
      });
      conv.push({
        role: 'tool',
        tool_call_id: tc.id,
        content: toolOut.text,
      });
    }
    verifyDurationSec += (performance.now() - t0) / 1000;
    if (totalToolCalls >= maxToolCalls) break;
  }

  // Final synthesis turn without tools after exhausting verifyMaxRounds
  conv.push({
    role: 'user',
    content:
      'Verification tool budget is now exhausted and tools are disabled. Do NOT emit any tool call or DSML markup. ' +
      'Synthesize all evidence already gathered above and output your final answer inside \\boxed{}.',
  });
  const finalRes = await callChatCompletion({
    baseUrl: readerBaseUrl,
    apiKey: readerApiKey,
    model: readerModel,
    messages: conv,
    maxTokens,
    reasoningEffort,
    enableThinking: readerEnableThinking,
    temperature: readerTemperature,
    topP: readerTopP,
    onRateLimit,
  });
  addUsage(finalRes.usage);
  return { content: finalRes.content, usage: accUsage, verifyCalls, verifyDurationSec };
}

function createSemaphore(initialLimit) {
  let currentLimit = Math.max(1, initialLimit);
  let active = 0;
  let cooldownUntil = 0;
  let lastThrottleAt = 0;
  let pumpTimer = null;
  const queue = [];

  const pump = () => {
    const now = Date.now();
    if (now < cooldownUntil) {
      if (!pumpTimer && queue.length) {
        pumpTimer = setTimeout(() => {
          pumpTimer = null;
          pump();
        }, Math.max(50, cooldownUntil - now));
      }
      return;
    }
    while (active < currentLimit && queue.length) {
      active += 1;
      const resolve = queue.shift();
      resolve();
    }
  };

  const sem = async (fn) => {
    const waitMs = cooldownUntil - Date.now();
    if (active >= currentLimit || waitMs > 0) {
      await new Promise((res) => {
        queue.push(res);
        pump();
      });
    } else {
      active += 1;
    }
    try {
      return await fn();
    } finally {
      active -= 1;
      pump();
    }
  };

  sem.onRateLimit = () => {
    const now = Date.now();
    if (now - lastThrottleAt < 4000) return;
    lastThrottleAt = now;
    const prev = currentLimit;
    currentLimit = Math.max(6, Math.floor(currentLimit * 0.7));
    cooldownUntil = Math.max(cooldownUntil, now + 3000);
    console.warn(`[lme-v2][throttle] HTTP 429 -> concurrency ${prev} -> ${currentLimit} (cooldown 3s)`);
  };

  return sem;
}

function percentile(sorted, p) {
  if (!sorted.length) return null;
  const idx = Math.min(sorted.length - 1, Math.floor(p * sorted.length));
  return sorted[idx];
}

function writeDomainSummary(domainOutDir, domain, mode, records, manifest, indexStats) {
  const agg = aggregateMetrics(records);
  const qDurs = records.map((r) => Number(r.memory_query_duration_seconds || 0)).sort((a, b) => a - b);
  const avgQuerySec = qDurs.length ? qDurs.reduce((a, b) => a + b, 0) / qDurs.length : 0;
  agg.domain = domain;
  agg.mode = mode;
  agg.memory_query = {
    avg_seconds: avgQuerySec,
    p50_seconds: percentile(qDurs, 0.5),
    p95_seconds: percentile(qDurs, 0.95),
    max_seconds: qDurs.length ? qDurs[qDurs.length - 1] : null,
    total_seconds: qDurs.reduce((a, b) => a + b, 0),
  };
  agg.tokens = {
    prompt_tokens: records.reduce((s, r) => s + Number(r.usage?.prompt_tokens || 0), 0),
    prompt_cache_hit_tokens: records.reduce((s, r) => s + Number(r.usage?.prompt_cache_hit_tokens || 0), 0),
    prompt_cache_miss_tokens: records.reduce((s, r) => s + Number(r.usage?.prompt_cache_miss_tokens || 0), 0),
    completion_tokens: records.reduce((s, r) => s + Number(r.usage?.completion_tokens || 0), 0),
    reasoning_tokens: records.reduce((s, r) => s + Number(r.usage?.reasoning_tokens || 0), 0),
    total_tokens: records.reduce((s, r) => s + Number(r.usage?.total_tokens || 0), 0),
  };
  agg.recall_stats = {
    used_agentic_count: records.filter((r) => r.used_agentic).length,
    detail_search_count: records.filter((r) => (r.detail_searches || 0) > 0).length,
    total_detail_searches: records.reduce((s, r) => s + Number(r.detail_searches || 0), 0),
    detail_read_count: records.filter((r) => (r.detail_reads || 0) > 0).length,
    verify_question_count: records.filter((r) => (r.verify_call_count || 0) > 0).length,
    total_verify_calls: records.reduce((s, r) => s + Number(r.verify_call_count || 0), 0),
    empty_recall_count: records.filter((r) => !r.memory_context_chars).length,
    avg_memory_chars: records.length
      ? Math.round(records.reduce((s, r) => s + Number(r.memory_context_chars || 0), 0) / records.length)
      : 0,
  };
  agg.ingest_manifest = manifest;
  agg.index_stats = indexStats;
  agg.completed_at_utc = new Date().toISOString();
  fs.writeFileSync(path.join(domainOutDir, 'aggregated_metrics.json'), JSON.stringify(agg, null, 2));
  return agg;
}

async function runSingleDomain(opts) {
  const { domain } = opts;
  const runtimeCfg = resolveRuntimeConfig();
  const readerModel = opts.readerModel || process.env.LME_V2_READER_MODEL || 'deepseek-flash';
  const isQwenReader = /qwen/i.test(readerModel);
  const readerBaseUrl = (
    opts.readerBaseUrl
    || process.env.LME_V2_READER_BASE_URL
    || process.env.READER_BASE_URL
    || runtimeCfg.baseUrl
  ).replace(/\/+$/, '');
  const readerApiKey = (
    (opts.readerApiKeyEnv ? process.env[opts.readerApiKeyEnv] : '')
    || process.env.LME_V2_READER_API_KEY
    || process.env.READER_API_KEY
    || runtimeCfg.apiKey
  );
  const readerTemperature = typeof opts.readerTemperature === 'number' && Number.isFinite(opts.readerTemperature)
    ? opts.readerTemperature
    : (isQwenReader ? 0.6 : undefined);
  const readerTopP = typeof opts.readerTopP === 'number' && Number.isFinite(opts.readerTopP)
    ? opts.readerTopP
    : (isQwenReader ? 0.95 : undefined);
  const readerEnableThinking = typeof opts.readerEnableThinking === 'boolean'
    ? opts.readerEnableThinking
    : (isQwenReader ? true : null);

  const judgeModel = opts.judgeModel || process.env.LME_V2_JUDGE_MODEL || 'deepseek-flash';
  const judgeBaseUrl = (opts.judgeBaseUrl || process.env.LME_V2_JUDGE_BASE_URL || runtimeCfg.baseUrl).replace(/\/+$/, '');
  const judgeApiKey = (
    (opts.judgeApiKeyEnv ? process.env[opts.judgeApiKeyEnv] : '')
    || process.env.LME_V2_JUDGE_API_KEY
    || runtimeCfg.apiKey
  );
  const { questions, sharedHaystackIds } = loadQuestionsAndHaystack(
    opts.dataRoot,
    domain,
    opts.includeImages,
    opts.limit,
    opts.ids,
  );
  const domainCacheDir = path.join(opts.cacheRoot, domain);
  const domainOutDir = path.join(opts.outputDir, domain);
  const trajectoriesPath = path.join(opts.dataRoot, 'trajectories.jsonl');

  if (opts.dryRun) {
    const byType = {};
    let llmJudgeCount = 0;
    let imgCount = 0;
    for (const q of questions) {
      byType[q.question_type] = (byType[q.question_type] || 0) + 1;
      if (LLM_EVAL_FUNCTIONS.has(evalName(q.eval_function))) llmJudgeCount += 1;
      if (q.image) imgCount += 1;
    }
    console.log(
      JSON.stringify(
        {
          dryRun: true,
          domain,
          mode: opts.mode,
          questionsSelected: questions.length,
          ruleScored: questions.length - llmJudgeCount,
          llmJudged: llmJudgeCount,
          withImages: imgCount,
          byType,
          sharedHaystackTrajectories: sharedHaystackIds.length,
          trajectoriesFileExists: fs.existsSync(trajectoriesPath),
          cacheDir: domainCacheDir,
          cacheAlreadyBuilt: fs.existsSync(path.join(domainCacheDir, 'manifest.json')),
          outputDir: domainOutDir,
          readerModel,
          readerBaseUrl,
          readerApiKeyPresent: Boolean(readerApiKey),
          readerEnableThinking,
          readerTemperature: readerTemperature ?? null,
          readerTopP: readerTopP ?? null,
          judgeModel,
          judgeBaseUrl,
          reasoningEffort: opts.reasoningEffort,
          readerVerify: opts.readerVerify,
          verifyMaxRounds: opts.verifyMaxRounds,
          embeddingConfigured: Boolean(runtimeCfg.embeddingBaseUrl && runtimeCfg.embeddingModel),
          rerankConfigured: Boolean(runtimeCfg.rerankBaseUrl && runtimeCfg.rerankModel),
          apiKeyPresent: Boolean(runtimeCfg.apiKey),
        },
        null,
        2,
      ),
    );
    return;
  }

  fs.mkdirSync(domainOutDir, { recursive: true });
  console.log(`[lme-v2][${domain}] Ensuring L2+L3 memory DB (${sharedHaystackIds.length} trajectories)...`);
  const { mem, manifest, embedResult, rebuilt } = await ensureDomainMemory({
    domain,
    trajectoriesPath,
    haystackIds: sharedHaystackIds,
    cacheDir: domainCacheDir,
    runtimeConfig: runtimeCfg,
    skipEmbed: opts.skipEmbed,
    forceRebuild: opts.forceRebuild,
  });
  const indexStats = getSearchIndexStatus();
  console.log(
    `[lme-v2][${domain}] Memory ready (rebuilt=${rebuilt}): episodes=${manifest.totalEpisodes}, details=${manifest.totalDetails}, chunks=${indexStats.totalChunks}, vectorized=${indexStats.vectorizedChunks}, pendingVec=${indexStats.pendingVectors}, newlyEmbedded=${embedResult.embedded}`,
  );

  if (opts.ingestOnly) {
    mem.close();
    return;
  }

  const perQPath = path.join(domainOutDir, 'per_question.jsonl');
  const existingMap = new Map();
  if (opts.resume && fs.existsSync(perQPath)) {
    for (const line of fs.readFileSync(perQPath, 'utf8').split(/\r?\n/)) {
      if (!line.trim()) continue;
      try {
        const rec = JSON.parse(line);
        if (rec.question_id) existingMap.set(rec.question_id, rec);
      } catch {
        // ignore partial tail
      }
    }
    console.log(`[lme-v2][${domain}] Resuming: ${existingMap.size} already completed.`);
  } else if (fs.existsSync(perQPath)) {
    fs.unlinkSync(perQPath);
  }

  const recallSem = createSemaphore(opts.recallConcurrency);
  const qaSem = createSemaphore(opts.concurrency);
  const allowedSessionIds = new Set(sharedHaystackIds);
  const systemPrompt = opts.readerVerify
    ? `${DOMAIN_SYSTEM_PROMPTS[domain]}${READER_VERIFY_SYSTEM_ADDENDUM}`
    : DOMAIN_SYSTEM_PROMPTS[domain];

  const records = new Array(questions.length);
  const failedIds = [];
  const logStep = questions.length > 50 ? 10 : 2;
  let doneCount = 0;

  await Promise.all(
    questions.map(async (q, idx) => {
      if (existingMap.has(q.id)) {
        records[idx] = existingMap.get(q.id);
        doneCount += 1;
        return;
      }

      const evalSessionId = `__lme_v2_eval_${q.id}__`;

      try {
        // 1. Recall from mvp-3 memory engine
        const recallRes = await recallSem(async () => {
          const t0 = performance.now();
          if (opts.mode === 'stage0') {
            const s0 = await recallCrossSessionMemory({
              query: q.question,
              excludeSessionId: evalSessionId,
              allowedSessionIds,
              exposeEscapeHatch: opts.readerVerify,
            });
            return {
              r: {
                recallBlock: s0.promptBlock || '',
                recallItems: s0.items || [],
                recallTrace: [],
                usedAgentic: false,
              },
              durationSec: (performance.now() - t0) / 1000,
            };
          }
          const r = await orchestrateCrossSessionRecall({
            query: q.question,
            sessionId: evalSessionId,
            recall: true,
            allowedSessionIds,
            forceAgentic: opts.mode === 'agentic',
            exposeEscapeHatch: opts.readerVerify,
          });
          return { r, durationSec: (performance.now() - t0) / 1000 };
        });

        const memText = recallRes.r.recallBlock || '';
        const traceSteps = (recallRes.r.recallTrace || []).map((t) => ({
          round: t.round,
          tool: t.tool,
          hits: t.hitCount ?? 0,
        }));
        const detailReads = traceSteps.filter((t) => t.tool === 'read_detail').length;
        const detailSearches = traceSteps.filter((t) => t.tool === 'search_details').length;

        // 2. Build official reader messages
        const userParts = [
          { type: 'text', text: `### Memory context:\n${memText || '(empty)'}` },
          { type: 'text', text: `\n\n### Question to answer:\n${q.question}` },
        ];
        if (q.image && opts.includeImages) {
          userParts.push({ type: 'image_url', image_url: { url: imageToDataUrl(opts.dataRoot, q.image) } });
        }
        const messages = [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: q.image && opts.includeImages ? userParts : userParts.map((p) => p.text).join('') },
        ];

        // 3. Reader LLM (+ optional read-only verify loop) & Official Scorer
        const qaOut = await qaSem(async () => {
          const { content, usage, verifyCalls, verifyDurationSec } = await runReaderWithOptionalVerify({
            readerBaseUrl,
            readerApiKey,
            readerModel,
            readerTemperature,
            readerTopP,
            readerEnableThinking,
            messages,
            maxTokens: opts.maxTokens,
            reasoningEffort: opts.reasoningEffort,
            readerVerify: opts.readerVerify,
            verifyMaxRounds: opts.verifyMaxRounds,
            verifyScope: { excludeSessionId: evalSessionId, allowedSessionIds },
            onRateLimit: () => qaSem.onRateLimit(),
          });
          const scored = await scorePrediction({
            evalFunction: q.eval_function,
            questionText: q.question,
            answerGold: q.answer,
            responseRaw: content,
            callJudge: async (judgeMessages) => {
              for (let attempt = 0; attempt < 3; attempt += 1) {
                const jr = await callChatCompletion({
                  baseUrl: judgeBaseUrl,
                  apiKey: judgeApiKey,
                  model: judgeModel,
                  messages: judgeMessages,
                  maxTokens: 1024,
                  reasoningEffort: 'none',
                  temperature: 0,
                  onRateLimit: () => qaSem.onRateLimit(),
                });
                if (jr.content && jr.content.trim()) return jr.content;
                await new Promise((r) => setTimeout(r, 600 * (attempt + 1)));
              }
              return '{"label": 0, "reason": "judge_empty_after_retry"}';
            },
          });
          return { content, usage, verifyCalls, verifyDurationSec, scored };
        });

        const record = {
          index: idx,
          domain,
          environment: q.environment,
          question_id: q.id,
          question_type: q.question_type,
          category: CATEGORY_MAP[q.question_type],
          is_abstention_problem: evalName(q.eval_function) === 'llm_abstention_checker',
          eval_function: q.eval_function,
          question_image: q.image || null,
          used_agentic: Boolean(recallRes.r.usedAgentic),
          detail_searches: detailSearches,
          detail_reads: detailReads,
          recall_trace: traceSteps,
          recall_items: (recallRes.r.recallItems || []).length,
          memory_context_chars: memText.length,
          memory_query_duration_seconds: recallRes.durationSec,
          verify_calls: qaOut.verifyCalls,
          verify_call_count: qaOut.verifyCalls.length,
          reader_verify_duration_seconds: qaOut.verifyDurationSec,
          answer_gold: q.answer,
          response_raw: qaOut.content,
          response_parsed_boxed: qaOut.scored.parsedBoxed,
          is_unknown: qaOut.scored.isUnknown,
          score: qaOut.scored.scoreBool ? 1.0 : 0.0,
          score_bool: qaOut.scored.scoreBool,
          judge_reason: qaOut.scored.judgeReason,
          usage: qaOut.usage,
        };
        records[idx] = record;
        fs.appendFileSync(perQPath, `${JSON.stringify(record)}\n`);
        doneCount += 1;
        if (doneCount % logStep === 0 || doneCount === questions.length) {
          const curOk = records.filter((r) => r?.score_bool).length;
          console.log(
            `[lme-v2][${domain}] ${doneCount}/${questions.length} done | acc=${((curOk / doneCount) * 100).toFixed(1)}% | last=${q.id}(${record.score_bool ? 'OK' : record.is_unknown ? 'UNK' : 'X'})`,
          );
        }
      } catch (err) {
        failedIds.push(q.id);
        console.error(`[lme-v2][${domain}][ERROR] q=${q.id}: ${String(err?.message || err).slice(0, 220)}`);
      }
    }),
  );

  const completedRecords = records.filter(Boolean);
  const agg = writeDomainSummary(domainOutDir, domain, opts.mode, completedRecords, manifest, indexStats);
  console.log(
    `[lme-v2][${domain}] DONE (${completedRecords.length}/${questions.length}): overall=${(agg.overall.overall_full_set * 100).toFixed(2)}% | non-abs=${(agg.overall.overall_non_abstention_only * 100).toFixed(2)}% | abs=${(agg.overall.overall_abstention_only * 100).toFixed(2)}% | avgQuery=${agg.memory_query.avg_seconds.toFixed(2)}s`,
  );
  mem.close();
  if (failedIds.length > 0) {
    console.error(
      `[lme-v2][${domain}] WARNING: ${failedIds.length} question(s) failed and were omitted from per_question.jsonl (re-run with --resume to retry): ${failedIds.join(',')}`,
    );
    process.exit(2);
  }
}

function runAllDomains(opts, rawArgv) {
  const domains = ['enterprise', 'web'];
  const cleanArgs = [];
  for (let i = 0; i < rawArgv.length; i += 1) {
    if (rawArgv[i] === '--domain') {
      i += 1;
      continue;
    }
    cleanArgs.push(rawArgv[i]);
  }
  for (const dom of domains) {
    const res = spawnSync(process.execPath, [__filename, '--domain', dom, ...cleanArgs], {
      stdio: 'inherit',
    });
    if (res.status !== 0) process.exit(res.status || 1);
  }
  if (opts.dryRun || opts.ingestOnly) return;

  // Merge per_question.jsonl from both domains and compute official combined metrics + LAFS
  const allRecords = [];
  for (const dom of domains) {
    const p = path.join(opts.outputDir, dom, 'per_question.jsonl');
    if (!fs.existsSync(p)) continue;
    for (const line of fs.readFileSync(p, 'utf8').split(/\r?\n/)) {
      if (line.trim()) allRecords.push(JSON.parse(line));
    }
  }
  if (!allRecords.length) return;
  const combined = aggregateMetrics(allRecords);
  const durs = allRecords.map((r) => Number(r.memory_query_duration_seconds || 0)).sort((a, b) => a - b);
  const avgLatency = Math.max(0.01, durs.reduce((a, b) => a + b, 0) / durs.length);
  const accPct = Number((combined.overall.overall_full_set * 100).toFixed(2));
  const lafsSummary = computeLafsSummary('small', [
    { name: `memory-manage mvp-3 (${opts.mode})`, acc: accPct, latency: Number(avgLatency.toFixed(2)) },
  ]);
  combined.memory_query = {
    avg_seconds: avgLatency,
    p50_seconds: percentile(durs, 0.5),
    p95_seconds: percentile(durs, 0.95),
  };
  combined.tokens = {
    prompt_tokens: allRecords.reduce((s, r) => s + Number(r.usage?.prompt_tokens || 0), 0),
    prompt_cache_hit_tokens: allRecords.reduce((s, r) => s + Number(r.usage?.prompt_cache_hit_tokens || 0), 0),
    prompt_cache_miss_tokens: allRecords.reduce((s, r) => s + Number(r.usage?.prompt_cache_miss_tokens || 0), 0),
    completion_tokens: allRecords.reduce((s, r) => s + Number(r.usage?.completion_tokens || 0), 0),
    reasoning_tokens: allRecords.reduce((s, r) => s + Number(r.usage?.reasoning_tokens || 0), 0),
    total_tokens: allRecords.reduce((s, r) => s + Number(r.usage?.total_tokens || 0), 0),
  };
  combined.lafs = lafsSummary;
  fs.writeFileSync(path.join(opts.outputDir, 'combined_metrics.json'), JSON.stringify(combined, null, 2));
  console.log('\n=== COMBINED LME-V2-SMALL SUMMARY ===');
  console.log(
    `Overall: ${accPct}% (${allRecords.filter((r) => r.score_bool).length}/${allRecords.length}) | Macro-7: ${(combined.overall.macro_7cat * 100).toFixed(2)}% | Avg Query Latency: ${avgLatency.toFixed(2)}s`,
  );
  console.log(
    `Official LAFS: ref=${lafsSummary.reference_lafs.toFixed(2)} -> sub=${lafsSummary.submission_lafs.toFixed(2)} (gain=${lafsSummary.lafs_gain >= 0 ? '+' : ''}${lafsSummary.lafs_gain.toFixed(2)})`,
  );
}

const rawArgv = process.argv.slice(2);
const opts = parseArgs(rawArgv);
if (opts.domain === 'all') {
  runAllDomains(opts, rawArgv);
} else {
  await runSingleDomain(opts);
}
