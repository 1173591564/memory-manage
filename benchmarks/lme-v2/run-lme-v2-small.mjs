#!/usr/bin/env node
/**
 * LongMemEval-V2 Benchmark Harness (`small` / `medium`) for `memory-manage (mvp-3)`.
 *
 * Uses `mvp-3` public APIs:
 *   - L2 episodic Blocks + L3 Git-style pruned/diff `accessibility_tree` archive & `detail_fts` (`ingest.mjs`)
 *   - Unified `orchestrateCrossSessionRecall` (`--mode auto | stage0 | agentic`) + optional `--reader-verify`
 *   - Official `DOMAIN_SYSTEM_PROMPTS`, `qa_eval_metrics` scorer, `LAFS` frontier (`scorer.mjs`) & 3-way RMB billing
 *
 * When `--domain all` is passed, runs `enterprise` and `web` in separate child processes so each
 * domain runs in an isolated heap, then merges metrics and computes official LAFS Gain.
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
    tier: 'small',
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
    if (a === '--tier') opts.tier = next();
    else if (a === '--domain') opts.domain = next();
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
  --tier small|medium              Benchmark tier (default: small)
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
  --reasoning-effort none|low|medium|high|adaptive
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

  if (!['small', 'medium'].includes(opts.tier)) {
    throw new Error(`Invalid --tier: ${opts.tier}`);
  }
  if (!['enterprise', 'web', 'all'].includes(opts.domain)) {
    throw new Error(`Invalid --domain: ${opts.domain}`);
  }
  if (!['auto', 'stage0', 'agentic'].includes(opts.mode)) {
    throw new Error(`Invalid --mode: ${opts.mode}`);
  }
  if (!opts.cacheRoot) {
    opts.cacheRoot = path.resolve(opts.dataRoot, `../lme-v2-${opts.tier}-cache`);
  }
  if (!opts.outputDir) {
    const tag = `${opts.tier}-${opts.mode}${opts.readerVerify ? '-verify' : ''}-${opts.includeImages ? 'all451' : 'text422'}`;
    opts.outputDir = path.resolve(opts.dataRoot, `runs/mvp3-baseline-${tag}`);
  }
  return opts;
}

function resolveRuntimeConfig() {
  // Load .env from cwd or chatbot workspace root if present
  loadEnvFile(path.resolve(process.cwd(), '.env'));
  loadEnvFile(path.resolve(__dirname, '../../../../.env'));
  const baseUrl = (process.env.DEEPSEEK_BASE_URL || process.env.OPENAI_BASE_URL || 'https://api.deepseek.com').replace(/\/+$/, '');
  // Fast/librarian model default must mirror the production host bridge
  // (lib/memory-bridge.ts): OpenCode -> deepseek-v4.1-flash, DeepSeek -> deepseek-flash.
  // Otherwise the engine falls back to gpt-4o-mini, which OpenCode Go does not host.
  const explicitFastModel = (process.env.AGENTIC_RECALL_MODEL || process.env.FAST_MODEL || '').trim();
  let hostDefaultFastModel = '';
  try {
    const host = new URL(baseUrl).hostname.toLowerCase();
    if (host === 'opencode.ai' || host.endsWith('.opencode.ai')) hostDefaultFastModel = 'deepseek-v4.1-flash';
    else if (host === 'api.deepseek.com' || host.endsWith('.deepseek.com')) hostDefaultFastModel = 'deepseek-flash';
  } catch { /* non-URL base: leave engine fallback */ }
  return {
    baseUrl,
    apiKey: process.env.DEEPSEEK_API_KEY || process.env.OPENAI_API_KEY || '',
    fastModel: explicitFastModel || hostDefaultFastModel,
    // Production parity (lib/memory-bridge.ts): the librarian/fast model must run
    // with thinking disabled, while the main Reader keeps --reasoning-effort high.
    disableThinking: true,
    embeddingBaseUrl: (process.env.EMBEDDING_BASE_URL || '').replace(/\/+$/, ''),
    embeddingApiKey: process.env.EMBEDDING_API_KEY || '',
    embeddingModel: process.env.EMBEDDING_MODEL || '',
    rerankBaseUrl: (process.env.RERANK_BASE_URL || '').replace(/\/+$/, ''),
    rerankApiKey: process.env.RERANK_API_KEY || '',
    rerankModel: process.env.RERANK_MODEL || '',
  };
}

function loadQuestionsAndHaystack(dataRoot, tier, domain, includeImages, limit, ids) {
  const qPath = path.join(dataRoot, 'questions.jsonl');
  const hPath = path.join(dataRoot, `haystacks/lme_v2_${tier}.json`);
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

  // Union of all trajectories in this domain+tier (on small, identical to the single shared 100-traj list;
  // on medium, each question enforces its own 500-traj allowedSessionIds subset at query time).
  const domainAll = allQuestions.filter((q) => q.domain === domain);
  const unionHaystackIds = [];
  const seen = new Set();
  for (const q of domainAll) {
    const arr = haystackMap[q.id] || [];
    for (const tid of arr) {
      if (tid && !seen.has(tid)) {
        seen.add(tid);
        unionHaystackIds.push(tid);
      }
    }
  }
  if (!unionHaystackIds.length) {
    throw new Error(`No haystack found for tier=${tier} domain=${domain}`);
  }
  return { questions: filtered, unionHaystackIds, haystackMap };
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
  const endpoint = /\/chat\/completions$/i.test(baseUrl)
    ? baseUrl
    : baseUrl.endsWith('/v1')
      ? `${baseUrl}/chat/completions`
      : `${baseUrl}/v1/chat/completions`;
  const body = { model, messages, max_tokens: maxTokens };
  if (typeof enableThinking === 'boolean') {
    body.enable_thinking = enableThinking;
  } else if (reasoningEffort && reasoningEffort !== 'none') {
    body.reasoning_effort = reasoningEffort;
  } else if (reasoningEffort === 'none' && /^deepseek/i.test(String(model || ''))) {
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
          // OpenCode Go/Zen 需要稳定的会话头做路由与 KV 缓存亲和
          ...(/(^|\.)opencode\.ai$/i.test(new URL(endpoint).hostname)
            ? { 'x-opencode-session': `ses_lme_v2_${process.pid}` }
            : {}),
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

  const effortForTurn = (round, isFinalSynthesis, toolCountSoFar) => {
    if (reasoningEffort !== 'adaptive') return reasoningEffort;
    if (!readerVerify) return 'medium';
    if (isFinalSynthesis) return 'high';
    if (round === 0) return 'medium';
    if (round === 1 && toolCountSoFar <= 2) return 'medium';
    return 'high';
  };

  const recoverIfEmpty = async (content, convMessages) => {
    if (content && content.trim()) return { content, usedFallback: false };
    const fbConv = [
      ...convMessages,
      {
        role: 'user',
        content:
          'Your previous reasoning exhausted the token budget without producing a final answer. ' +
          'Output ONLY your concise final answer inside \\boxed{} now.',
      },
    ];
    const fbRes = await callChatCompletion({
      baseUrl: readerBaseUrl,
      apiKey: readerApiKey,
      model: readerModel,
      messages: fbConv,
      maxTokens: 2048,
      reasoningEffort: 'low',
      enableThinking: readerEnableThinking,
      temperature: readerTemperature,
      topP: readerTopP,
      onRateLimit,
    });
    addUsage(fbRes.usage);
    return { content: fbRes.content, usedFallback: true };
  };

  if (!readerVerify) {
    const res = await callChatCompletion({
      baseUrl: readerBaseUrl,
      apiKey: readerApiKey,
      model: readerModel,
      messages,
      maxTokens,
      reasoningEffort: effortForTurn(0, false, 0),
      enableThinking: readerEnableThinking,
      temperature: readerTemperature,
      topP: readerTopP,
      onRateLimit,
    });
    addUsage(res.usage);
    const recovered = await recoverIfEmpty(res.content, messages);
    return {
      content: recovered.content,
      usage: accUsage,
      verifyCalls: [],
      verifyDurationSec: 0,
      stopLossTriggered: false,
      emptyFallbackUsed: recovered.usedFallback,
    };
  }

  const conv = [...messages];
  const verifyCalls = [];
  const maxToolCalls = 6;
  let totalToolCalls = 0;
  let verifyDurationSec = 0;
  let consecutiveZeroStrictSearches = 0;
  let totalDetailSearches = 0;
  let totalDetailReads = 0;
  let searchDisabled = false;

  for (let round = 0; round < verifyMaxRounds; round += 1) {
    const allowTools = totalToolCalls < maxToolCalls;
    const activeTools = allowTools
      ? (searchDisabled
          ? MEMORY_VERIFY_TOOLS.filter((t) => t.function.name !== 'memory_search_details')
          : MEMORY_VERIFY_TOOLS)
      : undefined;
    const t0 = performance.now();
    const res = await callChatCompletion({
      baseUrl: readerBaseUrl,
      apiKey: readerApiKey,
      model: readerModel,
      messages: conv,
      maxTokens,
      reasoningEffort: effortForTurn(round, false, totalToolCalls),
      enableThinking: readerEnableThinking,
      temperature: readerTemperature,
      topP: readerTopP,
      tools: activeTools,
      onRateLimit,
    });
    addUsage(res.usage);

    if (!res.toolCalls.length || !allowTools) {
      const recovered = await recoverIfEmpty(res.content, conv);
      return {
        content: recovered.content,
        usage: accUsage,
        verifyCalls,
        verifyDurationSec,
        stopLossTriggered: searchDisabled,
        emptyFallbackUsed: recovered.usedFallback,
      };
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
      } else if (fnName === 'memory_search_details' && searchDisabled) {
        toolOut = {
          ok: false,
          tool: fnName,
          text: '已触发连续 0 精确命中止损，memory_search_details 已禁用；请改用 memory_read_detail 直接核验最相关页面或直接给出最终 \\boxed{} 答案。',
        };
      } else {
        totalToolCalls += 1;
        toolOut = executeMemoryVerifyTool(fnName, rawArgs, verifyScope);
        if (fnName === 'memory_read_detail' || fnName === 'memory_read_block') {
          totalDetailReads += 1;
        }
        if (fnName === 'memory_search_details') {
          totalDetailSearches += 1;
          const strictCount = Number(toolOut.meta?.strictCount ?? 0);
          if (strictCount === 0) {
            consecutiveZeroStrictSearches += 1;
            if (consecutiveZeroStrictSearches >= 2 && !searchDisabled) {
              searchDisabled = true;
              toolOut = {
                ...toolOut,
                text: `${toolOut.text}\n[止损提示: 连续 2 次全库冷箱搜索精确全词命中均为 0，已禁用 memory_search_details；请勿继续盲搜，请直接用 memory_read_detail(detailId, match/offset) 核验最相关页面或直接给出最终 \\boxed{} 答案。]`,
              };
            }
          } else {
            consecutiveZeroStrictSearches = 0;
          }
          if (!searchDisabled && totalDetailSearches >= 3 && totalDetailReads === 0) {
            searchDisabled = true;
            toolOut = {
              ...toolOut,
              text: `${toolOut.text}\n[止损提示: 已连续调用 ${totalDetailSearches} 次全库搜索但尚未打开任何冷箱原文，已禁用 memory_search_details；请立即对上方已返回的候选 detailId 调用 memory_read_detail(detailId, match/offset) 核验并作答。]`,
            };
          }
        }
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
        strictCount: toolOut.meta?.strictCount ?? null,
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
    reasoningEffort: effortForTurn(verifyMaxRounds, true, totalToolCalls),
    enableThinking: readerEnableThinking,
    temperature: readerTemperature,
    topP: readerTopP,
    onRateLimit,
  });
  addUsage(finalRes.usage);
  const recovered = await recoverIfEmpty(finalRes.content, conv);
  return {
    content: recovered.content,
    usage: accUsage,
    verifyCalls,
    verifyDurationSec,
    stopLossTriggered: searchDisabled,
    emptyFallbackUsed: recovered.usedFallback,
  };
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

function sumUsageList(records, field) {
  return {
    prompt_tokens: records.reduce((s, r) => s + Number(r[field]?.prompt_tokens || 0), 0),
    prompt_cache_hit_tokens: records.reduce((s, r) => s + Number(r[field]?.prompt_cache_hit_tokens || 0), 0),
    prompt_cache_miss_tokens: records.reduce((s, r) => s + Number(r[field]?.prompt_cache_miss_tokens || 0), 0),
    completion_tokens: records.reduce((s, r) => s + Number(r[field]?.completion_tokens || 0), 0),
    reasoning_tokens: records.reduce((s, r) => s + Number(r[field]?.reasoning_tokens || 0), 0),
    total_tokens: records.reduce((s, r) => s + Number(r[field]?.total_tokens || 0), 0),
    turns: records.reduce((s, r) => s + Number(r[field]?.turns || 0), 0),
  };
}

function deepSeekCostRmb(u) {
  const hit = Number(u?.prompt_cache_hit_tokens || 0);
  const miss = Number(u?.prompt_cache_miss_tokens || Math.max(0, Number(u?.prompt_tokens || 0) - hit));
  const comp = Number(u?.completion_tokens || 0);
  return (hit / 1e6) * 0.02 + (miss / 1e6) * 1.0 + (comp / 1e6) * 4.0;
}

function buildCostSummary(records) {
  const readerTok = sumUsageList(records, 'usage');
  const libTok = sumUsageList(records, 'librarian_usage');
  const judgeTok = sumUsageList(records, 'judge_usage');
  const reader = deepSeekCostRmb(readerTok);
  const librarian = deepSeekCostRmb(libTok);
  const judge = deepSeekCostRmb(judgeTok);
  const total = reader + librarian + judge;
  return {
    tokens: readerTok,
    librarian_tokens: libTok,
    judge_tokens: judgeTok,
    cost_rmb: {
      pricing_basis: 'deepseek-flash-rmb',
      reader: Number(reader.toFixed(4)),
      librarian: Number(librarian.toFixed(4)),
      judge: Number(judge.toFixed(4)),
      total: Number(total.toFixed(4)),
      per_question: records.length ? Number((total / records.length).toFixed(5)) : 0,
    },
  };
}

function writeDomainSummary(domainOutDir, tier, domain, mode, records, manifest, indexStats) {
  const agg = aggregateMetrics(records);
  const qDurs = records.map((r) => Number(r.memory_query_duration_seconds || 0)).sort((a, b) => a - b);
  const vDurs = records.map((r) => Number(r.reader_verify_duration_seconds || 0)).sort((a, b) => a - b);
  const avgQuerySec = qDurs.length ? qDurs.reduce((a, b) => a + b, 0) / qDurs.length : 0;
  const avgVerifySec = vDurs.length ? vDurs.reduce((a, b) => a + b, 0) / vDurs.length : 0;
  agg.tier = tier;
  agg.domain = domain;
  agg.mode = mode;
  agg.memory_query = {
    avg_seconds: avgQuerySec,
    p50_seconds: percentile(qDurs, 0.5),
    p95_seconds: percentile(qDurs, 0.95),
    max_seconds: qDurs.length ? qDurs[qDurs.length - 1] : null,
    total_seconds: qDurs.reduce((a, b) => a + b, 0),
    avg_verify_seconds: avgVerifySec,
    avg_total_tool_seconds: avgQuerySec + avgVerifySec,
  };
  const costInfo = buildCostSummary(records);
  agg.tokens = costInfo.tokens;
  agg.librarian_tokens = costInfo.librarian_tokens;
  agg.judge_tokens = costInfo.judge_tokens;
  agg.cost_rmb = costInfo.cost_rmb;
  agg.recall_stats = {
    used_agentic_count: records.filter((r) => r.used_agentic).length,
    detail_search_count: records.filter((r) => (r.detail_searches || 0) > 0).length,
    total_detail_searches: records.reduce((s, r) => s + Number(r.detail_searches || 0), 0),
    detail_read_count: records.filter((r) => (r.detail_reads || 0) > 0).length,
    verify_question_count: records.filter((r) => (r.verify_call_count || 0) > 0).length,
    total_verify_calls: records.reduce((s, r) => s + Number(r.verify_call_count || 0), 0),
    stop_loss_count: records.filter((r) => r.stop_loss_triggered).length,
    empty_fallback_count: records.filter((r) => r.empty_fallback_used).length,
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
  // For third-party OpenAI-compatible endpoints (e.g. SiliconFlow Qwen), the
  // librarian cannot rely on gpt-4o-mini; reuse the reader model unless an
  // explicit fast model was configured for this benchmark run.
  if (!runtimeCfg.fastModel) runtimeCfg.fastModel = readerModel;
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
  const { questions, unionHaystackIds, haystackMap } = loadQuestionsAndHaystack(
    opts.dataRoot,
    opts.tier,
    domain,
    opts.includeImages,
    opts.limit,
    opts.ids,
  );
  if (!opts.dryRun && !opts.ingestOnly && questions.length === 0) {
    console.log(`[lme-v2][${opts.tier}][${domain}] No matching questions selected, skipping.`);
    return;
  }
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
          tier: opts.tier,
          domain,
          mode: opts.mode,
          questionsSelected: questions.length,
          ruleScored: questions.length - llmJudgeCount,
          llmJudged: llmJudgeCount,
          withImages: imgCount,
          byType,
          sharedHaystackTrajectories: unionHaystackIds.length,
          perQuestionHaystackSampleLen: questions.length ? (haystackMap[questions[0].id] || []).length : 0,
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
  const librarianUsageMap = new Map();
  const recordLibrarianUsage = (rec) => {
    if (!rec || rec.source !== 'recall' || !rec.sessionId || !rec.usage) return;
    const raw = rec.usage;
    const pt = Number(raw.prompt_tokens || 0);
    const hit = Number(raw.prompt_cache_hit_tokens ?? raw.prompt_tokens_details?.cached_tokens ?? 0);
    const miss = Number(raw.prompt_cache_miss_tokens ?? Math.max(0, pt - hit));
    const ct = Number(raw.completion_tokens || 0);
    const rt = Number(raw.completion_tokens_details?.reasoning_tokens || 0);
    const tt = Number(raw.total_tokens || (pt + ct));
    let acc = librarianUsageMap.get(rec.sessionId);
    if (!acc) {
      acc = {
        prompt_tokens: 0,
        prompt_cache_hit_tokens: 0,
        prompt_cache_miss_tokens: 0,
        completion_tokens: 0,
        reasoning_tokens: 0,
        total_tokens: 0,
        turns: 0,
      };
      librarianUsageMap.set(rec.sessionId, acc);
    }
    acc.prompt_tokens += pt;
    acc.prompt_cache_hit_tokens += hit;
    acc.prompt_cache_miss_tokens += miss;
    acc.completion_tokens += ct;
    acc.reasoning_tokens += rt;
    acc.total_tokens += tt;
    acc.turns += 1;
  };

  console.log(`[lme-v2][${opts.tier}][${domain}] Ensuring L2+L3 memory DB (${unionHaystackIds.length} trajectories)...`);
  const { mem, manifest, embedResult, rebuilt } = await ensureDomainMemory({
    domain,
    trajectoriesPath,
    haystackIds: unionHaystackIds,
    cacheDir: domainCacheDir,
    runtimeConfig: runtimeCfg,
    skipEmbed: opts.skipEmbed,
    forceRebuild: opts.forceRebuild,
    onUsage: recordLibrarianUsage,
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
      const allowedSessionIds = new Set(haystackMap[q.id] || unionHaystackIds);
      librarianUsageMap.delete(evalSessionId);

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
          const {
            content,
            usage,
            verifyCalls,
            verifyDurationSec,
            stopLossTriggered,
            emptyFallbackUsed,
          } = await runReaderWithOptionalVerify({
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
          const judgeUsage = {
            prompt_tokens: 0,
            prompt_cache_hit_tokens: 0,
            prompt_cache_miss_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            total_tokens: 0,
            turns: 0,
          };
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
                judgeUsage.prompt_tokens += Number(jr.usage?.prompt_tokens || 0);
                judgeUsage.prompt_cache_hit_tokens += Number(jr.usage?.prompt_cache_hit_tokens || 0);
                judgeUsage.prompt_cache_miss_tokens += Number(jr.usage?.prompt_cache_miss_tokens || 0);
                judgeUsage.completion_tokens += Number(jr.usage?.completion_tokens || 0);
                judgeUsage.reasoning_tokens += Number(jr.usage?.reasoning_tokens || 0);
                judgeUsage.total_tokens += Number(jr.usage?.total_tokens || 0);
                judgeUsage.turns += 1;
                if (jr.content && jr.content.trim()) return jr.content;
                await new Promise((r) => setTimeout(r, 600 * (attempt + 1)));
              }
              return '{"label": 0, "reason": "judge_empty_after_retry"}';
            },
          });
          return {
            content,
            usage,
            judgeUsage,
            verifyCalls,
            verifyDurationSec,
            stopLossTriggered,
            emptyFallbackUsed,
            scored,
          };
        });

        const librarianUsage = librarianUsageMap.get(evalSessionId) || {
          prompt_tokens: 0,
          prompt_cache_hit_tokens: 0,
          prompt_cache_miss_tokens: 0,
          completion_tokens: 0,
          reasoning_tokens: 0,
          total_tokens: 0,
          turns: 0,
        };
        librarianUsageMap.delete(evalSessionId);

        const record = {
          index: idx,
          tier: opts.tier,
          domain,
          environment: q.environment,
          question_id: q.id,
          question_type: q.question_type,
          category: CATEGORY_MAP[q.question_type],
          is_abstention_problem: evalName(q.eval_function) === 'llm_abstention_checker',
          eval_function: q.eval_function,
          question_image: q.image || null,
          haystack_size: allowedSessionIds.size,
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
          stop_loss_triggered: Boolean(qaOut.stopLossTriggered),
          empty_fallback_used: Boolean(qaOut.emptyFallbackUsed),
          answer_gold: q.answer,
          response_raw: qaOut.content,
          response_parsed_boxed: qaOut.scored.parsedBoxed,
          is_unknown: qaOut.scored.isUnknown,
          score: qaOut.scored.scoreBool ? 1.0 : 0.0,
          score_bool: qaOut.scored.scoreBool,
          judge_reason: qaOut.scored.judgeReason,
          usage: qaOut.usage,
          librarian_usage: librarianUsage,
          judge_usage: qaOut.judgeUsage,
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
  const agg = writeDomainSummary(domainOutDir, opts.tier, domain, opts.mode, completedRecords, manifest, indexStats);
  console.log(
    `[lme-v2][${opts.tier}][${domain}] DONE (${completedRecords.length}/${questions.length}): overall=${(agg.overall.overall_full_set * 100).toFixed(2)}% | non-abs=${(agg.overall.overall_non_abstention_only * 100).toFixed(2)}% | abs=${(agg.overall.overall_abstention_only * 100).toFixed(2)}% | avgQuery=${agg.memory_query.avg_seconds.toFixed(2)}s | avgVerify=${agg.memory_query.avg_verify_seconds.toFixed(2)}s | cost=RMB ${agg.cost_rmb.total.toFixed(2)} (R:${agg.cost_rmb.reader.toFixed(2)} L:${agg.cost_rmb.librarian.toFixed(2)} J:${agg.cost_rmb.judge.toFixed(2)})`,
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
  const vDurs = allRecords.map((r) => Number(r.reader_verify_duration_seconds || 0)).sort((a, b) => a - b);
  const avgLatency = Math.max(0.01, durs.reduce((a, b) => a + b, 0) / durs.length);
  const avgVerify = vDurs.reduce((a, b) => a + b, 0) / vDurs.length;
  const accPct = Number((combined.overall.overall_full_set * 100).toFixed(2));
  const lafsSummary = computeLafsSummary(opts.tier, [
    { name: `memory-manage mvp-3 (${opts.mode})`, acc: accPct, latency: Number(avgLatency.toFixed(2)) },
  ]);
  const lafsTotalSummary = computeLafsSummary(opts.tier, [
    { name: `memory-manage mvp-3 (${opts.mode}+verify)`, acc: accPct, latency: Number(Math.max(0.01, avgLatency + avgVerify).toFixed(2)) },
  ]);
  const costInfo = buildCostSummary(allRecords);
  combined.tier = opts.tier;
  combined.memory_query = {
    avg_seconds: avgLatency,
    p50_seconds: percentile(durs, 0.5),
    p95_seconds: percentile(durs, 0.95),
    avg_verify_seconds: avgVerify,
    avg_total_tool_seconds: avgLatency + avgVerify,
  };
  combined.tokens = costInfo.tokens;
  combined.librarian_tokens = costInfo.librarian_tokens;
  combined.judge_tokens = costInfo.judge_tokens;
  combined.cost_rmb = costInfo.cost_rmb;
  combined.lafs = lafsSummary;
  combined.lafs_including_verify = lafsTotalSummary;
  fs.writeFileSync(path.join(opts.outputDir, 'combined_metrics.json'), JSON.stringify(combined, null, 2));
  console.log(`\n=== COMBINED LME-V2-${opts.tier.toUpperCase()} SUMMARY ===`);
  console.log(
    `Overall: ${accPct}% (${allRecords.filter((r) => r.score_bool).length}/${allRecords.length}) | Macro-7: ${(combined.overall.macro_7cat * 100).toFixed(2)}% | Avg Query: ${avgLatency.toFixed(2)}s | Avg Verify: ${avgVerify.toFixed(2)}s`,
  );
  console.log(
    `Official LAFS (${opts.tier}): recall-only ref=${lafsSummary.reference_lafs.toFixed(2)} -> sub=${lafsSummary.submission_lafs.toFixed(2)} (gain=${lafsSummary.lafs_gain >= 0 ? '+' : ''}${lafsSummary.lafs_gain.toFixed(2)}) | incl-verify gain=${lafsTotalSummary.lafs_gain >= 0 ? '+' : ''}${lafsTotalSummary.lafs_gain.toFixed(2)}`,
  );
  console.log(
    `Exact Cost (DeepSeek RMB): total=¥${costInfo.cost_rmb.total.toFixed(2)} (¥${costInfo.cost_rmb.per_question.toFixed(4)}/q) | Reader=¥${costInfo.cost_rmb.reader.toFixed(2)} | Librarian=¥${costInfo.cost_rmb.librarian.toFixed(2)} | Judge=¥${costInfo.cost_rmb.judge.toFixed(2)}`,
  );
}

const rawArgv = process.argv.slice(2);
const opts = parseArgs(rawArgv);
if (opts.domain === 'all') {
  runAllDomains(opts, rawArgv);
} else {
  await runSingleDomain(opts);
}
