/**
 * Multimodal + Cross-Encoder Reranker client (v2.1).
 *
 * Supports:
 *   - OpenAI / SiliconFlow / Jina / Cohere `/rerank` (`Qwen/Qwen3-VL-Reranker-8B`, `Qwen/Qwen3-Reranker-8B`, `BAAI/bge-reranker-v2-m3`);
 *   - Alibaba Cloud DashScope native `/api/v1/services/rerank/text-rerank/text-rerank` (`qwen3-vl-rerank`, `qwen3-rerank`);
 *   - Multimodal query/document payloads (`string | { text?: string; image?: string }`) on VL rerankers,
 *     gracefully extracting plain text on text-only rerankers;
 *   - Same-origin API Key auto-reuse with Embedding;
 *   - 12s timeout + fail-open degradation to RRF on error.
 */
import { getConfig, sameOriginUrl } from './host.js';
import { errorMessage, isAbortError } from './errors.js';
import { isLocalUrl, resolveEndpointUrl } from './utils.js';
import { isDashScopeNativeUrl } from './embeddings.js';
import type { RerankDoc, RerankQuery } from './types.js';

const DEFAULT_TIMEOUT_MS = 12_000;

export interface RerankConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
  keyReused?: boolean;
}

/** Detect whether the configured reranker model accepts visual/multimodal inputs. */
export function isMultimodalRerankModel(model?: string | null): boolean {
  const m = String(model ?? getConfig().rerankModel ?? '').trim();
  return /(?:qwen\d*[-_.]?vl[-_.]?rerank|multimodal[-_.]?rerank)/i.test(m);
}

/** 解析生效的 Reranker 配置（支持同源留空自动复用 Embedding Key） */
export function getRerankConfig(override?: Partial<RerankConfig>): RerankConfig {
  const cfg = getConfig();
  const baseUrl = String(override?.baseUrl ?? cfg.rerankBaseUrl ?? '').trim().replace(/\/+$/, '');
  const model = String(override?.model ?? cfg.rerankModel ?? '').trim();
  const explicitKey = String(override?.apiKey ?? cfg.rerankApiKey ?? '').trim();
  if (explicitKey) {
    return { baseUrl, apiKey: explicitKey, model, keyReused: false };
  }
  const embUrl = String(cfg.embeddingBaseUrl || '').trim().replace(/\/+$/, '');
  const embKey = String(cfg.embeddingApiKey || '').trim();
  if (embKey && sameOriginUrl(baseUrl, embUrl)) {
    return { baseUrl, apiKey: embKey, model, keyReused: true };
  }
  return { baseUrl, apiKey: '', model, keyReused: false };
}

export function rerankConfigured(override?: Partial<RerankConfig>): boolean {
  const c = getRerankConfig(override);
  if (!c.baseUrl || !c.model) return false;
  return !!c.apiKey || isLocalUrl(c.baseUrl);
}

export interface RerankResultItem {
  index: number;
  score: number;
}

function resolveDashScopeRerankUrl(baseUrl: string): string {
  const clean = baseUrl.replace(/\/+$/, '');
  if (/\/text-rerank$/i.test(clean)) return clean;
  if (/\/api\/v1$/i.test(clean)) return `${clean}/services/rerank/text-rerank/text-rerank`;
  return `${clean}/api/v1/services/rerank/text-rerank/text-rerank`;
}

function toWireQuery(query: RerankQuery, allowImage: boolean): string | Record<string, string> {
  if (typeof query === 'string') return String(query || '').slice(0, 2000);
  const text = typeof query?.text === 'string' && query.text.trim() ? query.text.slice(0, 2000) : '';
  const img = allowImage && typeof query?.image === 'string' ? query.image.trim() : '';
  const validImg = img && (/^data:image\//i.test(img) || /^https?:\/\//i.test(img)) ? img : '';
  if (validImg) {
    return text ? { text, image: validImg } : { image: validImg };
  }
  return text || ' ';
}

function toWireDoc(doc: RerankDoc, allowImage: boolean): string | Record<string, string> {
  if (typeof doc === 'string') return String(doc || '').slice(0, 3000);
  const text = typeof doc?.text === 'string' && doc.text.trim() ? doc.text.slice(0, 3000) : '';
  const img = allowImage && typeof doc?.image === 'string' ? doc.image.trim() : '';
  const validImg = img && (/^data:image\//i.test(img) || /^https?:\/\//i.test(img)) ? img : '';
  if (validImg) {
    return text ? { text, image: validImg } : { image: validImg };
  }
  return text || ' ';
}

async function callRerankRaw(
  query: RerankQuery,
  documents: RerankDoc[],
  opts?: { config?: Partial<RerankConfig>; topN?: number; timeoutMs?: number; signal?: AbortSignal },
): Promise<{ items: RerankResultItem[]; model: string; keyReused: boolean }> {
  const c = getRerankConfig(opts?.config);
  if (!rerankConfigured(c)) {
    throw Object.assign(new Error('未配置 Reranker 服务地址或模型名'), { status: 400, isUserError: true });
  }
  if (!documents.length) return { items: [], model: c.model, keyReused: !!c.keyReused };

  const ctl = new AbortController();
  const timeoutMs = opts?.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  const onAbort = () => ctl.abort();
  opts?.signal?.addEventListener('abort', onAbort, { once: true });
  if (opts?.signal?.aborted) ctl.abort();

  try {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (c.apiKey) headers.Authorization = `Bearer ${c.apiKey}`;
    const allowImage = isMultimodalRerankModel(c.model);
    const dashNative = isDashScopeNativeUrl(c.baseUrl);
    const wireQuery = toWireQuery(query, allowImage);
    const wireDocs = documents.map((d) => toWireDoc(d, allowImage));
    const topN = Math.min(documents.length, Math.max(1, opts?.topN || documents.length));

    const endpoint = dashNative
      ? resolveDashScopeRerankUrl(c.baseUrl)
      : resolveEndpointUrl(c.baseUrl, 'rerank', /\/reranks?$/i);

    const body = dashNative
      ? {
          model: c.model,
          input: { query: wireQuery, documents: wireDocs },
          parameters: { top_n: topN, return_documents: false },
        }
      : {
          model: c.model,
          query: wireQuery,
          documents: wireDocs,
          top_n: topN,
          return_documents: false,
        };

    const bodyText = JSON.stringify(body);
    const deadline = Date.now() + timeoutMs;

    let res: Response | null = null;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      res = await fetch(endpoint, {
        method: 'POST',
        signal: ctl.signal,
        headers,
        body: bodyText,
      });
      if (res.ok || attempt === 2) break;
      if (res.status !== 429 && res.status !== 502 && res.status !== 503 && res.status !== 504) break;
      const retryAfterSec = Number(res.headers.get('retry-after') || 0);
      const delayMs = Number.isFinite(retryAfterSec) && retryAfterSec > 0
        ? Math.min(2500, Math.round(retryAfterSec * 1000))
        : (attempt === 0 ? 450 : 1200);
      if (Date.now() + delayMs + 1500 >= deadline) break;
      await new Promise((r) => setTimeout(r, delayMs));
      if (ctl.signal.aborted) break;
    }
    if (!res || !res.ok) {
      const status = res?.status ?? 502;
      const raw = res ? await res.text().catch(() => '') : '';
      throw Object.assign(
        new Error(`Reranker 接口返回 ${status}${raw ? `：${raw.slice(0, 200)}` : ''}`),
        { status: status === 401 ? 401 : 400, isUserError: true },
      );
    }
    const json = (await res.json()) as {
      results?: Array<{ index?: number; relevance_score?: number; score?: number }>;
      data?: Array<{ index?: number; relevance_score?: number; score?: number }>;
      output?: { results?: Array<{ index?: number; relevance_score?: number; score?: number }> };
    };
    const list = Array.isArray(json?.results)
      ? json.results
      : (Array.isArray(json?.output?.results)
        ? json.output.results
        : (Array.isArray(json?.data) ? json.data : null));
    if (!list) {
      throw new Error('Reranker 响应缺少 results/data 列表');
    }
    const items: RerankResultItem[] = [];
    for (const r of list) {
      const idx = Number(r.index);
      const rawScore = r.relevance_score ?? r.score;
      const sc = Number(rawScore);
      if (!Number.isInteger(idx) || idx < 0 || idx >= documents.length || !Number.isFinite(sc)) continue;
      items.push({ index: idx, score: sc });
    }
    items.sort((a, b) => b.score - a.score);
    return { items, model: c.model, keyReused: !!c.keyReused };
  } catch (err) {
    if (isAbortError(err)) {
      if (opts?.signal?.aborted) {
        throw Object.assign(new Error('Reranker 请求已取消'), { status: 499, isUserError: true });
      }
      throw Object.assign(new Error('Reranker 请求超时'), { status: 504, isUserError: true });
    }
    if ((err as { isUserError?: boolean })?.isUserError) throw err;
    throw Object.assign(new Error(`连接 Reranker 失败：${errorMessage(err)}`), { status: 502, isUserError: true });
  } finally {
    clearTimeout(timer);
    opts?.signal?.removeEventListener('abort', onAbort);
  }
}

/**
 * 生产检索调用（fail-open）：超时或异常时打印精简告警并返回 null，调用方无缝回退 RRF。
 */
export async function rerankDocuments(
  query: RerankQuery,
  documents: RerankDoc[],
  opts?: { topN?: number; timeoutMs?: number; signal?: AbortSignal },
): Promise<RerankResultItem[] | null> {
  if (!rerankConfigured() || !documents.length) return null;
  try {
    const res = await callRerankRaw(query, documents, opts);
    return res.items.length ? res.items : null;
  } catch (err) {
    console.warn('[reranker] 精排降级回退 RRF：', errorMessage(err));
    return null;
  }
}

/** 供设置页「测试 Reranker」使用，返回耗时、模型、多模态能力与是否复用 Embedding Key */
export async function testRerankConnection(override?: Partial<RerankConfig>) {
  const t0 = Date.now();
  const res = await callRerankRaw(
    'SQLite FTS5 与向量混合检索',
    [
      'memory-manage 使用 SQLite FTS5 全文检索叠加对称 Int8 向量池与 RRF 融合排序。',
      '今天中午去公司楼下吃了一碗红烧牛肉面。',
    ],
    { config: override, topN: 2, timeoutMs: 12_000 },
  );
  const top = res.items[0];
  return {
    ok: true,
    model: res.model,
    multimodal: isMultimodalRerankModel(res.model),
    ms: Date.now() - t0,
    topIndex: top ? top.index : -1,
    topScore: top ? Number(top.score.toFixed(4)) : 0,
    keyReused: res.keyReused,
  };
}
