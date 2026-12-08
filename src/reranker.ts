/**
 * 可选 Cross-Encoder Reranker 客户端（Retrieval v2 · R2/R3）。
 *
 * 设计契约：
 *   - 零配置默认停用；配好后「侧栏搜索 + 跨会话 RAG」共用精排；
 *   - 标准 `/rerank` 接口（兼容硅基流动 BAAI/bge-reranker-v2-m3、Jina、Cohere、Xinference、vLLM）；
 *   - 同源密钥自动复用：当 `rerankBaseUrl` 与 `embeddingBaseUrl` 同 origin 且 `rerankApiKey` 留空时，
 *     自动复用 `embeddingApiKey`，免重复填写；
 *   - 8 秒超时 + 全异常降级（fail-open 返回 null），永不阻断搜索或聊天主链路。
 */
import { getConfig, sameOriginUrl } from './host.js';
import { errorMessage, isAbortError } from './errors.js';

const DEFAULT_TIMEOUT_MS = 12_000;

export interface RerankConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
  keyReused?: boolean;
}

function isLocalUrl(url: string): boolean {
  return /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\]|host\.docker\.internal)(:\d+)?(\/|$)/i.test(url);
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

function resolveRerankEndpoint(baseUrl: string): string {
  const clean = baseUrl.replace(/\/+$/, '');
  if (/\/reranks?$/i.test(clean)) return clean;
  return `${clean}/rerank`;
}

export interface RerankResultItem {
  index: number;
  score: number;
}

async function callRerankRaw(
  query: string,
  documents: string[],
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
    const body = {
      model: c.model,
      query: String(query || '').slice(0, 2000),
      documents: documents.map((d) => String(d || '').slice(0, 3000)),
      top_n: Math.min(documents.length, Math.max(1, opts?.topN || documents.length)),
      return_documents: false,
    };
    const endpoint = resolveRerankEndpoint(c.baseUrl);
    const bodyText = JSON.stringify(body);
    const deadline = Date.now() + timeoutMs;

    // 对免费档/网关偶发 429/502/503/504 在剩余超时预算内做最多 2 次退避重试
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
    };
    const list = Array.isArray(json?.results) ? json.results : (Array.isArray(json?.data) ? json.data : null);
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
  query: string,
  documents: string[],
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

/** 供设置页「测试 Reranker」使用，返回耗时、模型与是否复用 Embedding Key */
export async function testRerankConnection(override?: Partial<RerankConfig>) {
  const t0 = Date.now();
  const res = await callRerankRaw(
    'SQLite FTS5 与向量混合检索',
    [
      'Workbot 使用 SQLite FTS5 全文检索叠加对称 Int8 向量池与 RRF 融合排序。',
      '今天中午去公司楼下吃了一碗红烧牛肉面。',
    ],
    { config: override, topN: 2, timeoutMs: 12_000 },
  );
  const top = res.items[0];
  return {
    ok: true,
    model: res.model,
    ms: Date.now() - t0,
    topIndex: top ? top.index : -1,
    topScore: top ? Number(top.score.toFixed(4)) : 0,
    keyReused: res.keyReused,
  };
}
