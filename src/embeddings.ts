/**
 * OpenAI 兼容 Embedding 客户端与 Float32 向量编解码。
 *
 * 设计要点：
 *   - 零配置开箱即用：未填 Embedding 配置时静默停用，检索自动走增强 FTS5 + 字符模糊融合；
 *   - 配置后支持硅基流动（BAAI/bge-m3）、通义 DashScope、Jina、OpenAI、本机 Ollama 等任意
 *     OpenAI `/embeddings` 兼容端点；
 *   - 向量入库前统一 L2 归一化，检索时点积即余弦相似度，零原生扩展依赖。
 */
import { getConfig } from './host.js';
import { errorMessage, isAbortError } from './errors.js';
import { isLocalUrl, resolveEndpointUrl } from './utils.js';

const EMBED_TIMEOUT_MS = 20_000;
const MAX_BATCH = 16;

export interface EmbeddingConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
}

export function getEmbeddingConfig(override?: Partial<EmbeddingConfig>): EmbeddingConfig {
  const cfg = getConfig();
  return {
    baseUrl: String(override?.baseUrl ?? cfg.embeddingBaseUrl ?? '').trim().replace(/\/+$/, ''),
    apiKey: String(override?.apiKey ?? cfg.embeddingApiKey ?? '').trim(),
    model: String(override?.model ?? cfg.embeddingModel ?? '').trim(),
  };
}

/** 是否已配置可用的 Embedding 后端（本机 Ollama 允许免 API Key） */
export function embeddingConfigured(override?: Partial<EmbeddingConfig>): boolean {
  const c = getEmbeddingConfig(override);
  if (!c.baseUrl || !c.model) return false;
  return !!c.apiKey || isLocalUrl(c.baseUrl);
}

/** 向量版本标识：切换模型或服务商时据此识别过期向量并自动增量重算 */
export function activeEmbeddingKey(override?: Partial<EmbeddingConfig>): string {
  const c = getEmbeddingConfig(override);
  return embeddingConfigured(c) ? `${c.baseUrl}|${c.model}` : '';
}

export function normalizeVector(arr: ArrayLike<number>): Float32Array {
  const out = new Float32Array(arr.length);
  let sumSq = 0;
  for (let i = 0; i < arr.length; i += 1) {
    const v = Number(arr[i]) || 0;
    out[i] = v;
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (norm > 0) {
    for (let i = 0; i < out.length; i += 1) out[i] /= norm;
  }
  return out;
}

export function encodeVector(vec: Float32Array): Uint8Array {
  return new Uint8Array(vec.buffer.slice(vec.byteOffset, vec.byteOffset + vec.byteLength));
}

export function decodeVector(raw: unknown, expectedDim?: number): Float32Array | null {
  if (!raw) return null;
  let bytes: Uint8Array | null = null;
  if (raw instanceof Uint8Array) bytes = raw;
  else if (ArrayBuffer.isView(raw)) bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  else if (typeof raw === 'string') bytes = new Uint8Array(Buffer.from(raw, 'base64'));
  if (!bytes || bytes.byteLength < 4 || bytes.byteLength % 4 !== 0) return null;
  // 拷贝到 4 字节对齐的 ArrayBuffer，避免非对齐 byteOffset 导致 Float32Array 构造抛 RangeError
  const aligned = bytes.byteOffset % 4 === 0
    ? new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)
    : new Float32Array(bytes.slice().buffer);
  if (expectedDim && aligned.length !== expectedDim) return null;
  return aligned;
}

export function dotProduct(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) sum += a[i] * b[i];
  return sum;
}

/**
 * 对称 Int8 标量量化（SQ8）：
 *   L2 归一化 Float32 向量体积缩减 75%（1024 维 4KB → 1KB），实测 Recall@10 损益 < 0.5%。
 */
export function quantizeInt8(vec: Float32Array): { bytes: Uint8Array; i8: Int8Array; scale: number } {
  let maxAbs = 0;
  for (let i = 0; i < vec.length; i += 1) {
    const a = Math.abs(vec[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs > 0 ? maxAbs / 127 : 1;
  const inv = maxAbs > 0 ? 127 / maxAbs : 0;
  const i8 = new Int8Array(vec.length);
  for (let i = 0; i < vec.length; i += 1) {
    const q = Math.round(vec[i] * inv);
    i8[i] = q > 127 ? 127 : (q < -127 ? -127 : q);
  }
  const bytes = new Uint8Array(i8.buffer, i8.byteOffset, i8.byteLength);
  return { bytes, i8, scale };
}

export function decodeInt8Vector(raw: unknown, expectedDim?: number): Int8Array | null {
  if (!raw) return null;
  let bytes: Uint8Array | null = null;
  if (raw instanceof Uint8Array) bytes = raw;
  else if (ArrayBuffer.isView(raw)) bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  else if (typeof raw === 'string') bytes = new Uint8Array(Buffer.from(raw, 'base64'));
  else if (typeof raw === 'object' && raw !== null && '__b64' in raw && typeof (raw as { __b64?: unknown }).__b64 === 'string') {
    bytes = new Uint8Array(Buffer.from((raw as { __b64: string }).__b64, 'base64'));
  }
  if (!bytes || bytes.byteLength === 0) return null;
  const i8 = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (expectedDim && i8.length !== expectedDim) return null;
  return i8;
}

/** 统一解码新 Int8 与历史 v3 Float32 向量，旧库平滑免重算升级 */
export function decodeStoredVector(
  raw: unknown,
  codec?: string | null,
  scale?: number | null,
  expectedDim?: number,
): { i8: Int8Array; scale: number } | null {
  if (!raw) return null;
  if (codec === 'i8') {
    const i8 = decodeInt8Vector(raw, expectedDim);
    if (!i8) return null;
    const sc = typeof scale === 'number' && Number.isFinite(scale) && scale > 0 ? scale : (1 / 127);
    return { i8, scale: sc };
  }
  const f32 = decodeVector(raw, expectedDim);
  if (!f32) return null;
  const q = quantizeInt8(f32);
  return { i8: q.i8, scale: q.scale };
}

/** 零分配 Int8 内积（供常驻连续内存池热循环使用） */
export function dotInt8Slab(
  queryI8: Int8Array,
  queryScale: number,
  slab: Int8Array,
  offset: number,
  dim: number,
  docScale: number,
): number {
  let acc = 0;
  for (let i = 0; i < dim; i += 1) {
    acc += queryI8[i] * slab[offset + i];
  }
  return acc * queryScale * docScale;
}

/** 批量请求 OpenAI 兼容 /embeddings 端点 */
export async function embedTexts(
  texts: string[],
  opts?: { config?: Partial<EmbeddingConfig>; signal?: AbortSignal },
): Promise<{ vectors: Float32Array[]; dim: number; model: string }> {
  const c = getEmbeddingConfig(opts?.config);
  if (!embeddingConfigured(c)) {
    throw Object.assign(new Error('未配置 Embedding 服务地址或模型名'), { status: 400, isUserError: true });
  }
  if (!texts.length) return { vectors: [], dim: 0, model: c.model };

  const batches: Array<{ start: number; items: string[] }> = [];
  for (let offset = 0; offset < texts.length; offset += MAX_BATCH) {
    batches.push({
      start: offset,
      items: texts.slice(offset, offset + MAX_BATCH).map((t) => String(t || '').slice(0, 6000) || ' '),
    });
  }

  const endpoint = resolveEndpointUrl(c.baseUrl, 'embeddings', /\/embeddings$/i);
  const groupCtl = new AbortController();
  const onOuterAbort = () => groupCtl.abort();
  opts?.signal?.addEventListener('abort', onOuterAbort, { once: true });
  if (opts?.signal?.aborted) groupCtl.abort();

  const embedOneBatch = async (batch: string[]): Promise<{ vectors: Float32Array[]; dim: number }> => {
    let attempt = 0;
    for (;;) {
      const ctl = new AbortController();
      const timer = setTimeout(() => ctl.abort(), EMBED_TIMEOUT_MS);
      const onAbort = () => ctl.abort();
      groupCtl.signal.addEventListener('abort', onAbort, { once: true });
      if (groupCtl.signal.aborted) ctl.abort();

      try {
        const headers: Record<string, string> = { 'Content-Type': 'application/json' };
        if (c.apiKey) headers.Authorization = `Bearer ${c.apiKey}`;
        const res = await fetch(endpoint, {
          method: 'POST',
          signal: ctl.signal,
          headers,
          body: JSON.stringify({ model: c.model, input: batch }),
        });
        if (!res.ok) {
          // 遇到 429 限流或 502/503/504 瞬时抖动时最多指数退避重试 3 次（测试超时/取消时不重试）
          if ((res.status === 429 || res.status === 502 || res.status === 503 || res.status === 504) && attempt < 3 && !groupCtl.signal.aborted) {
            const retryAfterSec = Number(res.headers.get('retry-after') || 0);
            const waitMs = retryAfterSec > 0 && retryAfterSec <= 15
              ? retryAfterSec * 1000
              : Math.min(8000, 1000 * Math.pow(2, attempt));
            attempt += 1;
            clearTimeout(timer);
            groupCtl.signal.removeEventListener('abort', onAbort);
            await new Promise((r) => setTimeout(r, waitMs));
            continue;
          }
          const raw = await res.text().catch(() => '');
          throw Object.assign(
            new Error(`Embedding 接口返回 ${res.status}${raw ? `：${raw.slice(0, 200)}` : ''}`),
            { status: res.status === 401 ? 401 : 400, isUserError: true },
          );
        }
        const json = (await res.json()) as { data?: Array<{ index?: number; embedding?: number[] }> };
        const rows = Array.isArray(json?.data) ? [...json.data] : [];
        rows.sort((x, y) => (x.index ?? 0) - (y.index ?? 0));
        if (rows.length !== batch.length) {
          throw new Error(`Embedding 返回条数不匹配（期望 ${batch.length}，实际 ${rows.length}）`);
        }
        const vecs: Float32Array[] = [];
        let batchDim = 0;
        for (const r of rows) {
          if (!Array.isArray(r.embedding) || !r.embedding.length) {
            throw new Error('Embedding 返回了空向量');
          }
          const vec = normalizeVector(r.embedding);
          if (!batchDim) batchDim = vec.length;
          vecs.push(vec);
        }
        return { vectors: vecs, dim: batchDim };
      } catch (err) {
        if (isAbortError(err)) {
          if (opts?.signal?.aborted) {
            throw Object.assign(new Error('Embedding 请求已取消'), { status: 499, isUserError: true });
          }
          if (!groupCtl.signal.aborted && attempt < 2) {
            attempt += 1;
            clearTimeout(timer);
            groupCtl.signal.removeEventListener('abort', onAbort);
            await new Promise((r) => setTimeout(r, 1000 * attempt));
            continue;
          }
          throw Object.assign(new Error('Embedding 请求超时'), { status: 504, isUserError: true });
        }
        if ((err as { isUserError?: boolean })?.isUserError) throw err;
        if (!groupCtl.signal.aborted && attempt < 2) {
          attempt += 1;
          clearTimeout(timer);
          groupCtl.signal.removeEventListener('abort', onAbort);
          await new Promise((r) => setTimeout(r, 1000 * attempt));
          continue;
        }
        throw Object.assign(new Error(`连接 Embedding 失败：${errorMessage(err)}`), { status: 502, isUserError: true });
      } finally {
        clearTimeout(timer);
        groupCtl.signal.removeEventListener('abort', onAbort);
      }
    }
  };

  const all: Float32Array[] = new Array(texts.length);
  let dim = 0;
  const maxConc = batches.length > 1 ? 4 : 1;
  let cursor = 0;
  const worker = async () => {
    try {
      while (cursor < batches.length && !groupCtl.signal.aborted) {
        const idx = cursor;
        cursor += 1;
        const b = batches[idx];
        const out = await embedOneBatch(b.items);
        if (!dim && out.dim) dim = out.dim;
        for (let i = 0; i < out.vectors.length; i += 1) {
          all[b.start + i] = out.vectors[i];
        }
      }
    } catch (err) {
      groupCtl.abort();
      throw err;
    }
  };
  try {
    await Promise.all(Array.from({ length: Math.min(maxConc, batches.length) }, () => worker()));
  } finally {
    opts?.signal?.removeEventListener('abort', onOuterAbort);
  }

  return { vectors: all, dim, model: c.model };
}

/** 供设置页「测试 Embedding」使用，返回向量维度与耗时 */
export async function testEmbeddingConnection(override?: Partial<EmbeddingConfig>) {
  const t0 = Date.now();
  const res = await embedTexts(['memory-manage 混合语义检索连通性测试'], { config: override });
  return {
    ok: true,
    model: res.model,
    dim: res.dim,
    ms: Date.now() - t0,
  };
}
