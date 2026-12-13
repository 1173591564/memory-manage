/**
 * Multimodal + OpenAI-compatible Embedding client and Int8 vector codec (v2.1).
 *
 * Supports:
 *   - OpenAI / SiliconFlow compatible `/embeddings` (e.g. `Qwen/Qwen3-VL-Embedding-8B`,
 *     `Qwen/Qwen3-Embedding-8B`, `BAAI/bge-m3`, Ollama) with Matryoshka `dimensions` (default 1024 for Qwen3);
 *   - Alibaba Cloud DashScope native multimodal `/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding`
 *     (`qwen3-vl-embedding`) with `enable_fusion` and `output.embeddings[]`;
 *   - Cross-modal text + image fusion (`EmbedInput = string | { text?: string; image?: string }`);
 *   - Symmetric Int8 quantization (SQ8) packed as `[4B LE float32 scale | Int8[]]`.
 */
import { getConfig } from './host.js';
import { errorMessage, isAbortError } from './errors.js';
import { buildProviderHeaders, isLocalUrl, resolveEndpointUrl } from './utils.js';
import type { EmbedInput } from './types.js';

const EMBED_TIMEOUT_MS = 20_000;
const MAX_BATCH = 16;
const DEFAULT_MRL_DIMENSION = 1024;
const ALLOWED_MRL_DIMS = new Set([256, 512, 768, 1024, 1536, 2048, 2560, 4096]);

export interface EmbeddingConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
  /** Optional Matryoshka (MRL) output dimension; defaults to 1024 for Qwen3 / Qwen3-VL embedding models. */
  dimension?: number;
}

/** Detect whether the configured model supports visual/multimodal image inputs. */
export function isMultimodalEmbeddingModel(model?: string | null): boolean {
  const m = String(model ?? getConfig().embeddingModel ?? '').trim();
  return /(?:qwen\d*[-_.]?vl[-_.]?embed|multimodal[-_.]?embed|embedding[-_.]?vision|jina-clip|siglip|colqwen)/i.test(m);
}

/** Detect whether the model natively supports Matryoshka (MRL) dimension truncation. */
export function supportsMrlDimension(model?: string | null): boolean {
  const m = String(model ?? getConfig().embeddingModel ?? '').trim();
  return /(?:qwen3[-_.]?(?:vl[-_.]?)?embed|text-embedding-3|text-embedding-v[34])/i.test(m);
}

/** Detect DashScope native API URLs (not `/compatible-mode` or `/compatible-api`). */
export function isDashScopeNativeUrl(baseUrl?: string | null): boolean {
  const u = String(baseUrl || '').trim();
  if (!u) return false;
  try {
    const parsed = new URL(u);
    const host = parsed.hostname.toLowerCase();
    const isAli = host === 'dashscope.aliyuncs.com'
      || host === 'dashscope-intl.aliyuncs.com'
      || host.endsWith('.maas.aliyuncs.com');
    if (!isAli) return false;
    return !/\/compatible-(?:mode|api)\b/i.test(parsed.pathname);
  } catch {
    return false;
  }
}

function resolveDimension(rawDim: unknown, model: string): number {
  const n = Number(rawDim);
  if (Number.isFinite(n) && n >= 128 && n <= 4096) {
    return Math.floor(n);
  }
  return supportsMrlDimension(model) ? DEFAULT_MRL_DIMENSION : 0;
}

export function getEmbeddingConfig(override?: Partial<EmbeddingConfig>): EmbeddingConfig {
  const cfg = getConfig();
  const baseUrl = String(override?.baseUrl ?? cfg.embeddingBaseUrl ?? '').trim().replace(/\/+$/, '');
  const apiKey = String(override?.apiKey ?? cfg.embeddingApiKey ?? '').trim();
  const model = String(override?.model ?? cfg.embeddingModel ?? '').trim();
  const dimension = resolveDimension(override?.dimension ?? cfg.embeddingDimension, model);
  return { baseUrl, apiKey, model, dimension };
}

/** 是否已配置可用的 Embedding 后端（本机 Ollama 允许免 API Key） */
export function embeddingConfigured(override?: Partial<EmbeddingConfig>): boolean {
  const c = getEmbeddingConfig(override);
  if (!c.baseUrl || !c.model) return false;
  return !!c.apiKey || isLocalUrl(c.baseUrl);
}

/** 向量版本标识：切换模型、服务商或 MRL 维度时自动识别过期向量并增量重算 */
export function activeEmbeddingKey(override?: Partial<EmbeddingConfig>): string {
  const c = getEmbeddingConfig(override);
  if (!embeddingConfigured(c)) return '';
  return c.dimension && c.dimension > 0 ? `${c.baseUrl}|${c.model}|d${c.dimension}` : `${c.baseUrl}|${c.model}`;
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

export function fuseNormalizedVectors(a: Float32Array, b: Float32Array, weightA = 0.65, weightB = 0.35): Float32Array {
  if (a.length !== b.length || a.length === 0) return a.length ? a : b;
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i += 1) {
    out[i] = a[i] * weightA + b[i] * weightB;
  }
  return normalizeVector(out);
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

/**
 * Pack a normalized Float32 vector into a single self-describing BLOB:
 *   [4-byte little-endian float32 scale | Int8 quantized bytes]
 */
export function packInt8Vec(vec: Float32Array): { blob: Uint8Array; i8: Int8Array; scale: number } {
  const q = quantizeInt8(vec);
  const blob = new Uint8Array(4 + q.i8.length);
  const dv = new DataView(blob.buffer, blob.byteOffset, 4);
  dv.setFloat32(0, q.scale, true);
  blob.set(new Uint8Array(q.i8.buffer, q.i8.byteOffset, q.i8.byteLength), 4);
  return { blob, i8: q.i8, scale: q.scale };
}

/** Unpack `[4-byte LE float32 scale | Int8[]]` BLOB stored in `memoryIndex.vec` / `memoryFeedback.qVec`. */
export function unpackInt8Vec(raw: unknown, expectedDim?: number): { i8: Int8Array; scale: number } | null {
  if (!raw) return null;
  let bytes: Uint8Array | null = null;
  if (raw instanceof Uint8Array) bytes = raw;
  else if (ArrayBuffer.isView(raw)) bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  else if (typeof raw === 'string') bytes = new Uint8Array(Buffer.from(raw, 'base64'));
  else if (typeof raw === 'object' && raw !== null && '__b64' in raw && typeof (raw as { __b64?: unknown }).__b64 === 'string') {
    bytes = new Uint8Array(Buffer.from((raw as { __b64: string }).__b64, 'base64'));
  }
  if (!bytes || bytes.byteLength <= 4) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, 4);
  const scale = dv.getFloat32(0, true);
  if (!Number.isFinite(scale) || scale <= 0) return null;
  const dim = bytes.byteLength - 4;
  if (expectedDim && dim !== expectedDim) return null;
  const i8 = new Int8Array(bytes.buffer, bytes.byteOffset + 4, dim);
  return { i8, scale };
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

/** Cosine similarity between two unpacked Int8 vectors (used for prototype scoring). */
export function cosineInt8Pair(a: { i8: Int8Array; scale: number }, b: { i8: Int8Array; scale: number }): number {
  if (a.i8.length !== b.i8.length || a.i8.length === 0) return 0;
  let acc = 0;
  for (let i = 0; i < a.i8.length; i += 1) acc += a.i8[i] * b.i8[i];
  const sim = acc * a.scale * b.scale;
  return sim > 1 ? 1 : (sim < -1 ? -1 : sim);
}

function resolveDashScopeEmbedUrl(baseUrl: string): string {
  const clean = baseUrl.replace(/\/+$/, '');
  if (/\/multimodal-embedding$/i.test(clean)) return clean;
  if (/\/api\/v1$/i.test(clean)) return `${clean}/services/embeddings/multimodal-embedding/multimodal-embedding`;
  return `${clean}/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding`;
}

function normalizeEmbedInput(item: EmbedInput, allowImage: boolean): { text?: string; image?: string } {
  if (typeof item === 'string') {
    return { text: String(item || '').slice(0, 6000) || ' ' };
  }
  const text = typeof item?.text === 'string' && item.text.trim() ? item.text.slice(0, 6000) : undefined;
  const rawImg = allowImage && typeof item?.image === 'string' ? item.image.trim() : '';
  const image = rawImg && (/^data:image\//i.test(rawImg) || /^https?:\/\//i.test(rawImg)) ? rawImg : undefined;
  if (!text && !image) return { text: ' ' };
  return { text, image };
}

async function fetchWithRetry(
  endpoint: string,
  headers: Record<string, string>,
  body: Record<string, unknown>,
  groupCtl: AbortController,
  outerSignal?: AbortSignal,
): Promise<Record<string, unknown>> {
  let attempt = 0;
  for (;;) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), EMBED_TIMEOUT_MS);
    const onAbort = () => ctl.abort();
    groupCtl.signal.addEventListener('abort', onAbort, { once: true });
    if (groupCtl.signal.aborted) ctl.abort();

    try {
      const res = await fetch(endpoint, {
        method: 'POST',
        signal: ctl.signal,
        headers,
        body: JSON.stringify(body),
      });
      if (!res.ok) {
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
      return (await res.json()) as Record<string, unknown>;
    } catch (err) {
      if (isAbortError(err)) {
        if (outerSignal?.aborted) {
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
}

function extractEmbeddingVectors(json: Record<string, unknown>, expectedCount: number): { vectors: Float32Array[]; dim: number } {
  const outObj = json?.output as { embeddings?: Array<{ index?: number; embedding?: number[] }> } | undefined;
  const rawList = Array.isArray(json?.data)
    ? [...(json.data as Array<{ index?: number; embedding?: number[] }>)]
    : (Array.isArray(outObj?.embeddings) ? [...outObj.embeddings] : []);
  rawList.sort((x, y) => (x.index ?? 0) - (y.index ?? 0));
  if (rawList.length !== expectedCount) {
    throw new Error(`Embedding 返回条数不匹配（期望 ${expectedCount}，实际 ${rawList.length}）`);
  }
  const vecs: Float32Array[] = [];
  let batchDim = 0;
  for (const r of rawList) {
    if (!Array.isArray(r.embedding) || !r.embedding.length) {
      throw new Error('Embedding 返回了空向量');
    }
    const vec = normalizeVector(r.embedding);
    if (!batchDim) batchDim = vec.length;
    vecs.push(vec);
  }
  return { vectors: vecs, dim: batchDim };
}

/**
 * Unified multimodal/text Embedding request supporting both:
 *   - OpenAI / SiliconFlow `/embeddings` (`Qwen/Qwen3-VL-Embedding-8B`, `Qwen3-Embedding-*`, `BAAI/bge-m3`, Ollama)
 *   - DashScope native `/multimodal-embedding` (`qwen3-vl-embedding`) with `enable_fusion`
 */
export async function embedInputs(
  inputs: EmbedInput[],
  opts?: { config?: Partial<EmbeddingConfig>; signal?: AbortSignal },
): Promise<{ vectors: Float32Array[]; dim: number; model: string }> {
  const c = getEmbeddingConfig(opts?.config);
  if (!embeddingConfigured(c)) {
    throw Object.assign(new Error('未配置 Embedding 服务地址或模型名'), { status: 400, isUserError: true });
  }
  if (!inputs.length) return { vectors: [], dim: 0, model: c.model };

  const allowImage = isMultimodalEmbeddingModel(c.model);
  const dashNative = isDashScopeNativeUrl(c.baseUrl);
  const endpoint = dashNative
    ? resolveDashScopeEmbedUrl(c.baseUrl)
    : resolveEndpointUrl(c.baseUrl, 'embeddings', /\/embeddings$/i);
  const dimParam = c.dimension && ALLOWED_MRL_DIMS.has(c.dimension) ? c.dimension : (c.dimension && c.dimension > 0 ? c.dimension : 0);

  const normalized = inputs.map((x) => normalizeEmbedInput(x, allowImage));

  const groupCtl = new AbortController();
  const onOuterAbort = () => groupCtl.abort();
  opts?.signal?.addEventListener('abort', onOuterAbort, { once: true });
  if (opts?.signal?.aborted) groupCtl.abort();

  const headers = buildProviderHeaders({
    baseUrl: endpoint,
    apiKey: c.apiKey,
    extraHeaders: getConfig().extraHeaders,
    sessionId: 'embeddings',
  });

  const embedOneBatch = async (
    batch: Array<{ text?: string; image?: string }>,
  ): Promise<{ vectors: Float32Array[]; dim: number }> => {
    // DashScope Native Multimodal endpoint
    if (dashNative) {
      const hasFused = batch.some((x) => x.text && x.image);
      if (hasFused) {
        const vecs: Float32Array[] = [];
        let bDim = 0;
        for (const item of batch) {
          const contents: Array<Record<string, string>> = [];
          if (item.text) contents.push({ text: item.text });
          if (item.image) contents.push({ image: item.image });
          const params: Record<string, unknown> = { enable_fusion: contents.length > 1 };
          if (dimParam > 0) params.dimension = dimParam;
          const json = await fetchWithRetry(endpoint, headers, {
            model: c.model,
            input: { contents },
            parameters: params,
          }, groupCtl, opts?.signal);
          const one = extractEmbeddingVectors(json, 1);
          if (!bDim) bDim = one.dim;
          vecs.push(one.vectors[0]);
        }
        return { vectors: vecs, dim: bDim };
      }
      const contents = batch.map((x) => (x.image ? { image: x.image } : { text: x.text || ' ' }));
      const params: Record<string, unknown> = { enable_fusion: false };
      if (dimParam > 0) params.dimension = dimParam;
      const json = await fetchWithRetry(endpoint, headers, {
        model: c.model,
        input: { contents },
        parameters: params,
      }, groupCtl, opts?.signal);
      return extractEmbeddingVectors(json, batch.length);
    }

    // OpenAI / SiliconFlow Compatible `/embeddings`
    // Live-verified on SiliconFlow Qwen3-VL-Embedding-8B:
    //   - `[{ image }]` encodes visual tokens (`image_tokens > 0`) into the shared 1024-dim space;
    //   - `{ text, image }` in a single object silently drops `image`, so split into `{ text }` + `{ image }` and fuse!
    const hasAnyImage = batch.some((x) => !!x.image);
    if (!hasAnyImage) {
      const body: Record<string, unknown> = {
        model: c.model,
        input: batch.map((x) => x.text || ' '),
      };
      if (dimParam > 0) body.dimensions = dimParam;
      const json = await fetchWithRetry(endpoint, headers, body, groupCtl, opts?.signal);
      return extractEmbeddingVectors(json, batch.length);
    }

    // Expand items containing both text & image into 2 slots in the shared multimodal space, then fuse.
    const wireItems: Array<Record<string, string>> = [];
    const slotMap: Array<{ textIdx: number; imageIdx: number }> = [];
    for (const item of batch) {
      let textIdx = -1;
      let imageIdx = -1;
      if (item.text) {
        textIdx = wireItems.length;
        wireItems.push({ text: item.text });
      }
      if (item.image) {
        imageIdx = wireItems.length;
        wireItems.push({ image: item.image });
      }
      slotMap.push({ textIdx, imageIdx });
    }
    const body: Record<string, unknown> = { model: c.model, input: wireItems };
    if (dimParam > 0) body.dimensions = dimParam;
    try {
      const json = await fetchWithRetry(endpoint, headers, body, groupCtl, opts?.signal);
      const raw = extractEmbeddingVectors(json, wireItems.length);
      const fused: Float32Array[] = slotMap.map(({ textIdx, imageIdx }) => {
        if (textIdx >= 0 && imageIdx >= 0) {
          return fuseNormalizedVectors(raw.vectors[textIdx], raw.vectors[imageIdx], 0.65, 0.35);
        }
        return raw.vectors[textIdx >= 0 ? textIdx : imageIdx];
      });
      return { vectors: fused, dim: raw.dim };
    } catch (err) {
      // Fallback to pure text if an OpenAI-compatible server rejects multimodal object inputs
      if (batch.every((x) => !!x.text) && !groupCtl.signal.aborted) {
        const fbBody: Record<string, unknown> = { model: c.model, input: batch.map((x) => x.text || ' ') };
        if (dimParam > 0) fbBody.dimensions = dimParam;
        const json = await fetchWithRetry(endpoint, headers, fbBody, groupCtl, opts?.signal);
        return extractEmbeddingVectors(json, batch.length);
      }
      throw err;
    }
  };

  const batches: Array<{ start: number; items: Array<{ text?: string; image?: string }> }> = [];
  for (let offset = 0; offset < normalized.length; offset += MAX_BATCH) {
    batches.push({ start: offset, items: normalized.slice(offset, offset + MAX_BATCH) });
  }

  const all: Float32Array[] = new Array(normalized.length);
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

/** 批量请求纯文本 Embedding（向后兼容接口，委托给 embedInputs） */
export async function embedTexts(
  texts: string[],
  opts?: { config?: Partial<EmbeddingConfig>; signal?: AbortSignal },
): Promise<{ vectors: Float32Array[]; dim: number; model: string }> {
  return embedInputs(texts, opts);
}

/** 供设置页「测试 Embedding」使用，返回向量维度、多模态能力与耗时 */
export async function testEmbeddingConnection(override?: Partial<EmbeddingConfig>) {
  const t0 = Date.now();
  const res = await embedInputs(['memory-manage 多模态混合语义检索连通性测试'], { config: override });
  return {
    ok: true,
    model: res.model,
    dim: res.dim,
    multimodal: isMultimodalEmbeddingModel(res.model),
    ms: Date.now() - t0,
  };
}
