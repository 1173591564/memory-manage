/**
 * 常驻内存对称 Int8 连续向量池（Retrieval v2 · R2）。
 *
 * 解决的问题：
 *   v1 每次检索都 `db.all('searchChunks')` 反序列化整张表（含正文与 Float32 BLOB），
 *   10,000 块单次查询耗时 ~550ms 且瞬时涨 ~93MB RSS。
 *
 * 做法：
 *   - 首次查询或写入时仅从 SQLite 投影加载当前 `vecModel` 的向量列（不读正文与 tokens）；
 *   - 全部向量紧密排布在单个连续 `Int8Array` 中（1 万块 × 1024 维仅占 ~10MB，5 万块 ~50MB）；
 *   - 写穿透增量维护（upsert / delete / branch_changed O(1)~O(k) 更新），检索期零 SQLite 读取、
 *     零对象分配、按单会话配额防超长会话霸榜。
 */
import { getDb } from './host.js';
import { decodeStoredVector, dotInt8Slab, quantizeInt8 } from './embeddings.js';
import type { StoredSearchChunk } from './search-index.js';

interface SlabRawRow {
  id: string;
  sessionId: string;
  blockId?: string | null;
  kind: string;
  role: string | null;
  sourceCreatedAt: number | null;
  updatedAt: number | null;
  isActive: number | boolean | null;
  vecDim: number | null;
  vecCodec: string | null;
  vecScale: number | null;
  vec: unknown;
}

const INITIAL_CAP = 256;

class ResidentVectorSlab {
  private dbRef: object | null = null;
  private modelKey = '';
  private loaded = false;
  private dim = 0;
  private count = 0;
  private capacity = 0;
  private data = new Int8Array(0);
  private scales = new Float32Array(0);
  private active = new Uint8Array(0);
  private createdAts = new Float64Array(0);
  private chunkIds: string[] = [];
  private sessionIds: string[] = [];
  private blockIds: string[] = [];
  private kinds: string[] = [];
  private roles: string[] = [];
  private idToSlot = new Map<string, number>();

  private ensureCapacity(minCap: number, dim: number): void {
    if (this.dim === 0) this.dim = dim;
    if (minCap <= this.capacity) return;
    let nextCap = Math.max(INITIAL_CAP, this.capacity || INITIAL_CAP);
    while (nextCap < minCap) nextCap *= 2;

    const nextData = new Int8Array(nextCap * this.dim);
    if (this.count > 0 && this.data.length > 0) {
      nextData.set(this.data.subarray(0, this.count * this.dim));
    }
    const nextScales = new Float32Array(nextCap);
    if (this.count > 0) nextScales.set(this.scales.subarray(0, this.count));

    const nextActive = new Uint8Array(nextCap);
    if (this.count > 0) nextActive.set(this.active.subarray(0, this.count));

    const nextCreatedAts = new Float64Array(nextCap);
    if (this.count > 0) nextCreatedAts.set(this.createdAts.subarray(0, this.count));

    this.data = nextData;
    this.scales = nextScales;
    this.active = nextActive;
    this.createdAts = nextCreatedAts;
    this.capacity = nextCap;
  }

  reset(): void {
    this.dbRef = null;
    this.modelKey = '';
    this.loaded = false;
    this.dim = 0;
    this.count = 0;
    this.capacity = 0;
    this.data = new Int8Array(0);
    this.scales = new Float32Array(0);
    this.active = new Uint8Array(0);
    this.createdAts = new Float64Array(0);
    this.chunkIds = [];
    this.sessionIds = [];
    this.blockIds = [];
    this.kinds = [];
    this.roles = [];
    this.idToSlot.clear();
  }

  /** 按当前 Embedding 模型懒加载向量列（仅加载一次，后续由写穿透增量维护） */
  ensureLoaded(modelKey: string): void {
    if (!modelKey) {
      this.reset();
      return;
    }
    const db = getDb();
    const ref = db as unknown as object;
    if (this.loaded && this.modelKey === modelKey && this.dbRef === ref) return;

    this.reset();
    this.dbRef = ref;
    this.modelKey = modelKey;
    this.loaded = true;

    let rows: SlabRawRow[] = [];
    if (db.kind === 'sqlite' && db.queryRaw) {
      rows = db.queryRaw(
        'SELECT id, sessionId, blockId, kind, role, sourceCreatedAt, updatedAt, isActive, vecDim, vecCodec, vecScale, vec FROM searchChunks WHERE vecModel = ? AND vec IS NOT NULL',
        modelKey,
      ) as SlabRawRow[];
    } else {
      const all = db.all('searchChunks') as StoredSearchChunk[];
      rows = all
        .filter((r) => r.vecModel === modelKey && !!r.vec)
        .map((r) => ({
          id: r.id,
          sessionId: r.sessionId,
          blockId: r.blockId || null,
          kind: r.kind,
          role: r.role || null,
          sourceCreatedAt: r.sourceCreatedAt ?? null,
          updatedAt: r.updatedAt ?? null,
          isActive: r.isActive === false ? 0 : 1,
          vecDim: r.vecDim,
          vecCodec: r.vecCodec || null,
          vecScale: r.vecScale ?? null,
          vec: r.vec,
        }));
    }

    if (!rows.length) return;
    for (const r of rows) {
      const decoded = decodeStoredVector(r.vec, r.vecCodec, r.vecScale, this.dim || r.vecDim || undefined);
      if (!decoded) continue;
      if (this.dim && decoded.i8.length !== this.dim) continue;
      this.writeSlotInternal(
        r.id,
        r.sessionId,
        String(r.blockId || ''),
        r.kind || 'message',
        String(r.role || ''),
        Number(r.sourceCreatedAt || r.updatedAt || 0) || 0,
        r.isActive === 0 || r.isActive === false ? 0 : 1,
        decoded.i8,
        decoded.scale,
      );
    }
  }

  private writeSlotInternal(
    chunkId: string,
    sessionId: string,
    blockId: string,
    kind: string,
    role: string,
    sourceCreatedAt: number,
    isActiveFlag: number,
    i8: Int8Array,
    scale: number,
  ): void {
    const existing = this.idToSlot.get(chunkId);
    if (existing !== undefined) {
      this.data.set(i8, existing * this.dim);
      this.scales[existing] = scale;
      this.active[existing] = isActiveFlag;
      this.createdAts[existing] = sourceCreatedAt;
      this.sessionIds[existing] = sessionId;
      this.blockIds[existing] = blockId;
      this.kinds[existing] = kind;
      this.roles[existing] = role;
      return;
    }
    this.ensureCapacity(this.count + 1, i8.length);
    const slot = this.count;
    this.count += 1;
    this.data.set(i8, slot * this.dim);
    this.scales[slot] = scale;
    this.active[slot] = isActiveFlag;
    this.createdAts[slot] = sourceCreatedAt;
    this.chunkIds[slot] = chunkId;
    this.sessionIds[slot] = sessionId;
    this.blockIds[slot] = blockId;
    this.kinds[slot] = kind;
    this.roles[slot] = role;
    this.idToSlot.set(chunkId, slot);
  }

  /** 写穿透增量写入单个向量槽位 */
  upsertSlot(rec: {
    chunkId: string;
    sessionId: string;
    blockId?: string | null;
    kind: string;
    role?: string | null;
    sourceCreatedAt?: number | null;
    isActive: boolean;
    modelKey: string;
    i8: Int8Array;
    scale: number;
  }): void {
    if (!rec.modelKey || !rec.i8.length) return;
    const ref = getDb() as unknown as object;
    if (!this.loaded || this.modelKey !== rec.modelKey || this.dbRef !== ref) {
      this.ensureLoaded(rec.modelKey);
    }
    if (this.dim && rec.i8.length !== this.dim) return;
    this.writeSlotInternal(
      rec.chunkId,
      rec.sessionId,
      String(rec.blockId || ''),
      rec.kind,
      String(rec.role || ''),
      Number(rec.sourceCreatedAt || 0) || 0,
      rec.isActive ? 1 : 0,
      rec.i8,
      rec.scale,
    );
  }

  /** O(1) swap-remove 删除单块 */
  removeSlot(chunkId: string): void {
    const slot = this.idToSlot.get(chunkId);
    if (slot === undefined) return;
    const last = this.count - 1;
    this.idToSlot.delete(chunkId);
    if (slot !== last) {
      const movedId = this.chunkIds[last];
      this.data.copyWithin(slot * this.dim, last * this.dim, (last + 1) * this.dim);
      this.scales[slot] = this.scales[last];
      this.active[slot] = this.active[last];
      this.createdAts[slot] = this.createdAts[last];
      this.chunkIds[slot] = movedId;
      this.sessionIds[slot] = this.sessionIds[last];
      this.blockIds[slot] = this.blockIds[last];
      this.kinds[slot] = this.kinds[last];
      this.roles[slot] = this.roles[last];
      this.idToSlot.set(movedId, slot);
    }
    this.chunkIds.pop();
    this.sessionIds.pop();
    this.blockIds.pop();
    this.kinds.pop();
    this.roles.pop();
    this.count = last;
  }

  removeSession(sessionId: string): void {
    if (!this.loaded || this.count === 0) return;
    for (let i = this.count - 1; i >= 0; i -= 1) {
      if (this.sessionIds[i] === sessionId) {
        this.removeSlot(this.chunkIds[i]);
      }
    }
  }

  /** 分支切换或回答落盘时原地刷新该会话所有槽位的活跃标记与确定性 blockId */
  setSessionActiveNodes(
    sessionId: string,
    activeNodeIds: Set<string>,
    nodeToBlockId?: Map<string, string> | null,
  ): void {
    if (!this.loaded || this.count === 0) return;
    const prefix = `${sessionId}:`;
    for (let i = 0; i < this.count; i += 1) {
      if (this.sessionIds[i] !== sessionId) continue;
      if (this.kinds[i] === 'memory') {
        this.active[i] = 1;
        continue;
      }
      if (this.kinds[i] === 'surface') {
        continue;
      }
      // message chunkId 格式为 `${sessionId}:${nodeId}:${chunkIndex}` 或 `${sessionId}:detail:${blockId}`
      const cid = this.chunkIds[i];
      if (!cid.startsWith(prefix)) continue;
      const rest = cid.slice(prefix.length);
      if (rest.startsWith('detail:')) {
        const bid = rest.slice('detail:'.length);
        const mappedBid = (nodeToBlockId && nodeToBlockId.get(bid)) || bid;
        this.blockIds[i] = mappedBid;
        this.active[i] = (activeNodeIds.has(bid) || activeNodeIds.has(mappedBid)) ? 1 : 0;
        continue;
      }
      const lastColon = rest.lastIndexOf(':');
      const nodeId = lastColon > 0 ? rest.slice(0, lastColon) : rest;
      this.active[i] = activeNodeIds.has(nodeId) ? 1 : 0;
      if (nodeToBlockId && nodeToBlockId.has(nodeId)) {
        this.blockIds[i] = nodeToBlockId.get(nodeId) || '';
      }
    }
  }

  /** 纯整数连续扫描 Top-K，支持单会话配额防霸榜、时间窗与角色过滤 */
  searchTopK(
    queryVec: Float32Array,
    opts: {
      modelKey: string;
      topK: number;
      minSim: number;
      excludeSessionId?: string | null;
      allowedSessionIds?: ReadonlySet<string> | null;
      allowCurrentSessionNodeIds?: ReadonlySet<string> | null;
      allowedKinds?: Set<string> | null;
      role?: 'user' | 'assistant' | null;
      dateFromTs?: number | null;
      dateToTs?: number | null;
      maxPerSession?: number;
    },
  ): Array<{ chunkId: string; sessionId: string; sim: number }> {
    this.ensureLoaded(opts.modelKey);
    if (!this.count || !this.dim || queryVec.length !== this.dim) return [];

    const q = quantizeInt8(queryVec);
    const qI8 = q.i8;
    const qScale = q.scale;
    const dim = this.dim;
    const data = this.data;
    const scales = this.scales;
    const active = this.active;
    const createdAts = this.createdAts;
    const sessionIds = this.sessionIds;
    const kinds = this.kinds;
    const roles = this.roles;
    const chunkIds = this.chunkIds;
    const exclude = opts.excludeSessionId || '';
    const allowedSessions = opts.allowedSessionIds ?? null;
    if (allowedSessions && allowedSessions.size === 0) return [];
    const allowCurrentNodes = opts.allowCurrentSessionNodeIds && opts.allowCurrentSessionNodeIds.size
      ? opts.allowCurrentSessionNodeIds
      : null;
    const allowedKinds = opts.allowedKinds || null;
    const roleFilter = opts.role || '';
    const dateFromTs = opts.dateFromTs && opts.dateFromTs > 0 ? opts.dateFromTs : 0;
    const dateToTs = opts.dateToTs && opts.dateToTs > 0 ? opts.dateToTs : 0;
    const minSim = opts.minSim;

    const candidates: Array<{ chunkId: string; sessionId: string; kind: string; sim: number }> = [];
    for (let i = 0; i < this.count; i += 1) {
      if (active[i] === 0) continue;
      if (exclude && sessionIds[i] === exclude) {
        if (!allowCurrentNodes || kinds[i] !== 'message') continue;
        const cid = chunkIds[i];
        const rest = cid.slice(exclude.length + 1);
        const lastColon = rest.lastIndexOf(':');
        const nodeId = lastColon > 0 ? rest.slice(0, lastColon) : rest;
        if (!allowCurrentNodes.has(nodeId)) continue;
      }
      if (allowedSessions && !allowedSessions.has(sessionIds[i])) continue;
      if (allowedKinds && !allowedKinds.has(kinds[i])) continue;
      if (roleFilter && roles[i] !== roleFilter) continue;
      if (dateFromTs || dateToTs) {
        const ts = createdAts[i];
        if (dateFromTs && ts > 0 && ts < dateFromTs) continue;
        if (dateToTs && ts > 0 && ts > dateToTs) continue;
      }
      const sim = dotInt8Slab(qI8, qScale, data, i * dim, dim, scales[i]);
      if (sim >= minSim) {
        candidates.push({ chunkId: chunkIds[i], sessionId: sessionIds[i], kind: kinds[i], sim });
      }
    }

    if (!candidates.length) return [];
    candidates.sort((a, b) => b.sim - a.sim);

    const maxPerSession = opts.maxPerSession ?? 3;
    if (maxPerSession <= 0) return candidates.slice(0, opts.topK).map(({ chunkId, sessionId, sim }) => ({ chunkId, sessionId, sim }));

    const out: Array<{ chunkId: string; sessionId: string; sim: number }> = [];
    const perSess = new Map<string, number>();
    for (const c of candidates) {
      const isMemory = c.kind === 'memory';
      const used = perSess.get(c.sessionId) || 0;
      if (!isMemory && used >= maxPerSession) continue;
      if (!isMemory) perSess.set(c.sessionId, used + 1);
      out.push({ chunkId: c.chunkId, sessionId: c.sessionId, sim: c.sim });
      if (out.length >= opts.topK) break;
    }
    return out;
  }

  getStats() {
    return {
      loaded: this.loaded,
      modelKey: this.modelKey,
      count: this.count,
      dim: this.dim,
      bytesUsed: this.data.byteLength + this.scales.byteLength + this.active.byteLength + this.createdAts.byteLength,
    };
  }
}

export const vectorSlab = new ResidentVectorSlab();
