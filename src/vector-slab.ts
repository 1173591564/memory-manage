/**
 * Resident contiguous Int8 vector slab for `memoryIndex` (v2).
 *
 * Physically separates `content` slices and `trigger` queries into two independent
 * contiguous Int8 slabs loaded from the single `memoryIndex` table so short query-space
 * triggers are never mixed into the large document-space content pool.
 */
import { getDb } from './host.js';
import { dotInt8Slab, quantizeInt8, unpackInt8Vec } from './embeddings.js';
import type { MemoryIndexKind } from './types.js';

export type VectorSlabKind = Extract<MemoryIndexKind, 'content' | 'trigger'>;

interface SlabRawRow {
  id: string;
  blockId: string;
  sessionId: string;
  kind: string;
  isActive: number | boolean | null;
  vec: unknown;
  createdAt: number | null;
}

const INITIAL_CAP = 128;
const VEC_MODEL_META_KEY = 'vec_model';

export function getStoredVecModel(): string {
  try {
    const db = getDb();
    const row = db.get('meta', { key: VEC_MODEL_META_KEY }) as { value?: string } | null;
    return String(row?.value || '').trim();
  } catch {
    return '';
  }
}

export function setStoredVecModel(modelKey: string): void {
  try {
    const db = getDb();
    db.upsert('meta', { key: VEC_MODEL_META_KEY, value: modelKey });
  } catch { /* ignore */ }
}

class SingleKindSlab {
  private dim = 0;
  private count = 0;
  private capacity = 0;
  private data = new Int8Array(0);
  private scales = new Float32Array(0);
  private active = new Uint8Array(0);
  private createdAts = new Float64Array(0);
  private indexIds: string[] = [];
  private blockIds: string[] = [];
  private sessionIds: string[] = [];
  private idToSlot = new Map<string, number>();

  reset(): void {
    this.dim = 0;
    this.count = 0;
    this.capacity = 0;
    this.data = new Int8Array(0);
    this.scales = new Float32Array(0);
    this.active = new Uint8Array(0);
    this.createdAts = new Float64Array(0);
    this.indexIds = [];
    this.blockIds = [];
    this.sessionIds = [];
    this.idToSlot.clear();
  }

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

  writeSlot(
    indexId: string,
    blockId: string,
    sessionId: string,
    createdAt: number,
    isActiveFlag: number,
    i8: Int8Array,
    scale: number,
  ): void {
    if (!i8.length) return;
    if (this.dim && i8.length !== this.dim) return;
    const existing = this.idToSlot.get(indexId);
    if (existing !== undefined) {
      this.data.set(i8, existing * this.dim);
      this.scales[existing] = scale;
      this.active[existing] = isActiveFlag;
      this.createdAts[existing] = createdAt;
      this.blockIds[existing] = blockId;
      this.sessionIds[existing] = sessionId;
      return;
    }
    this.ensureCapacity(this.count + 1, i8.length);
    const slot = this.count;
    this.count += 1;
    this.data.set(i8, slot * this.dim);
    this.scales[slot] = scale;
    this.active[slot] = isActiveFlag;
    this.createdAts[slot] = createdAt;
    this.indexIds[slot] = indexId;
    this.blockIds[slot] = blockId;
    this.sessionIds[slot] = sessionId;
    this.idToSlot.set(indexId, slot);
  }

  removeSlot(indexId: string): void {
    const slot = this.idToSlot.get(indexId);
    if (slot === undefined) return;
    const last = this.count - 1;
    this.idToSlot.delete(indexId);
    if (slot !== last) {
      const movedId = this.indexIds[last];
      this.data.copyWithin(slot * this.dim, last * this.dim, (last + 1) * this.dim);
      this.scales[slot] = this.scales[last];
      this.active[slot] = this.active[last];
      this.createdAts[slot] = this.createdAts[last];
      this.indexIds[slot] = movedId;
      this.blockIds[slot] = this.blockIds[last];
      this.sessionIds[slot] = this.sessionIds[last];
      this.idToSlot.set(movedId, slot);
    }
    this.indexIds.pop();
    this.blockIds.pop();
    this.sessionIds.pop();
    this.count = last;
  }

  removeByBlockId(blockId: string): void {
    for (let i = this.count - 1; i >= 0; i -= 1) {
      if (this.blockIds[i] === blockId) this.removeSlot(this.indexIds[i]);
    }
  }

  removeSession(sessionId: string): void {
    for (let i = this.count - 1; i >= 0; i -= 1) {
      if (this.sessionIds[i] === sessionId) this.removeSlot(this.indexIds[i]);
    }
  }

  rebindBlockId(oldBlockId: string, newBlockId: string): void {
    for (let i = 0; i < this.count; i += 1) {
      if (this.blockIds[i] === oldBlockId) this.blockIds[i] = newBlockId;
    }
  }

  setBlockActive(blockId: string, isActive: boolean): void {
    const flag = isActive ? 1 : 0;
    for (let i = 0; i < this.count; i += 1) {
      if (this.blockIds[i] === blockId) this.active[i] = flag;
    }
  }

  searchTopK(
    queryVec: Float32Array,
    opts: {
      topK: number;
      minSim: number;
      excludeBlockIds?: ReadonlySet<string> | null;
      excludeSessionId?: string | null;
      allowedSessionIds?: ReadonlySet<string> | null;
      dateFromTs?: number | null;
      dateToTs?: number | null;
      maxPerSession?: number;
    },
  ): Array<{ indexId: string; blockId: string; sessionId: string; sim: number }> {
    if (!this.count || !this.dim || queryVec.length !== this.dim) return [];
    const allowedSessions = opts.allowedSessionIds ?? null;
    if (allowedSessions && allowedSessions.size === 0) return [];

    const q = quantizeInt8(queryVec);
    const qI8 = q.i8;
    const qScale = q.scale;
    const dim = this.dim;
    const data = this.data;
    const scales = this.scales;
    const active = this.active;
    const createdAts = this.createdAts;
    const indexIds = this.indexIds;
    const blockIds = this.blockIds;
    const sessionIds = this.sessionIds;
    const excludeBlocks = opts.excludeBlockIds && opts.excludeBlockIds.size ? opts.excludeBlockIds : null;
    const excludeSession = opts.excludeSessionId || '';
    const dateFromTs = opts.dateFromTs && opts.dateFromTs > 0 ? opts.dateFromTs : 0;
    const dateToTs = opts.dateToTs && opts.dateToTs > 0 ? opts.dateToTs : 0;
    const minSim = opts.minSim;

    const candidates: Array<{ indexId: string; blockId: string; sessionId: string; sim: number }> = [];
    for (let i = 0; i < this.count; i += 1) {
      if (active[i] === 0) continue;
      if (excludeBlocks && excludeBlocks.has(blockIds[i])) continue;
      if (excludeSession && sessionIds[i] === excludeSession) continue;
      if (allowedSessions && !allowedSessions.has(sessionIds[i])) continue;
      if (dateFromTs || dateToTs) {
        const ts = createdAts[i];
        if (dateFromTs && ts > 0 && ts < dateFromTs) continue;
        if (dateToTs && ts > 0 && ts > dateToTs) continue;
      }
      const sim = dotInt8Slab(qI8, qScale, data, i * dim, dim, scales[i]);
      if (sim >= minSim) {
        candidates.push({ indexId: indexIds[i], blockId: blockIds[i], sessionId: sessionIds[i], sim });
      }
    }

    if (!candidates.length) return [];
    candidates.sort((a, b) => b.sim - a.sim);

    const maxPerSession = opts.maxPerSession ?? 0;
    if (maxPerSession <= 0) return candidates.slice(0, opts.topK);

    const out: Array<{ indexId: string; blockId: string; sessionId: string; sim: number }> = [];
    const perSess = new Map<string, number>();
    for (const c of candidates) {
      const used = perSess.get(c.sessionId) || 0;
      if (used >= maxPerSession) continue;
      perSess.set(c.sessionId, used + 1);
      out.push(c);
      if (out.length >= opts.topK) break;
    }
    return out;
  }

  getStats() {
    return {
      count: this.count,
      dim: this.dim,
      bytesUsed: this.data.byteLength + this.scales.byteLength + this.active.byteLength + this.createdAts.byteLength,
    };
  }
}

class PartitionedVectorSlab {
  private dbRef: object | null = null;
  private modelKey = '';
  private loaded = false;
  readonly contentSlab = new SingleKindSlab();
  readonly triggerSlab = new SingleKindSlab();

  reset(): void {
    this.dbRef = null;
    this.modelKey = '';
    this.loaded = false;
    this.contentSlab.reset();
    this.triggerSlab.reset();
  }

  private pick(kind: VectorSlabKind): SingleKindSlab {
    return kind === 'trigger' ? this.triggerSlab : this.contentSlab;
  }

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

    const storedModel = getStoredVecModel();
    if (storedModel && storedModel !== modelKey) {
      // Embedding model changed: wait for vector backfill to refill for the new model.
      return;
    }

    let rows: SlabRawRow[] = [];
    if (db.kind === 'sqlite' && db.queryRaw) {
      rows = db.queryRaw(
        "SELECT id, blockId, sessionId, kind, isActive, vec, createdAt FROM memoryIndex WHERE kind IN ('content', 'trigger') AND vec IS NOT NULL",
      ) as SlabRawRow[];
    } else {
      const all = (db.all('memoryIndex') as Array<Record<string, unknown>>) || [];
      rows = all
        .filter((r) => (r.kind === 'content' || r.kind === 'trigger') && !!r.vec)
        .map((r) => ({
          id: String(r.id),
          blockId: String(r.blockId),
          sessionId: String(r.sessionId),
          kind: String(r.kind),
          isActive: r.isActive === 0 || r.isActive === false ? 0 : 1,
          vec: r.vec,
          createdAt: Number(r.createdAt || 0) || 0,
        }));
    }

    for (const r of rows) {
      const decoded = unpackInt8Vec(r.vec);
      if (!decoded) continue;
      const slab = r.kind === 'trigger' ? this.triggerSlab : this.contentSlab;
      slab.writeSlot(
        r.id,
        r.blockId,
        r.sessionId,
        Number(r.createdAt || 0) || 0,
        r.isActive === 0 || r.isActive === false ? 0 : 1,
        decoded.i8,
        decoded.scale,
      );
    }
  }

  upsertSlot(rec: {
    indexId: string;
    blockId: string;
    sessionId: string;
    kind: VectorSlabKind;
    createdAt: number;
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
    this.pick(rec.kind).writeSlot(
      rec.indexId,
      rec.blockId,
      rec.sessionId,
      Number(rec.createdAt || 0) || 0,
      rec.isActive ? 1 : 0,
      rec.i8,
      rec.scale,
    );
  }

  removeSlot(indexId: string, kind?: VectorSlabKind): void {
    if (!this.loaded) return;
    if (kind) {
      this.pick(kind).removeSlot(indexId);
    } else {
      this.contentSlab.removeSlot(indexId);
      this.triggerSlab.removeSlot(indexId);
    }
  }

  removeByBlockId(blockId: string, kind?: VectorSlabKind): void {
    if (!this.loaded) return;
    if (kind) {
      this.pick(kind).removeByBlockId(blockId);
    } else {
      this.contentSlab.removeByBlockId(blockId);
      this.triggerSlab.removeByBlockId(blockId);
    }
  }

  removeSession(sessionId: string): void {
    if (!this.loaded) return;
    this.contentSlab.removeSession(sessionId);
    this.triggerSlab.removeSession(sessionId);
  }

  rebindBlockId(oldBlockId: string, newBlockId: string): void {
    if (!this.loaded) return;
    this.contentSlab.rebindBlockId(oldBlockId, newBlockId);
    this.triggerSlab.rebindBlockId(oldBlockId, newBlockId);
  }

  setBlockActive(blockId: string, contentActive: boolean, triggerActive: boolean): void {
    if (!this.loaded) return;
    this.contentSlab.setBlockActive(blockId, contentActive);
    this.triggerSlab.setBlockActive(blockId, triggerActive);
  }

  searchTopK(
    queryVec: Float32Array,
    opts: {
      kind: VectorSlabKind;
      modelKey: string;
      topK: number;
      minSim: number;
      excludeBlockIds?: ReadonlySet<string> | null;
      excludeSessionId?: string | null;
      allowedSessionIds?: ReadonlySet<string> | null;
      dateFromTs?: number | null;
      dateToTs?: number | null;
      maxPerSession?: number;
    },
  ): Array<{ indexId: string; blockId: string; sessionId: string; sim: number }> {
    this.ensureLoaded(opts.modelKey);
    return this.pick(opts.kind).searchTopK(queryVec, opts);
  }

  getStats() {
    const c = this.contentSlab.getStats();
    const t = this.triggerSlab.getStats();
    return {
      loaded: this.loaded,
      modelKey: this.modelKey,
      count: c.count + t.count,
      contentCount: c.count,
      triggerCount: t.count,
      dim: c.dim || t.dim,
      bytesUsed: c.bytesUsed + t.bytesUsed,
    };
  }
}

export const vectorSlab = new PartitionedVectorSlab();
