/**
 * Zero-dependency standalone Node 22+ SQLite runtime for `memory-manage`.
 * Allows running the entire 4-tier memory engine (L0/L1/L2/L3 + FTS5 + Int8 VectorSlab + Pure Librarian)
 * completely outside any host application (e.g. CLI tools, MCP servers, or LongMemEval v1/v2 benchmarks).
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { configureMemoryHost, type MemoryDb, type MemoryHost, type MemoryRuntimeConfig, type Where } from './host.js';
import { cancelScheduledVectorBackfill, initSearchIndex } from './search-index.js';
import { clearProfileExtractionTimers } from './user-profile.js';
import { clearFeedbackLearnerState } from './feedback-learner.js';
import { vectorSlab } from './vector-slab.js';
import type { ChatNode, SessionChangeEvent, SessionTree } from './types.js';

interface TableDef {
  pk: string;
  columns: Record<string, 'text' | 'int' | 'real' | 'bool' | 'json' | 'blob'>;
}

const STANDALONE_TABLES: Record<string, TableDef> = {
  meta: { pk: 'key', columns: { key: 'text', value: 'text' } },
  sessions: {
    pk: 'id',
    columns: {
      id: 'text', title: 'text', model: 'text', createdAt: 'int', updatedAt: 'int',
      leafId: 'text', hermesId: 'text', hermesGen: 'int', deepSeedPending: 'bool',
    },
  },
  nodes: {
    pk: 'id',
    columns: {
      id: 'text', sessionId: 'text', parentId: 'text', role: 'text', content: 'text',
      reasoning: 'text', model: 'text', createdAt: 'int', deep: 'bool', artifactHtml: 'text',
      tools: 'json', files: 'json', annotations: 'json', serverCalls: 'json', usage: 'json',
    },
  },
  memoryCheckpoints: {
    pk: 'id',
    columns: {
      id: 'text', sessionId: 'text', watermarkNodeId: 'text', memory: 'json', trigger: 'text',
      beforeTokens: 'int', afterTokens: 'int', compactedCount: 'int', createdAt: 'int', updatedAt: 'int',
    },
  },
  blocks: {
    pk: 'id',
    columns: {
      id: 'text', sessionId: 'text', userNodeId: 'text', assistantNodeId: 'text', turnIndex: 'int',
      isActive: 'bool', hasDetails: 'bool', detailSummary: 'text',
      utilityBias: 'real', utilityCount: 'int', hubNoiseCount: 'int', lastHelpfulAt: 'int',
      supersededByBlockId: 'text',
      createdAt: 'int', updatedAt: 'int',
    },
  },
  blockDetails: {
    pk: 'id',
    columns: {
      id: 'text', sessionId: 'text', blockId: 'text', nodeId: 'text', kind: 'text', toolName: 'text',
      title: 'text', filePath: 'text', bytes: 'int', sourceCreatedAt: 'int', createdAt: 'int',
    },
  },
  searchChunks: {
    pk: 'id',
    columns: {
      id: 'text', sessionId: 'text', nodeId: 'text', blockId: 'text', turnIndex: 'int', sliceType: 'text',
      kind: 'text', role: 'text', title: 'text', section: 'text', chunkIndex: 'int', sourceCreatedAt: 'int',
      isActive: 'bool', content: 'text', tokens: 'text', contentHash: 'text', vecModel: 'text',
      vecDim: 'int', vecCodec: 'text', vecScale: 'real', vec: 'blob', updatedAt: 'int',
    },
  },
  userProfileFacts: {
    pk: 'id',
    columns: {
      id: 'text', category: 'text', fact: 'text', sourceSessionId: 'text', sourceBlockId: 'text',
      pinned: 'bool', confidence: 'real',
      status: 'text', supersededBy: 'text', historyJson: 'json',
      utilityBias: 'real', utilityCount: 'int', helpfulCount: 'int', lastHelpfulAt: 'int',
      vecModel: 'text', vecDim: 'int', vecCodec: 'text',
      vecScale: 'real', vec: 'blob', createdAt: 'int', updatedAt: 'int',
    },
  },
};

function ident(name: string): string {
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) throw new Error(`memory-manage: invalid identifier ${name}`);
  return name;
}

function sqlType(t: string): string {
  if (t === 'int' || t === 'bool') return 'INTEGER';
  if (t === 'real') return 'REAL';
  if (t === 'blob') return 'BLOB';
  return 'TEXT';
}

function encodeCell(type: string, value: unknown): string | number | Uint8Array | null {
  if (value === undefined || value === null) return null;
  if (type === 'blob') {
    if (value instanceof Uint8Array) return value;
    if (ArrayBuffer.isView(value)) return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
    if (typeof value === 'string') return Buffer.from(value, 'base64');
    return null;
  }
  if (type === 'json') return typeof value === 'string' ? value : JSON.stringify(value);
  if (type === 'bool') return value ? 1 : 0;
  if (type === 'int' || type === 'real') return Number(value);
  return String(value);
}

function decodeCell(type: string, value: unknown): unknown {
  if (value === undefined || value === null) return null;
  if (type === 'blob') {
    if (value instanceof Uint8Array) return value;
    if (ArrayBuffer.isView(value)) return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
    if (typeof value === 'string') return new Uint8Array(Buffer.from(value, 'base64'));
    return null;
  }
  if (type === 'json') {
    if (typeof value !== 'string') return value;
    try { return JSON.parse(value); } catch { return null; }
  }
  if (type === 'bool') return value === 1 || value === true || value === '1';
  if (type === 'int' || type === 'real') return Number(value);
  return String(value);
}

function openStandaloneSqlite(dbFile: string): MemoryDb {
  fs.mkdirSync(path.dirname(dbFile), { recursive: true });
  const req = createRequire(import.meta.url);
  const sqlite = req('node:sqlite') as { DatabaseSync: new (file: string) => any };
  const raw = new sqlite.DatabaseSync(dbFile);
  raw.exec('PRAGMA journal_mode = WAL');
  raw.exec('PRAGMA foreign_keys = ON');
  raw.exec('PRAGMA synchronous = NORMAL');

  for (const [table, def] of Object.entries(STANDALONE_TABLES)) {
    const cols = Object.entries(def.columns)
      .map(([c, t]) => `${ident(c)} ${sqlType(t)}${c === def.pk ? ' PRIMARY KEY' : ''}`);
    raw.exec(`CREATE TABLE IF NOT EXISTS ${ident(table)} (${cols.join(', ')})`);
    // 幂等补齐既有老库（如 v6 缓存）缺失的新增列，零重算、零数据丢失
    const existingCols = new Set(
      (raw.prepare(`PRAGMA table_info(${ident(table)})`).all() as Array<{ name?: string }>)
        .map((r) => String(r.name || '')),
    );
    for (const [c, t] of Object.entries(def.columns)) {
      if (!existingCols.has(c)) {
        raw.exec(`ALTER TABLE ${ident(table)} ADD COLUMN ${ident(c)} ${sqlType(t)}`);
      }
    }
  }
  raw.exec("UPDATE userProfileFacts SET status = 'active' WHERE status IS NULL");
  raw.exec('CREATE INDEX IF NOT EXISTS userProfileFacts_status ON userProfileFacts (status)');
  raw.exec('CREATE INDEX IF NOT EXISTS searchChunks_sessionId ON searchChunks (sessionId)');
  raw.exec('CREATE INDEX IF NOT EXISTS searchChunks_nodeId ON searchChunks (nodeId)');
  raw.exec('CREATE INDEX IF NOT EXISTS searchChunks_blockId ON searchChunks (blockId)');
  raw.exec('CREATE INDEX IF NOT EXISTS searchChunks_vecModel ON searchChunks (vecModel)');
  raw.exec('CREATE INDEX IF NOT EXISTS blocks_sessionId ON blocks (sessionId)');
  raw.exec('CREATE INDEX IF NOT EXISTS blockDetails_blockId ON blockDetails (blockId)');
  raw.exec('CREATE INDEX IF NOT EXISTS blockDetails_sessionId ON blockDetails (sessionId)');
  raw.exec('CREATE INDEX IF NOT EXISTS nodes_sessionId ON nodes (sessionId)');
  raw.exec('CREATE INDEX IF NOT EXISTS memoryCheckpoints_sessionId ON memoryCheckpoints (sessionId)');
  raw.exec(
    "CREATE VIRTUAL TABLE IF NOT EXISTS search_fts USING fts5(chunk_id UNINDEXED, session_id UNINDEXED, title_tok, content_tok, tokenize='unicode61 remove_diacritics 2')",
  );
  raw.exec(
    "CREATE VIRTUAL TABLE IF NOT EXISTS detail_fts USING fts5(detail_id UNINDEXED, session_id UNINDEXED, block_id UNINDEXED, kind UNINDEXED, tool_name UNINDEXED, title_tok, delta_tok, body_tok, tokenize='unicode61 remove_diacritics 2')",
  );

  let txDepth = 0;
  let txPoisoned = false;
  const encodeRow = (table: string, row: Record<string, unknown>) => {
    const cols = STANDALONE_TABLES[table].columns;
    const out: Record<string, unknown> = {};
    for (const [k, t] of Object.entries(cols)) out[k] = row[k] === undefined ? null : encodeCell(t, row[k]);
    return out;
  };
  const decodeRow = (table: string, row: Record<string, unknown> | null | undefined) => {
    if (!row) return null;
    const cols = STANDALONE_TABLES[table].columns;
    const out: Record<string, unknown> = {};
    for (const [k, t] of Object.entries(cols)) {
      if (!(k in row)) continue;
      const v = decodeCell(t, row[k]);
      if (v !== null) out[k] = v;
    }
    return out;
  };
  const whereSql = (table: string, where?: Where) => {
    const keys = Object.keys(where || {});
    if (!keys.length) return { sql: '', values: [] as unknown[] };
    const cols = STANDALONE_TABLES[table]?.columns || {};
    return {
      sql: ' WHERE ' + keys.map((k) => `${ident(k)} IS ?`).join(' AND '),
      values: keys.map((k) => {
        const v = where?.[k];
        if (v === undefined || v === null) return null;
        const colType = cols[k];
        return colType ? encodeCell(colType, v) : v;
      }),
    };
  };

  return {
    kind: 'sqlite',
    file: dbFile,
    exec(sql: string) { raw.exec(sql); },
    transaction<T>(fn: () => T): T {
      const outermost = txDepth === 0;
      if (outermost) {
        txPoisoned = false;
        raw.exec('BEGIN');
      }
      txDepth += 1;
      try {
        const res = fn();
        txDepth -= 1;
        if (outermost) {
          if (txPoisoned) {
            try { raw.exec('ROLLBACK'); } catch { /* ignore */ }
            txPoisoned = false;
            throw new Error('memory-manage: transaction rolled back due to failed nested transaction');
          }
          raw.exec('COMMIT');
        }
        return res;
      } catch (err) {
        txDepth -= 1;
        txPoisoned = true;
        if (outermost) {
          try { raw.exec('ROLLBACK'); } catch { /* ignore */ }
          txPoisoned = false;
        }
        throw err;
      }
    },
    insert(table: string, row: Record<string, unknown>) {
      const cols = Object.keys(STANDALONE_TABLES[table].columns);
      const enc = encodeRow(table, row);
      const ph = cols.map(() => '?').join(', ');
      raw.prepare(`INSERT INTO ${ident(table)} (${cols.map(ident).join(', ')}) VALUES (${ph})`)
        .run(...cols.map((c) => enc[c] ?? null));
    },
    upsert(table: string, row: Record<string, unknown>) {
      const cols = Object.keys(STANDALONE_TABLES[table].columns);
      const pk = STANDALONE_TABLES[table].pk;
      const nonPk = cols.filter((c) => c !== pk);
      const enc = encodeRow(table, row);
      const ph = cols.map(() => '?').join(', ');
      raw.prepare(
        `INSERT INTO ${ident(table)} (${cols.map(ident).join(', ')}) VALUES (${ph}) ` +
        `ON CONFLICT(${ident(pk)}) DO UPDATE SET ${nonPk.map((c) => `${ident(c)} = excluded.${ident(c)}`).join(', ')}`,
      ).run(...cols.map((c) => enc[c] ?? null));
    },
    update(table: string, where: Where, patch: Record<string, unknown>) {
      const keys = Object.keys(patch).filter((k) => STANDALONE_TABLES[table].columns[k]);
      if (!keys.length) return;
      const enc = encodeRow(table, patch);
      const w = whereSql(table, where);
      raw.prepare(`UPDATE ${ident(table)} SET ${keys.map((k) => `${ident(k)} = ?`).join(', ')}${w.sql}`)
        .run(...keys.map((k) => enc[k] ?? null), ...w.values);
    },
    delete(table: string, where: Where) {
      const w = whereSql(table, where);
      raw.prepare(`DELETE FROM ${ident(table)}${w.sql}`).run(...w.values);
    },
    deleteAll(table: string) { raw.exec(`DELETE FROM ${ident(table)}`); },
    get(table: string, where: Where) {
      const w = whereSql(table, where);
      return decodeRow(table, raw.prepare(`SELECT * FROM ${ident(table)}${w.sql} LIMIT 1`).get(...w.values));
    },
    all(table: string, where?: Where) {
      const w = whereSql(table, where);
      return raw.prepare(`SELECT * FROM ${ident(table)}${w.sql}`).all(...w.values)
        .map((r: Record<string, unknown>) => decodeRow(table, r));
    },
    queryRaw(sql: string, ...params: unknown[]) { return raw.prepare(sql).all(...params); },
    runRaw(sql: string, ...params: unknown[]) { raw.prepare(sql).run(...params); },
    close() { raw.close(); },
  };
}

export interface StandaloneMemoryRuntime {
  db: MemoryDb;
  dataDir: string;
  detailsDir: string;
  setConfig(patch: Partial<MemoryRuntimeConfig>): void;
  createSession(opts?: { id?: string; title?: string; model?: string; createdAt?: number }): SessionTree;
  addNode(sessionId: string, node: Omit<ChatNode, 'id' | 'createdAt'> & { id?: string; createdAt?: number }): ChatNode;
  setLeaf(sessionId: string, leafId: string | null): SessionTree | null;
  deleteSession(sessionId: string): boolean;
  getSession(sessionId: string): SessionTree | null;
  pathOf(session: SessionTree, upToId?: string | null): ChatNode[];
  close(): void;
}

/** Open a self-contained SQLite-backed memory engine (zero host dependencies). */
export function openStandaloneMemory(opts: {
  dataDir: string;
  config?: MemoryRuntimeConfig;
  onUsage?: MemoryHost['recordUsage'];
}): StandaloneMemoryRuntime {
  const dataDir = path.resolve(opts.dataDir);
  const detailsDir = path.join(dataDir, 'details');
  const db = openStandaloneSqlite(path.join(dataDir, 'memory.db'));
  let runtimeCfg: MemoryRuntimeConfig = { ...(opts.config || {}) };

  const sessions = new Map<string, SessionTree>();
  const changeHooks: Array<(evt: SessionChangeEvent) => void> = [];
  const emitChange = (evt: SessionChangeEvent) => {
    for (const fn of changeHooks) {
      try { fn(evt); } catch { /* ignore */ }
    }
  };

  // Load persisted sessions on open
  const sessRows = (db.all('sessions') as Array<Record<string, unknown>>) || [];
  const nodeRows = (db.all('nodes') as Array<Record<string, unknown>>) || [];
  const nodesBySid = new Map<string, ChatNode[]>();
  for (const r of nodeRows) {
    const sid = String(r.sessionId || '');
    if (!sid) continue;
    let arr = nodesBySid.get(sid);
    if (!arr) { arr = []; nodesBySid.set(sid, arr); }
    arr.push(r as unknown as ChatNode);
  }
  for (const s of sessRows) {
    const sid = String(s.id || '');
    if (!sid) continue;
    sessions.set(sid, {
      id: sid,
      title: String(s.title || '新对话'),
      model: String(s.model || 'default'),
      createdAt: Number(s.createdAt || 0) || Date.now(),
      updatedAt: Number(s.updatedAt || s.createdAt || 0) || Date.now(),
      leafId: s.leafId ? String(s.leafId) : null,
      nodes: nodesBySid.get(sid) || [],
    });
  }

  const pathOf = (session: SessionTree, upToId?: string | null): ChatNode[] => {
    const leaf = upToId !== undefined ? upToId : session.leafId;
    if (!leaf) return [];
    const byId = new Map(session.nodes.map((n) => [n.id, n]));
    const out: ChatNode[] = [];
    const seen = new Set<string>();
    let cur = byId.get(leaf) || null;
    while (cur && !seen.has(cur.id)) {
      seen.add(cur.id);
      out.push(cur);
      cur = cur.parentId ? (byId.get(cur.parentId) || null) : null;
    }
    return out.reverse();
  };

  cancelScheduledVectorBackfill();
  clearProfileExtractionTimers();
  clearFeedbackLearnerState();
  vectorSlab.reset();

  configureMemoryHost({
    getDb: () => db,
    getDetailsDir: () => detailsDir,
    getConfig: () => runtimeCfg,
    getSession: (id) => sessions.get(id) || null,
    listSessionHeads: () => [...sessions.values()].map((s) => ({ id: s.id, title: s.title, updatedAt: s.updatedAt })),
    exportSessions: () => [...sessions.values()],
    pathOf,
    updateSession: (id, patch) => {
      const s = sessions.get(id);
      if (!s) return null;
      const allowedKeys = ['title', 'model', 'leafId', 'hermesId', 'hermesGen', 'deepSeedPending', 'updatedAt'] as const;
      const dbPatch: Record<string, unknown> = {};
      for (const k of allowedKeys) {
        if (k in patch && patch[k] !== undefined) dbPatch[k] = patch[k];
      }
      if (!Object.keys(dbPatch).length) return s;
      if (dbPatch.updatedAt === undefined) dbPatch.updatedAt = Date.now();
      const prevTitle = s.title;
      db.update('sessions', { id }, dbPatch);
      if (typeof dbPatch.title === 'string') s.title = dbPatch.title;
      if (typeof dbPatch.model === 'string') s.model = dbPatch.model;
      if ('leafId' in dbPatch) s.leafId = dbPatch.leafId ? String(dbPatch.leafId) : null;
      if ('hermesId' in dbPatch) s.hermesId = dbPatch.hermesId ? String(dbPatch.hermesId) : null;
      if ('hermesGen' in dbPatch) s.hermesGen = dbPatch.hermesGen !== null ? Number(dbPatch.hermesGen) : null;
      if ('deepSeedPending' in dbPatch) s.deepSeedPending = Boolean(dbPatch.deepSeedPending);
      if (typeof dbPatch.updatedAt === 'number') s.updatedAt = dbPatch.updatedAt;
      if (typeof dbPatch.title === 'string' && dbPatch.title !== prevTitle) {
        emitChange({ type: 'title_updated', sessionId: id, title: s.title });
      }
      return s;
    },
    onSessionChange: (fn) => { changeHooks.push(fn); },
    ...(opts.onUsage ? { recordUsage: opts.onUsage } : {}),
  });

  initSearchIndex();

  return {
    db,
    dataDir,
    detailsDir,
    setConfig(patch) {
      runtimeCfg = { ...runtimeCfg, ...patch };
    },
    createSession(o = {}) {
      const now = o.createdAt ?? Date.now();
      const s: SessionTree = {
        id: o.id || `s-${crypto.randomBytes(6).toString('hex')}`,
        title: o.title || '新对话',
        model: o.model || 'default',
        createdAt: now,
        updatedAt: now,
        leafId: null,
        nodes: [],
      };
      sessions.set(s.id, s);
      db.upsert('sessions', {
        id: s.id, title: s.title, model: s.model, createdAt: s.createdAt, updatedAt: s.updatedAt, leafId: null,
      });
      return s;
    },
    addNode(sessionId, input) {
      const s = sessions.get(sessionId);
      if (!s) throw new Error(`Session not found: ${sessionId}`);
      const node: ChatNode = {
        ...input,
        id: input.id || `n-${crypto.randomBytes(6).toString('hex')}`,
        parentId: input.parentId ?? null,
        createdAt: input.createdAt ?? Date.now(),
      };
      const nextUpdatedAt = Math.max(s.updatedAt, node.createdAt);
      db.transaction(() => {
        db.upsert('nodes', { ...node, sessionId });
        db.update('sessions', { id: sessionId }, { leafId: node.id, updatedAt: nextUpdatedAt });
      });
      const existingIdx = s.nodes.findIndex((n) => n.id === node.id);
      if (existingIdx >= 0) s.nodes[existingIdx] = node;
      else s.nodes.push(node);
      s.leafId = node.id;
      s.updatedAt = nextUpdatedAt;
      emitChange({ type: 'node_upsert', sessionId, title: s.title, node });
      return node;
    },
    setLeaf(sessionId, leafId) {
      const s = sessions.get(sessionId);
      if (!s) return null;
      const prev = s.leafId;
      s.leafId = leafId;
      s.updatedAt = Date.now();
      db.update('sessions', { id: sessionId }, { leafId, updatedAt: s.updatedAt });
      if (prev !== leafId) emitChange({ type: 'branch_changed', sessionId });
      return s;
    },
    deleteSession(sessionId) {
      if (!sessions.delete(sessionId)) return false;
      db.transaction(() => {
        db.delete('nodes', { sessionId });
        db.delete('memoryCheckpoints', { sessionId });
        db.delete('blockDetails', { sessionId });
        db.delete('blocks', { sessionId });
        db.delete('sessions', { id: sessionId });
      });
      emitChange({ type: 'session_deleted', sessionId });
      return true;
    },
    getSession: (id) => sessions.get(id) || null,
    pathOf,
    close() {
      cancelScheduledVectorBackfill();
      clearProfileExtractionTimers();
      vectorSlab.reset();
      db.close();
    },
  };
}
