/**
 * Zero-dependency standalone Node 22+ SQLite runtime for `memory-manage` v2 (CONTRACT-V2).
 *
 * Creates the 4 core memory tables (`blocks`, `memoryIndex`, `blockAttachments`, `turnRecalls`)
 * alongside host-standard `sessions`, `nodes`, `memoryCheckpoints`, and `meta`.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { configureMemoryHost, type MemoryDb, type MemoryHost, type MemoryRuntimeConfig, type Where } from './host.js';
import { cancelScheduledVectorBackfill, initSearchIndex, invalidateEntityDictionary } from './search-index.js';
import { clearStructExtractionTimers } from './struct-extractor.js';
import { clearQueryVectorCache } from './search.js';
import { cancelAutoRetrain, invalidateLearnerCache } from './neural-ranker.js';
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
      leafId: 'text',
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
  /* ---- Core 4 Memory Engine Tables (28 columns total) ---- */
  blocks: {
    pk: 'id',
    columns: {
      id: 'text', sessionId: 'text', userNodeId: 'text', assistantNodeId: 'text',
      isActive: 'bool', supersededBy: 'text', indexed: 'int', createdAt: 'int',
    },
  },
  memoryIndex: {
    pk: 'id',
    columns: {
      id: 'text', blockId: 'text', sessionId: 'text', kind: 'text',
      text: 'text', isActive: 'bool', vec: 'blob', createdAt: 'int',
    },
  },
  blockAttachments: {
    pk: 'id',
    columns: {
      id: 'text', sessionId: 'text', blockId: 'text', kind: 'text',
      title: 'text', filePath: 'text', bytes: 'int', createdAt: 'int',
    },
  },
  turnRecalls: {
    pk: 'userNodeId',
    columns: {
      userNodeId: 'text', sessionId: 'text', blockIdsJson: 'text', payloadJson: 'text',
    },
  },
  /* ---- v2.1 Continual Learning Table ---- */
  memoryFeedback: {
    pk: 'id',
    columns: {
      id: 'text', userNodeId: 'text', sessionId: 'text', blockId: 'text',
      queryText: 'text', qVec: 'blob', featuresJson: 'text', baseScore: 'real',
      label: 'int', reason: 'text', wasMissed: 'bool', createdAt: 'int', labeledAt: 'int',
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

  raw.exec('CREATE INDEX IF NOT EXISTS idx_blocks_session_active ON blocks (sessionId, isActive, createdAt)');
  raw.exec('CREATE INDEX IF NOT EXISTS idx_blocks_extract_queue ON blocks (indexed, isActive, createdAt)');
  raw.exec('CREATE INDEX IF NOT EXISTS idx_memoryIndex_entity ON memoryIndex (kind, text, isActive, createdAt DESC)');
  raw.exec('CREATE INDEX IF NOT EXISTS idx_memoryIndex_block ON memoryIndex (blockId)');
  raw.exec('CREATE INDEX IF NOT EXISTS idx_blockAttachments_block ON blockAttachments (blockId)');
  raw.exec('CREATE INDEX IF NOT EXISTS idx_turnRecalls_session ON turnRecalls (sessionId)');
  raw.exec('CREATE INDEX IF NOT EXISTS idx_memoryFeedback_userNode ON memoryFeedback (userNodeId)');
  raw.exec('CREATE INDEX IF NOT EXISTS idx_memoryFeedback_block ON memoryFeedback (blockId)');
  raw.exec('CREATE INDEX IF NOT EXISTS idx_memoryFeedback_session ON memoryFeedback (sessionId)');
  raw.exec('CREATE INDEX IF NOT EXISTS idx_memoryFeedback_labeledAt ON memoryFeedback (labeledAt)');

  const encodeRow = (table: string, row: Record<string, unknown>) => {
    const cols = STANDALONE_TABLES[table].columns;
    const out: Record<string, unknown> = {};
    for (const [k, t] of Object.entries(cols)) {
      out[k] = row[k] === undefined ? null : encodeCell(t, row[k]);
    }
    return out;
  };
  const decodeRow = (table: string, row: Record<string, unknown> | undefined) => {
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
  const whereClause = (table: string, where?: Where) => {
    const entries = Object.entries(where || {});
    if (!entries.length) return { sql: '', vals: [] as unknown[] };
    const cols = STANDALONE_TABLES[table].columns;
    const parts: string[] = [];
    const vals: unknown[] = [];
    for (const [k, v] of entries) {
      if (v === null) parts.push(`${ident(k)} IS NULL`);
      else {
        parts.push(`${ident(k)} = ?`);
        vals.push(encodeCell(cols[k] || 'text', v));
      }
    }
    return { sql: ` WHERE ${parts.join(' AND ')}`, vals };
  };

  let txDepth = 0;
  let txPoisoned = false;
  const db: MemoryDb = {
    kind: 'sqlite',
    file: dbFile,
    exec(sql: string) { raw.exec(sql); },
    transaction<T>(fn: () => T): T {
      const outer = txDepth === 0;
      if (outer) {
        txPoisoned = false;
        raw.exec('BEGIN IMMEDIATE');
      }
      txDepth += 1;
      try {
        const res = fn();
        txDepth -= 1;
        if (outer) {
          if (txPoisoned) {
            raw.exec('ROLLBACK');
            throw new Error('memory-manage: transaction poisoned by an inner failure');
          }
          raw.exec('COMMIT');
        }
        return res;
      } catch (err) {
        txDepth -= 1;
        if (outer) {
          try { raw.exec('ROLLBACK'); } catch { /* ignore */ }
        } else {
          txPoisoned = true;
        }
        throw err;
      }
    },
    insert(table, row) {
      const enc = encodeRow(table, row);
      const keys = Object.keys(enc);
      const sql = `INSERT INTO ${ident(table)} (${keys.map(ident).join(', ')}) VALUES (${keys.map(() => '?').join(', ')})`;
      raw.prepare(sql).run(...keys.map((k) => enc[k]));
    },
    upsert(table, row) {
      const enc = encodeRow(table, row);
      const pk = STANDALONE_TABLES[table].pk;
      const keys = Object.keys(enc);
      const updates = keys.filter((k) => k !== pk).map((k) => `${ident(k)} = excluded.${ident(k)}`).join(', ');
      const sql = updates
        ? `INSERT INTO ${ident(table)} (${keys.map(ident).join(', ')}) VALUES (${keys.map(() => '?').join(', ')}) ON CONFLICT(${ident(pk)}) DO UPDATE SET ${updates}`
        : `INSERT OR IGNORE INTO ${ident(table)} (${keys.map(ident).join(', ')}) VALUES (${keys.map(() => '?').join(', ')})`;
      raw.prepare(sql).run(...keys.map((k) => enc[k]));
    },
    update(table, where, patch) {
      const cols = STANDALONE_TABLES[table].columns;
      const entries = Object.entries(patch).filter(([, v]) => v !== undefined);
      if (!entries.length) return;
      const sets = entries.map(([k]) => `${ident(k)} = ?`).join(', ');
      const setVals = entries.map(([k, v]) => encodeCell(cols[k] || 'text', v));
      const { sql: wSql, vals: wVals } = whereClause(table, where);
      raw.prepare(`UPDATE ${ident(table)} SET ${sets}${wSql}`).run(...setVals, ...wVals);
    },
    delete(table, where) {
      const { sql: wSql, vals } = whereClause(table, where);
      raw.prepare(`DELETE FROM ${ident(table)}${wSql}`).run(...vals);
    },
    deleteAll(table) {
      raw.prepare(`DELETE FROM ${ident(table)}`).run();
    },
    get(table, where) {
      const { sql: wSql, vals } = whereClause(table, where);
      return decodeRow(table, raw.prepare(`SELECT * FROM ${ident(table)}${wSql} LIMIT 1`).get(...vals));
    },
    all(table, where) {
      const { sql: wSql, vals } = whereClause(table, where);
      return (raw.prepare(`SELECT * FROM ${ident(table)}${wSql}`).all(...vals) as Record<string, unknown>[])
        .map((r) => decodeRow(table, r))
        .filter(Boolean);
    },
    queryRaw(sql: string, ...params: unknown[]) {
      return raw.prepare(sql).all(...params) as unknown[];
    },
    runRaw(sql: string, ...params: unknown[]) {
      raw.prepare(sql).run(...params);
    },
    close() {
      raw.close();
    },
  };
  return db;
}

export interface StandaloneMemoryRuntime {
  db: MemoryDb;
  host: MemoryHost;
  dataDir: string;
  createSession(opts?: { id?: string; title?: string; model?: string; createdAt?: number }): SessionTree;
  appendMessage(
    sessionId: string,
    msg: {
      id?: string;
      parentId?: string | null;
      role: 'user' | 'assistant';
      content: string;
      reasoning?: string | null;
      files?: object[] | null;
      createdAt?: number;
    },
  ): ChatNode;
  setLeaf(sessionId: string, leafId: string | null): SessionTree | null;
  truncateFrom(sessionId: string, nodeId: string): ChatNode[];
  deleteSession(sessionId: string): boolean;
  getSession(sessionId: string): SessionTree | null;
  listSessions(): SessionTree[];
  updateConfig(patch: Partial<MemoryRuntimeConfig>): void;
  close(): void;
}

/**
 * Bootstrap a self-contained SQLite memory-manage v2 runtime in `dataDir`.
 */
export function openStandaloneMemory(opts: {
  dataDir: string;
  dbFile?: string;
  config?: MemoryRuntimeConfig;
}): StandaloneMemoryRuntime {
  const dataDir = path.resolve(opts.dataDir);
  const dbFile = opts.dbFile ? path.resolve(opts.dbFile) : path.join(dataDir, 'memory.db');
  const detailsDir = path.join(dataDir, 'details');
  fs.mkdirSync(detailsDir, { recursive: true });

  const db = openStandaloneSqlite(dbFile);
  let runtimeConfig: MemoryRuntimeConfig = { ...(opts.config || {}) };
  const sessions = new Map<string, SessionTree>();
  const changeListeners: Array<(evt: SessionChangeEvent) => void> = [];
  const dropListeners: Array<(sessionId: string) => void> = [];

  for (const sRow of db.all('sessions') as Array<Record<string, unknown>>) {
    const id = String(sRow.id);
    const nodes = (db.all('nodes', { sessionId: id }) as ChatNode[])
      .sort((a, b) => (a.createdAt || 0) - (b.createdAt || 0));
    sessions.set(id, {
      id,
      title: String(sRow.title || '新对话'),
      model: String(sRow.model || ''),
      createdAt: Number(sRow.createdAt || 0) || Date.now(),
      updatedAt: Number(sRow.updatedAt || 0) || Date.now(),
      leafId: sRow.leafId ? String(sRow.leafId) : null,
      nodes,
    });
  }

  const pathOfTree = (session: SessionTree, upToId?: string | null): ChatNode[] => {
    const targetId = upToId === undefined ? session.leafId : upToId;
    if (!targetId) return [];
    const byId = new Map<string, ChatNode>();
    for (const n of session.nodes) byId.set(n.id, n);
    const out: ChatNode[] = [];
    const seen = new Set<string>();
    let cur = byId.get(targetId) || null;
    while (cur && !seen.has(cur.id)) {
      seen.add(cur.id);
      out.push(cur);
      cur = cur.parentId ? (byId.get(cur.parentId) || null) : null;
    }
    return out.reverse();
  };

  const emitChange = (evt: SessionChangeEvent) => {
    for (const fn of changeListeners) {
      try { fn(evt); } catch { /* ignore */ }
    }
  };

  const host: MemoryHost = {
    getDb: () => db,
    inTx: <T>(fn: () => T) => db.transaction(fn),
    getDetailsDir: () => detailsDir,
    getConfig: () => runtimeConfig,
    getSession: (id: string) => sessions.get(id) || null,
    listSessionHeads: () =>
      [...sessions.values()]
        .map((s) => ({ id: s.id, title: s.title, updatedAt: s.updatedAt }))
        .sort((a, b) => b.updatedAt - a.updatedAt),
    exportSessions: () => [...sessions.values()],
    pathOf: pathOfTree,
    onSessionChange: (fn) => { changeListeners.push(fn); },
    onSessionDrop: (fn) => { dropListeners.push(fn); },
  };

  vectorSlab.reset();
  invalidateEntityDictionary();
  clearQueryVectorCache();
  configureMemoryHost(host);
  initSearchIndex();

  return {
    db,
    host,
    dataDir,
    createSession(sOpts = {}) {
      const id = sOpts.id || crypto.randomBytes(6).toString('hex');
      const now = sOpts.createdAt || Date.now();
      const s: SessionTree = {
        id,
        title: sOpts.title || '新对话',
        model: sOpts.model || '',
        createdAt: now,
        updatedAt: now,
        leafId: null,
        nodes: [],
      };
      db.upsert('sessions', {
        id: s.id, title: s.title, model: s.model, createdAt: s.createdAt, updatedAt: s.updatedAt, leafId: null,
      });
      sessions.set(id, s);
      return s;
    },
    appendMessage(sessionId, msg) {
      const s = sessions.get(sessionId);
      if (!s) throw new Error(`memory-manage: unknown session ${sessionId}`);
      const parentId = msg.parentId !== undefined ? msg.parentId : s.leafId;
      const node: ChatNode = {
        id: msg.id || crypto.randomBytes(6).toString('hex'),
        parentId: parentId || null,
        role: msg.role,
        content: msg.content,
        reasoning: msg.reasoning ?? null,
        files: msg.files ?? null,
        createdAt: msg.createdAt || Date.now(),
      };
      s.nodes.push(node);
      s.leafId = node.id;
      s.updatedAt = Math.max(s.updatedAt, node.createdAt);
      db.transaction(() => {
        db.upsert('nodes', {
          id: node.id,
          sessionId,
          parentId: node.parentId,
          role: node.role,
          content: node.content,
          reasoning: node.reasoning ?? null,
          files: node.files ?? null,
          createdAt: node.createdAt,
        });
        db.upsert('sessions', {
          id: s.id, title: s.title, model: s.model, createdAt: s.createdAt, updatedAt: s.updatedAt, leafId: s.leafId,
        });
      });
      emitChange({ type: 'node_upsert', sessionId, title: s.title, node });
      return node;
    },
    setLeaf(sessionId, leafId) {
      const s = sessions.get(sessionId);
      if (!s) return null;
      s.leafId = leafId;
      s.updatedAt = Date.now();
      db.update('sessions', { id: sessionId }, { leafId, updatedAt: s.updatedAt });
      emitChange({ type: 'branch_changed', sessionId });
      return s;
    },
    truncateFrom(sessionId, nodeId) {
      const s = sessions.get(sessionId);
      if (!s) return [];
      const target = s.nodes.find((n) => n.id === nodeId);
      if (!target) return [];
      const doomed = new Set<string>([nodeId]);
      let grew = true;
      while (grew) {
        grew = false;
        for (const n of s.nodes) {
          if (!doomed.has(n.id) && n.parentId && doomed.has(n.parentId)) {
            doomed.add(n.id);
            grew = true;
          }
        }
      }
      const removed = s.nodes.filter((n) => doomed.has(n.id));
      s.nodes = s.nodes.filter((n) => !doomed.has(n.id));
      s.leafId = target.parentId || null;
      s.updatedAt = Date.now();
      db.transaction(() => {
        for (const id of doomed) db.delete('nodes', { id });
        db.update('sessions', { id: sessionId }, { leafId: s.leafId, updatedAt: s.updatedAt });
      });
      emitChange({ type: 'nodes_removed', sessionId, nodeIds: [...doomed] });
      return removed;
    },
    deleteSession(sessionId) {
      if (!sessions.has(sessionId)) return false;
      sessions.delete(sessionId);
      db.transaction(() => {
        db.delete('memoryCheckpoints', { sessionId });
        db.delete('nodes', { sessionId });
        db.delete('sessions', { id: sessionId });
      });
      emitChange({ type: 'session_deleted', sessionId });
      for (const fn of dropListeners) {
        try { fn(sessionId); } catch { /* ignore */ }
      }
      return true;
    },
    getSession: (id) => sessions.get(id) || null,
    listSessions: () => [...sessions.values()],
    updateConfig(patch) {
      runtimeConfig = { ...runtimeConfig, ...patch };
    },
    close() {
      cancelScheduledVectorBackfill();
      clearStructExtractionTimers();
      cancelAutoRetrain();
      invalidateLearnerCache();
      clearQueryVectorCache();
      invalidateEntityDictionary();
      vectorSlab.reset();
      db.close();
    },
  };
}
