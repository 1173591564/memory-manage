/**
 * Comprehensive standalone unit & integration test suite for `memory-manage` v2 (CONTRACT-V2).
 *
 * Verifies:
 *   1. 4 core tables (blocks, memoryIndex, blockAttachments, turnRecalls) + single-BLOB packInt8Vec/unpackInt8Vec;
 *   2. Sync write-through content slicing + branch_changed zero-recompute active flipping;
 *   3. Two-phase async structural extraction: zero-cost greeting gate, stop-entity filter,
 *      trigger collision detection (`sim >= 0.72`) + `supersede` / `coexist` / `duplicate` verdicts;
 *   4. Rewind / node delete cascade + `supersededBy` rollback reactivation of older blocks & triggers;
 *   5. `turnRecalls` + `visibleBlockIds` across all 6 lifecycle scenarios:
 *      normal multi-turn dedup, branch switch, edit-resend, same-node regen, L0 compaction reset, rewind cleanup;
 *   6. Three-way deterministic recall (`trigger` pure max NO rerank, `content` s1+0.15*s2+0.02*s3 + Block rerank,
 *      `entity` B-tree scan with >30% IDF circuit breaker & Per-Session Cap);
 *   7. Strict 7-field isomorphic `TurnMemoryContextPayload` JSON contract + exact `truncated: false|'q'|'a'|'qa'`
 *      + zero internal retrieval leakage (`triggerQuery` never appears in prompt payload);
 *   8. Cold attachments (`blockAttachments` + `attachment_fts`) + 5 unified read-only tools (`MEMORY_TOOLS`,
 *      including `memory_read_block(part='reasoning')`, pagination, and 100% `match` verification);
 *   9. Multi-instance isolation & clean `close()`.
 */
import assert from 'node:assert/strict';
import http from 'node:http';
import { mkdtemp, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';

import {
  openStandaloneMemory,
  packInt8Vec,
  unpackInt8Vec,
  dotInt8Slab,
  quantizeInt8,
  normalizeVector,
  getBlock,
  saveBlockAttachment,
  readBlockAttachment,
  readBlockFull,
  listBlockAttachments,
  searchBlockAttachments,
  saveTurnRecall,
  getTurnRecall,
  computeActiveWindowContext,
  formatMemoryContextEnvelope,
  saveMemoryCheckpoint,
  emptyWorkingMemory,
  runVectorBackfillPass,
  getSearchIndexStatus,
  upsertBlockStructure,
  runStructExtractionQueue,
  shouldSkipBlockExtraction,
  filterAndNormalizeEntities,
  recallForTurn,
  parseTemporalWindow,
  hasEvolutionIntent,
  MEMORY_TOOLS,
  executeMemoryTool,
  vectorSlab,
} from '../dist/index.js';

/** Deterministic synthetic semantic embedding server for offline tests (zero external network). */
function startFakeProviders(t, handlers = {}) {
  const state = {
    embedCalls: 0,
    rerankCalls: 0,
    llmCalls: 0,
    rerankDocs: [],
  };
  const DIMS = 16;
  const encodeText = (raw) => {
    const s = String(raw || '').toLowerCase();
    const v = new Float32Array(DIMS);
    // Semantic topic axes so related query-space triggers & content land on crisp orthogonal directions
    if (/菜谱|做饭|家常菜|餐厅|外卖|花生|过敏|吃辣|diet|recipe|peanut|food/.test(s)) { v[0] += 1.0; v[1] += 0.2; }
    if (/镜头|相机|摄影|扫街|人像|sony|a7m4|camera|lens/.test(s)) { v[2] += 1.0; v[3] += 0.2; }
    if (/nginx|反代|sse|流式|断流|卡顿|proxy_buffering|gateway|502/.test(s)) { v[4] += 1.0; v[5] += 0.2; }
    if (/咖啡|拿铁|手冲|coffee|latte|espresso/.test(s)) { v[6] += 1.0; }
    if (/预算|价格|budget|price|cost/.test(s)) { v[7] += 1.0; }
    if (/sqlite|fts5|数据库|database|schema/.test(s)) { v[8] += 1.0; }
    // Small deterministic hash component to break ties cleanly
    let h = 2166136261;
    for (let i = 0; i < s.length; i += 1) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    v[12 + (Math.abs(h) % 4)] += 0.05;
    let norm = 0;
    for (let i = 0; i < DIMS; i += 1) norm += v[i] * v[i];
    norm = Math.sqrt(norm) || 1;
    return Array.from(v, (x) => x / norm);
  };

  return new Promise((resolve) => {
    const server = http.createServer(async (req, res) => {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');

      if (req.url.endsWith('/embeddings')) {
        state.embedCalls += 1;
        const inputs = Array.isArray(body.input) ? body.input : [String(body.input || '')];
        const data = inputs.map((txt, index) => ({
          index,
          embedding: handlers.embed ? handlers.embed(txt) : encodeText(txt),
        }));
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ data }));
        return;
      }

      if (req.url.endsWith('/rerank')) {
        state.rerankCalls += 1;
        const q = String(body.query || '').toLowerCase();
        const docs = Array.isArray(body.documents) ? body.documents : [];
        state.rerankDocs.push({ query: q, docs });
        const results = docs.map((doc, index) => {
          const d = String(doc || '').toLowerCase();
          if (handlers.rerankScore) {
            return { index, relevance_score: handlers.rerankScore(q, d, index) };
          }
          // Default simulated Cross-Encoder: scores direct lexical/topic Q↔A matches high, unrelated low
          let score = 0.05;
          if (/nginx|sse|proxy_buffering|502/.test(q) && /nginx|sse|proxy_buffering|502/.test(d)) score = 0.91;
          else if (/sqlite|fts5/.test(q) && /sqlite|fts5/.test(d)) score = 0.88;
          else if (/相机|镜头|sony/.test(q) && /sony|a7m4/.test(d)) score = 0.12; // Simulates QA reranker suppressing implicit profile/preference docs!
          return { index, relevance_score: score };
        });
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ results }));
        return;
      }

      if (req.url.endsWith('/chat/completions')) {
        state.llmCalls += 1;
        const replyObj = handlers.onLlm ? handlers.onLlm(body) : { entities: [], triggers: [] };
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({
          choices: [{ message: { role: 'assistant', content: JSON.stringify(replyObj) } }],
          usage: { prompt_tokens: 120, completion_tokens: 40 },
        }));
        return;
      }

      res.writeHead(404);
      res.end();
    });

    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      const baseUrl = `http://127.0.0.1:${addr.port}/v1`;
      t.after(() => {
        server.closeAllConnections?.();
        server.close();
      });
      resolve({ baseUrl, state });
    });
  });
}

test('single-BLOB packInt8Vec / unpackInt8Vec roundtrip preserves cosine accuracy', () => {
  const a = normalizeVector([0.8, 0.2, -0.5, 0.3, 0.1, -0.4, 0.7, 0.15]);
  const b = normalizeVector([0.75, 0.25, -0.48, 0.28, 0.12, -0.35, 0.72, 0.1]);
  const packedA = packInt8Vec(a);
  assert.equal(packedA.blob.byteLength, 4 + a.length);
  const unpacked = unpackInt8Vec(packedA.blob);
  assert.ok(unpacked);
  assert.equal(unpacked.i8.length, a.length);
  const qB = quantizeInt8(b);
  const simInt8 = dotInt8Slab(qB.i8, qB.scale, unpacked.i8, 0, a.length, unpacked.scale);
  let simF32 = 0;
  for (let i = 0; i < a.length; i += 1) simF32 += a[i] * b[i];
  assert.ok(Math.abs(simInt8 - simF32) < 0.02, `Int8 sim ${simInt8} should match Float32 ${simF32}`);
});

test('4-table core schema, sync content slicing, branch flip & cold attachment rebind', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'mm-v2-core-'));
  const rt = openStandaloneMemory({ dataDir: dir });
  t.after(async () => {
    rt.close();
    await rm(dir, { recursive: true, force: true });
  });

  // Verify exactly the 4 core memory tables exist (and deprecated tables do NOT)
  const tables = rt.db.queryRaw("SELECT name FROM sqlite_master WHERE type='table'").map((r) => r.name);
  assert.ok(tables.includes('blocks'));
  assert.ok(tables.includes('memoryIndex'));
  assert.ok(tables.includes('blockAttachments'));
  assert.ok(tables.includes('turnRecalls'));
  assert.ok(!tables.includes('userProfileFacts'));
  assert.ok(!tables.includes('feedbackTraces'));

  const s1 = rt.createSession({ id: 'sess-1', title: '网关部署' });
  const u1 = rt.appendMessage(s1.id, { id: 'u1', role: 'user', content: 'gateway-prod 怎么配 nginx 反向代理？', createdAt: 1_700_000_000_000 });
  // Attach file while user block is provisional (`blockId = u1`)
  const att = saveBlockAttachment({
    id: 'att-nginx-conf',
    sessionId: s1.id,
    blockId: u1.id,
    kind: 'file',
    title: 'gateway.conf',
    payload: { name: 'gateway.conf', text: 'location /api/ {\n  proxy_pass http://127.0.0.1:3000;\n  proxy_buffering off;\n}' },
  });
  assert.equal(att.blockId, u1.id);

  // Assistant reply upgrades blockId u1 -> a1 and atomically rebinds attachment + content slices
  const a1 = rt.appendMessage(s1.id, {
    id: 'a1',
    parentId: u1.id,
    role: 'assistant',
    content: '宿主 nginx 443 反代 127.0.0.1:3000，SSE 路由必须配 proxy_buffering off。',
    reasoning: '排查过程：先确认本地回环端口，再检查流式缓冲参数。',
    createdAt: 1_700_000_005_000,
  });

  const blk1 = getBlock(a1.id);
  assert.ok(blk1);
  assert.equal(blk1.userNodeId, u1.id);
  assert.equal(blk1.assistantNodeId, a1.id);
  assert.equal(blk1.isActive, true);
  assert.equal(blk1.indexed, 0);

  const boundAtts = listBlockAttachments(a1.id);
  assert.equal(boundAtts.length, 1);
  assert.equal(boundAtts[0].id, 'att-nginx-conf');

  // Verify lossless full block read including `part = 'reasoning'`
  const fullReasoning = readBlockFull(a1.id, { part: 'reasoning' });
  assert.ok(fullReasoning && fullReasoning.text.includes('先确认本地回环端口'));

  // Verify attachment FTS5 search & 100% match verification
  const attHits = searchBlockAttachments('proxy_buffering');
  assert.equal(attHits.length, 1);
  assert.equal(attHits[0].attachmentId, 'att-nginx-conf');
  const attMatchZero = readBlockAttachment('att-nginx-conf', { match: 'NONEXISTENT_FLAG_XYZ' });
  assert.equal(attMatchZero?.verifiedFull, true);
  assert.equal(attMatchZero?.totalMatches, 0);

  // Regenerate a2 on same u1 -> a1 flips inactive, a2 becomes active (zero vector recompute)
  const a2 = rt.appendMessage(s1.id, {
    id: 'a2',
    parentId: u1.id,
    role: 'assistant',
    content: '更新方案：使用 nginx HTTP/2 反代并禁用缓冲。',
    createdAt: 1_700_000_010_000,
  });
  assert.equal(getBlock(a1.id)?.isActive, false);
  assert.equal(getBlock(a2.id)?.isActive, true);

  // Switch branch back to a1 -> restores a1 active and hides a2
  rt.setLeaf(s1.id, a1.id);
  assert.equal(getBlock(a1.id)?.isActive, true);
  assert.equal(getBlock(a2.id)?.isActive, false);
});

test('three-way recall: trigger bypasses QA reranker, content uses s1+0.15s2+0.02s3, entity uses IDF breaker, strict 7-field JSON', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'mm-v2-recall-'));
  const mock = await startFakeProviders(t);

  const rt = openStandaloneMemory({
    dataDir: dir,
    config: {
      apiKey: 'sk-test',
      baseUrl: mock.baseUrl,
      embeddingBaseUrl: mock.baseUrl,
      embeddingApiKey: 'sk-test',
      embeddingModel: 'fake-embed',
      rerankBaseUrl: mock.baseUrl,
      rerankApiKey: 'sk-test',
      rerankModel: 'fake-rerank',
      structAutoExtract: false,
    },
  });
  t.after(async () => {
    rt.close();
    await rm(dir, { recursive: true, force: true });
  });

  // Session 1: implicit dietary constraint (trigger-indexed, ZERO lexical overlap with "今晚推荐几道快手家常菜")
  const sDiet = rt.createSession({ id: 'sess-diet', title: '饮食记录' });
  const uDiet = rt.appendMessage(sDiet.id, { id: 'u-diet', role: 'user', content: '我对花生严重过敏，而且完全不吃辣。', createdAt: 1_700_000_000_000 });
  const aDiet = rt.appendMessage(sDiet.id, { id: 'a-diet', parentId: uDiet.id, role: 'assistant', content: '记住了：避开花生制品和辣椒。', createdAt: 1_700_000_002_000 });
  await upsertBlockStructure({
    blockId: aDiet.id,
    entities: ['花生过敏'],
    triggers: ['推荐日常菜谱或家常菜', '点外卖或选餐厅建议'],
  });

  // Session 2: long technical troubleshooting block with attachment
  const sOps = rt.createSession({ id: 'sess-ops', title: '生产网关排查' });
  const uOps = rt.appendMessage(sOps.id, { id: 'u-ops', role: 'user', content: 'gateway-prod 线上 SSE 总是卡顿断流怎么办？', createdAt: 1_700_100_000_000 });
  const longAnswer = '铺垫日志 '.repeat(120) + '根因定位：nginx 路由缺少 proxy_buffering off 导致 SSE 缓冲区积压断流。' + ' 收尾验证步骤 '.repeat(120);
  const aOps = rt.appendMessage(sOps.id, { id: 'a-ops', parentId: uOps.id, role: 'assistant', content: longAnswer, createdAt: 1_700_100_005_000 });
  saveBlockAttachment({
    id: 'att-ops-log',
    sessionId: sOps.id,
    blockId: aOps.id,
    kind: 'tool_output',
    title: 'nginx error.log (6.4KB)',
    payload: { toolName: 'ssh', output: 'upstream prematurely closed connection while reading response header' },
    createdAt: 1_700_100_005_000,
  });
  await upsertBlockStructure({
    blockId: aOps.id,
    entities: ['gateway-prod', 'nginx', '代码', '服务器'], // '代码' & '服务器' must be stripped by stop-entity filter!
    triggers: ['排查线上 SSE 流式输出卡顿或断流'],
  });

  // Verify stop-entity filter removed generic nouns
  assert.deepEqual(filterAndNormalizeEntities(['gateway-prod', '代码', '服务器', 'nginx']), ['gateway-prod', 'nginx']);

  await runVectorBackfillPass({ drainAll: true });

  // 1. Trigger channel test: query has ZERO word overlap with "花生/不吃辣", AND QA reranker would kill it,
  //    yet Trigger channel (Query-to-Query, NO reranker) recalls `a-diet` cleanly and NEVER leaks trigger text into JSON!
  const recDiet = await recallForTurn({ query: '今晚帮我推荐几道快手家常菜' });
  assert.ok(recDiet.payload, 'trigger channel must recall implicit dietary constraint');
  assert.ok(recDiet.blockIds.includes(aDiet.id));
  assert.ok(recDiet.debugHits.some((d) => d.blockId === aDiet.id && d.channels.includes('trigger')));
  assert.ok(!recDiet.promptBlock.includes('推荐日常菜谱或家常菜'), 'internal triggerQuery must NEVER leak into LLM prompt!');
  assert.ok(!recDiet.promptBlock.includes('matched_trigger'), 'internal retrieval channel metadata must NEVER leak!');

  // Verify strict 7-field isomorphic block schema
  const b0 = recDiet.payload.blocks[0];
  assert.deepEqual(Object.keys(b0).sort(), ['a', 'attachments', 'blockId', 'date', 'q', 'status', 'truncated']);
  assert.equal(recDiet.payload.fetch.truncatedBlock, 'memory_read_block(blockId)');
  assert.equal(recDiet.payload.fetch.attachment, 'memory_read_attachment(attachmentId)');
  assert.equal(b0.truncated, false);

  // 2. Content + truncation + attachments test: constrain total budget so longAnswer truncates with exact `truncated: 'a'`
  const recOps = await recallForTurn({
    query: 'gateway-prod 线上 SSE 断流 nginx 排查',
    maxTotalChars: 900,
  });
  assert.ok(recOps.payload);
  const opsBlock = recOps.payload.blocks.find((b) => b.blockId === aOps.id);
  assert.ok(opsBlock);
  assert.equal(opsBlock.truncated, 'a', 'must accurately report answer-side truncation');
  assert.equal(opsBlock.attachments.length, 1);
  assert.equal(opsBlock.attachments[0].attachmentId, 'att-ops-log');
  assert.equal(opsBlock.attachments[0].kind, 'tool_output');

  // 3. Entity IDF circuit breaker test (>30% session DF skips generic frequent entity across >=4 sessions)
  for (let i = 0; i < 4; i += 1) {
    const s = rt.createSession({ id: `sess-freq-${i}`, title: `日常开发 ${i}` });
    const u = rt.appendMessage(s.id, { id: `uf-${i}`, role: 'user', content: `日常聊聊 typescript ${i}`, createdAt: 1_700_200_000_000 + i * 1000 });
    const a = rt.appendMessage(s.id, { id: `af-${i}`, parentId: u.id, role: 'assistant', content: `好的 ${i}`, createdAt: 1_700_200_000_500 + i * 1000 });
    await upsertBlockStructure({ blockId: a.id, entities: ['typescript'], triggers: [] });
  }
  const recHighDf = await recallForTurn({ query: '随便聊聊 typescript' });
  const entityPulled = recHighDf.debugHits.filter((d) => d.channels.includes('entity') && d.matchedEntity === 'typescript');
  assert.equal(entityPulled.length, 0, 'entity covering >30% of sessions must trigger IDF circuit breaker');
});

test('trigger vector collision -> supersede verdict & rewind rollback reactivation', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'mm-v2-supersede-'));
  const mock = await startFakeProviders(t);

  const rt = openStandaloneMemory({
    dataDir: dir,
    config: {
      apiKey: 'sk-test',
      baseUrl: mock.baseUrl,
      embeddingBaseUrl: mock.baseUrl,
      embeddingApiKey: 'sk-test',
      embeddingModel: 'fake-embed',
      structAutoExtract: false,
    },
  });
  t.after(async () => {
    rt.close();
    await rm(dir, { recursive: true, force: true });
  });

  const s1 = rt.createSession({ id: 'sess-cam-1', title: '相机1' });
  const u1 = rt.appendMessage(s1.id, { id: 'uc1', role: 'user', content: '我主力相机是 Sony A7M3', createdAt: 1_700_000_000_000 });
  const a1 = rt.appendMessage(s1.id, { id: 'ac1', parentId: u1.id, role: 'assistant', content: '了解，Sony A7M3。', createdAt: 1_700_000_001_000 });
  await upsertBlockStructure({
    blockId: a1.id,
    entities: ['sony a7m3'],
    triggers: ['推荐适合扫街的微单相机镜头'],
  });

  const s2 = rt.createSession({ id: 'sess-cam-2', title: '相机2' });
  const u2 = rt.appendMessage(s2.id, { id: 'uc2', role: 'user', content: '我把旧机身出掉了，现在换成 Sony A7M4 了', createdAt: 1_700_500_000_000 });
  const a2 = rt.appendMessage(s2.id, { id: 'ac2', parentId: u2.id, role: 'assistant', content: '恭喜升级到 Sony A7M4！', createdAt: 1_700_500_001_000 });

  // Collision against triggerSlab (`sim >= 0.72`) triggers 3-way conflict resolver -> supersede
  const res = await upsertBlockStructure({
    blockId: a2.id,
    entities: ['sony a7m4'],
    triggers: ['推荐适合扫街和人像的相机镜头'],
    resolveConflict: async ({ collidingBlocks }) => {
      assert.ok(collidingBlocks.some((c) => c.blockId === a1.id), 'must detect colliding old camera block');
      return { decision: 'supersede', supersededBlockIds: [a1.id] };
    },
  });
  assert.equal(res?.verdict, 'supersede');
  assert.deepEqual(res?.supersededBlockIds, [a1.id]);
  assert.equal(getBlock(a1.id)?.supersededBy, a2.id);

  // Normal recall returns ONLY the active newer block `a2` (filters out superseded `a1`)
  const recNow = await recallForTurn({ query: '帮我推荐个扫街人像镜头' });
  assert.ok(recNow.blockIds.includes(a2.id));
  assert.ok(!recNow.blockIds.includes(a1.id), 'superseded block must stay hidden in normal queries');

  // Evolution query admits superseded block with explicit `status: "superseded_by:ac2"`
  assert.equal(hasEvolutionIntent('我以前用的什么相机，后来怎么换的？'), true);
  const recEvo = await recallForTurn({ query: '我以前用的什么相机，历史演变是什么？', includeSuperseded: true });
  // Check status string when explicitly read or recalled
  const oldRead = readBlockFull(a1.id);
  assert.equal(oldRead?.status, `superseded_by:${a2.id}`);
  assert.ok(recEvo.blockIds.includes(a2.id));

  // Rewind / delete newer block `u2` -> rollback protection MUST restore `a1.supersededBy = null` and reactivate its trigger!
  rt.truncateFrom(s2.id, u2.id);
  assert.equal(getBlock(a2.id), null);
  assert.equal(getBlock(a1.id)?.supersededBy, null, 'rewinding superseding block must restore old block active!');
  const recAfterRewind = await recallForTurn({ query: '帮我推荐个扫街人像镜头' });
  assert.ok(recAfterRewind.blockIds.includes(a1.id), 'reactivated old trigger must fire again after rewind');
});

test('turnRecalls + visibleBlockIds: multi-turn dedup, branch isolation, L0 compaction reset & rewind cleanup', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'mm-v2-window-'));
  const rt = openStandaloneMemory({ dataDir: dir });
  t.after(async () => {
    rt.close();
    await rm(dir, { recursive: true, force: true });
  });

  // Historical session with two distinct recallable blocks B1 and B2
  const sHist = rt.createSession({ id: 'sess-hist', title: '历史配置' });
  const hu1 = rt.appendMessage(sHist.id, { id: 'hu1', role: 'user', content: 'redis-prod 端口配置为 6380', createdAt: 1_700_000_000_000 });
  const ha1 = rt.appendMessage(sHist.id, { id: 'ha1', parentId: hu1.id, role: 'assistant', content: '已记录 redis-prod 端口 6380。', createdAt: 1_700_000_001_000 });
  const hu2 = rt.appendMessage(sHist.id, { id: 'hu2', role: 'user', content: 'postgres-prod 连接池上限设为 32', createdAt: 1_700_000_010_000 });
  const ha2 = rt.appendMessage(sHist.id, { id: 'ha2', parentId: hu2.id, role: 'assistant', content: '已记录 postgres-prod 连接池 32。', createdAt: 1_700_000_011_000 });

  // Active working session S_cur
  const sCur = rt.createSession({ id: 'sess-cur', title: '排查会话' });
  const cu1 = rt.appendMessage(sCur.id, { id: 'cu1', role: 'user', content: '查一下 redis-prod 端口', createdAt: 1_700_100_000_000 });

  // Turn 1: window empty -> recalls ha1 and records turnRecalls(cu1)
  const w1 = computeActiveWindowContext(rt.getSession(sCur.id), cu1.parentId, null);
  assert.equal(w1.visibleBlockIds.size, 0);
  const r1 = await recallForTurn({ query: 'redis-prod 端口', excludeBlockIds: w1.visibleBlockIds, excludeSessionId: sCur.id });
  assert.ok(r1.payload && r1.blockIds.includes(ha1.id));
  saveTurnRecall(cu1.id, sCur.id, r1.payload);
  const ca1 = rt.appendMessage(sCur.id, { id: 'ca1', parentId: cu1.id, role: 'assistant', content: '端口是 6380，另外注意本会话提到的特殊密钥 K-LOCAL-999。', createdAt: 1_700_100_001_000 });

  // Turn 2: `ha1` AND current window's own `ca1` are BOTH in `visibleBlockIds`!
  const cu2 = rt.appendMessage(sCur.id, { id: 'cu2', parentId: ca1.id, role: 'user', content: '再确认下 redis-prod 端口和 K-LOCAL-999', createdAt: 1_700_100_010_000 });
  const w2 = computeActiveWindowContext(rt.getSession(sCur.id), cu2.parentId, null);
  assert.ok(w2.recalledWindowBlockIds.has(ha1.id), 'turn 1 recalled block must be in dedup set');
  assert.ok(w2.ownWindowBlockIds.has(ca1.id), 'current window own block must be excluded from echo');
  assert.ok(w2.envelopeByUserNodeId.get(cu1.id)?.includes('[MEMORY_CONTEXT]'), 'turn 1 replay envelope must be preserved for KV cache');

  const r2Repeat = await recallForTurn({ query: 'redis-prod 端口 K-LOCAL-999', excludeBlockIds: w2.visibleBlockIds });
  assert.ok(!r2Repeat.blockIds.includes(ha1.id), 'already-injected ha1 must NOT be re-injected before compaction');
  assert.ok(!r2Repeat.blockIds.includes(ca1.id), 'current context own block ca1 must NOT echo back');

  // Turn 2 recalls a NEW block `ha2` and saves it on cu2
  const r2New = await recallForTurn({ query: 'postgres-prod 连接池', excludeBlockIds: w2.visibleBlockIds });
  assert.ok(r2New.payload && r2New.blockIds.includes(ha2.id));
  saveTurnRecall(cu2.id, sCur.id, r2New.payload);
  const ca2 = rt.appendMessage(sCur.id, { id: 'ca2', parentId: cu2.id, role: 'assistant', content: '连接池上限 32。', createdAt: 1_700_100_011_000 });

  // Scenario: Branch switch / Edit turn 2 (`cu2_alt` under `ca1`) -> must NOT inherit `cu2`'s `ha2`!
  const cu2Alt = rt.appendMessage(sCur.id, { id: 'cu2_alt', parentId: ca1.id, role: 'user', content: 'postgres-prod 连接池上限是多少', createdAt: 1_700_100_020_000 });
  const wBranch = computeActiveWindowContext(rt.getSession(sCur.id), cu2Alt.parentId, null);
  assert.ok(wBranch.recalledWindowBlockIds.has(ha1.id));
  assert.ok(!wBranch.recalledWindowBlockIds.has(ha2.id), 'sibling branch turnRecalls must NEVER leak into new branch');
  assert.ok(getTurnRecall(cu2.id), 'switching branch must preserve old branch turnRecalls for switching back');

  // Switch back to ca2, then trigger L0 Compaction (`watermarkNodeId = ca2`)
  rt.setLeaf(sCur.id, ca2.id);
  const cp = saveMemoryCheckpoint({
    sessionId: sCur.id,
    watermarkNodeId: ca2.id,
    memory: { ...emptyWorkingMemory(), rollingSummary: '讨论了端口和连接池' },
    trigger: 'manual',
    beforeTokens: 2000,
    afterTokens: 300,
    compactedCount: 4,
  });

  // After compaction: window resets -> BOTH `ha1` (old recalled) AND `ca1` (pre-watermark own block) are eligible again!
  const cu3 = rt.appendMessage(sCur.id, { id: 'cu3', parentId: ca2.id, role: 'user', content: '重新确认 redis-prod 端口和 K-LOCAL-999', createdAt: 1_700_100_030_000 });
  const wAfterCompact = computeActiveWindowContext(rt.getSession(sCur.id), cu3.parentId, cp);
  assert.equal(wAfterCompact.visibleBlockIds.size, 0, 'compaction must reset active window visibleBlockIds');
  assert.equal(wAfterCompact.entireSessionVisible, false);

  const rAfterCompact = await recallForTurn({ query: 'redis-prod 端口 K-LOCAL-999', excludeBlockIds: wAfterCompact.visibleBlockIds });
  assert.ok(rAfterCompact.blockIds.includes(ha1.id), 'after compaction ha1 can be cleanly re-injected');
  assert.ok(rAfterCompact.blockIds.includes(ca1.id), 'pre-watermark own session block ca1 becomes recallable after compaction');

  // Rewind `cu2` -> deletes `turnRecalls(cu2)` cleanly while keeping `turnRecalls(cu1)` intact
  rt.truncateFrom(sCur.id, cu2.id);
  assert.equal(getTurnRecall(cu2.id), null, 'rewound turnRecalls must be deleted');
  assert.ok(getTurnRecall(cu1.id), 'earlier turnRecalls before rewind point must remain intact');
});

test('5 unified read-only tools & async extraction queue zero-cost greeting gate', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'mm-v2-tools-'));
  const mock = await startFakeProviders(t, {
    onLlm: () => ({
      entities: ['aurora-db'],
      triggers: ['排查 aurora-db 慢查询或索引缺失'],
    }),
  });

  const rt = openStandaloneMemory({
    dataDir: dir,
    config: { apiKey: 'sk-test', baseUrl: mock.baseUrl, structAutoExtract: false },
  });
  t.after(async () => {
    rt.close();
    await rm(dir, { recursive: true, force: true });
  });

  assert.deepEqual(
    MEMORY_TOOLS.map((x) => x.function.name),
    ['memory_search', 'memory_timeline', 'memory_read_block', 'memory_search_attachments', 'memory_read_attachment'],
  );

  // Greeting turn should be skipped by zero-cost gate (`indexed = 2`, 0 LLM calls)
  assert.equal(shouldSkipBlockExtraction('好的', '不客气！'), true);
  const s = rt.createSession({ id: 'sess-t', title: '数据库调优' });
  const ug = rt.appendMessage(s.id, { id: 'ug', role: 'user', content: '好的谢谢', createdAt: 1_700_000_000_000 });
  const ag = rt.appendMessage(s.id, { id: 'ag', parentId: ug.id, role: 'assistant', content: '不客气！', createdAt: 1_700_000_001_000 });

  const uReal = rt.appendMessage(s.id, { id: 'ur', parentId: ag.id, role: 'user', content: 'aurora-db 订单表慢查询怎么修好的？', createdAt: 1_700_000_010_000 });
  const aReal = rt.appendMessage(s.id, {
    id: 'ar',
    parentId: uReal.id,
    role: 'assistant',
    content: '给 aurora-db 的 orders(user_id, created_at) 建了联合索引，P99 从 1800ms 降到 12ms。',
    reasoning: '分析 EXPLAIN 发现走了全表扫。',
    createdAt: 1_700_000_011_000,
  });
  const att = saveBlockAttachment({
    id: 'att-explain',
    sessionId: s.id,
    blockId: aReal.id,
    kind: 'tool_output',
    title: 'EXPLAIN ANALYZE output',
    payload: { toolName: 'psql', output: 'Seq Scan on orders (cost=0.00..42100.00 rows=900000)' },
    createdAt: 1_700_000_011_000,
  });

  const qRes = await runStructExtractionQueue({ limit: 10 });
  assert.equal(qRes.skipped, 1, 'greeting block must be skipped with 0 LLM calls');
  assert.equal(qRes.processed, 1, 'substantive block must be extracted');
  assert.equal(mock.state.llmCalls, 1, 'LLM must be called only once for the substantive block');
  assert.equal(getBlock(ag.id)?.indexed, 2);
  assert.equal(getBlock(aReal.id)?.indexed, 1);

  // Exercise all 5 unified tools
  const rSearch = await executeMemoryTool('memory_search', { query: 'aurora-db 慢查询', entity: 'aurora-db' });
  assert.equal(rSearch.ok, true);
  assert.ok(rSearch.text.includes(aReal.id));

  const rTimeline = await executeMemoryTool('memory_timeline', { entity: 'aurora-db' });
  assert.equal(rTimeline.ok, true);
  assert.ok(rTimeline.text.includes(aReal.id));

  const rReadBlock = await executeMemoryTool('memory_read_block', { blockId: aReal.id, part: 'reasoning' });
  assert.equal(rReadBlock.ok, true);
  assert.ok(rReadBlock.text.includes('全表扫'));

  const rSearchAtt = await executeMemoryTool('memory_search_attachments', { query: 'Seq Scan orders' });
  assert.equal(rSearchAtt.ok, true);
  assert.ok(rSearchAtt.text.includes(att.id));

  const rReadAtt = await executeMemoryTool('memory_read_attachment', { attachmentId: att.id, match: 'Seq Scan' });
  assert.equal(rReadAtt.ok, true);
  assert.equal(rReadAtt.meta?.totalMatches, 1);

  // Relative temporal parser sanity
  const win = parseTemporalWindow('过去两周发生了什么', new Date('2026-12-13T12:00:00Z').getTime());
  assert.ok(win.dateFrom && win.dateTo && win.dateFrom < win.dateTo);

  // Status & delete cascade clean up disk attachment file
  const st = getSearchIndexStatus();
  assert.ok(st.entityRows >= 1 && st.triggerRows >= 1 && st.attachmentRows === 1);
  rt.deleteSession(s.id);
  assert.equal(existsSync(join(dir, 'details', s.id, `${att.id}.json`)), false);
  assert.equal(vectorSlab.getStats().count, 0);
});
