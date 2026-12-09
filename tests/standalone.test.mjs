/**
 * Standalone regression suite for `memory-manage` (mvp-3) — zero host dependencies.
 * Verifies:
 *   1. Zero-dep SQLite runtime init (openStandaloneMemory)
 *   2. Deterministic Block(Q<->A) lifecycle (pending -> paired -> regen A1/A2 -> branch switch)
 *   3. Tier 3 cold details (save, detail_meta receipt, readBlockDetail with [非实时], physical deletion)
 *   4. L0 Working Memory checkpoints + pinnedNotes protection
 *   5. L1 User Profile facts (sourceBlockId exact grounding + export/import idempotency)
 *   6. Unified orchestrateCrossSessionRecall (L1 + Stage 0 hybrid recall)
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import {
  MEMORY_VERIFY_TOOLS,
  backfillDetailFts,
  computeSessionBlocks,
  executeMemoryVerifyTool,
  exportAllProfileFacts,
  getBlock,
  hybridSearchChunks,
  importProfileFacts,
  indexDetailMetaSlice,
  listBlockDetails,
  listSessionBlockIndex,
  matchProfileFacts,
  normalizeUsage,
  openStandaloneMemory,
  orchestrateCrossSessionRecall,
  readBlockDetail,
  readBlockFull,
  removeNodeDetails,
  saveBlockDetail,
  saveMemoryCheckpoint,
  searchBlockDetails,
  upsertProfileFact,
} from '../dist/index.js';

test('standalone memory-manage: full 4-tier write, recall, export/import & privacy cleanup', async () => {
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'memory-manage-standalone-'));
  const mem = openStandaloneMemory({ dataDir: tmpDir });
  try {
    // 1. Block(Q<->A) lifecycle + regeneration + branch switching
    const s1 = mem.createSession({ title: 'Audio Studio Setup' });
    const u1 = mem.addNode(s1.id, {
      parentId: null,
      role: 'user',
      content: 'My studio main mic is Shure SM7B with Cloudlifter CL-1 preamp STANDALONE_MARKER_11.',
    });
    const a1 = mem.addNode(s1.id, {
      parentId: u1.id,
      role: 'assistant',
      content: 'Great dynamic mic choice; pair it with a heavy-duty boom arm.',
    });
    const a2 = mem.addNode(s1.id, {
      parentId: u1.id,
      role: 'assistant',
      content: 'Regenerated answer: SM7B weighs ~765g so use a sturdy boom arm.',
    });
    const projA2 = computeSessionBlocks(mem.getSession(s1.id));
    assert.equal(projA2.blocks.length, 2, 'Regenerated A1/A2 must form two independent Blocks');
    assert.equal(projA2.nodeToBlockId.get(u1.id), a2.id);

    mem.setLeaf(s1.id, a1.id);
    assert.equal(getBlock(a1.id)?.isActive, true);
    assert.equal(getBlock(a2.id)?.isActive, false);

    // 2. Tier 3 cold detail + compact detail_meta receipt + [非实时] lazy read
    const s2 = mem.createSession({ title: 'Order Audit' });
    const u2 = mem.addNode(s2.id, {
      parentId: null,
      role: 'user',
      content: 'Query failed orders via postgres MCP.',
    });
    const a2o = mem.addNode(s2.id, {
      parentId: u2.id,
      role: 'assistant',
      content: 'Checked postgres via MCP and found 1 failed order.',
    });
    const dm = saveBlockDetail({
      sessionId: s2.id,
      blockId: a2o.id,
      nodeId: a2o.id,
      kind: 'mcp_tool',
      toolName: 'mcp_postgres__query_orders',
      title: 'failed orders snapshot',
      payload: { rows: [{ order_id: 'ORD_77889', secret: 'COLD_DETAIL_TOKEN_99' }] },
      sourceCreatedAt: a2o.createdAt,
    });
    indexDetailMetaSlice({
      sessionId: s2.id,
      blockId: a2o.id,
      nodeId: a2o.id,
      title: s2.title,
      sourceCreatedAt: a2o.createdAt,
      content: '[深度工具回执] mcp_postgres__query_orders (ORD_77889)',
    });
    assert.equal(listBlockDetails(a2o.id).length, 1);
    const loaded = readBlockDetail(dm.id, { focus: 'ORD_77889' });
    assert.ok(loaded);
    assert.match(loaded.text, /COLD_DETAIL_TOKEN_99/);
    assert.match(loaded.text, /历史外部细节快照.*非实时/);

    // 3. FTS5 search hits detail_meta slice & carries deterministic blockId
    const sr = await hybridSearchChunks('ORD_77889', { limit: 5 });
    assert.ok(sr.hits.some((h) => h.sessionId === s2.id && h.blockId === a2o.id && h.sliceType === 'detail_meta'));

    // 4. L0 Working Memory checkpoint preserves pinnedNotes
    const cp = saveMemoryCheckpoint({
      sessionId: s1.id,
      watermarkNodeId: a1.id,
      trigger: 'manual',
      memory: {
        goal: 'Build podcast desk',
        constraints: ['Quiet fanless setup'],
        verifiedFacts: ['Uses Shure SM7B'],
        exclusions: [],
        openQuestions: [],
        rollingSummary: 'Discussed studio mic.',
        pinnedNotes: ['Always answer concisely'],
      },
    });
    assert.equal(cp.memory.pinnedNotes[0], 'Always answer concisely');

    // 5. L1 User Profile with sourceBlockId + export/import idempotency
    await upsertProfileFact({
      category: 'equipment',
      fact: 'Main studio microphone is Shure SM7B',
      sourceSessionId: s1.id,
      sourceBlockId: a1.id,
      pinned: false,
    });
    await upsertProfileFact({
      category: 'constraint',
      fact: 'Always keep responses concise',
      pinned: true,
    });
    const exported = exportAllProfileFacts();
    assert.equal(exported.length, 2);
    const dupImp = importProfileFacts(exported, new Set([s1.id, s2.id]));
    assert.equal(dupImp.imported, 0);
    assert.equal(dupImp.skipped, 2);

    // 6. Unified orchestrateCrossSessionRecall combines L1 + L2 grounding + Stage 0
    const s3 = mem.createSession({ title: 'New Question' });
    const rec = await orchestrateCrossSessionRecall({
      query: 'Which boom arm fits my Shure SM7B microphone and what happened to ORD_77889?',
      sessionId: s3.id,
      recall: true,
    });
    assert.match(rec.recallBlock, /Shure SM7B/);
    assert.match(rec.recallBlock, /STANDALONE_MARKER_11/);
    assert.match(rec.recallBlock, /ORD_77889/);

    // 6b. Paginated escape-hatch: oversized 12,000-char Block triggers truncation hint in Stage 0 and reads 100% losslessly via readBlockFull
    const sLong = mem.createSession({ title: 'Long Architecture Spec' });
    const uLong = mem.addNode(sLong.id, {
      parentId: null,
      role: 'user',
      content: 'Write the complete PAGINATION_SPEC_ANCHOR_77 architecture plan.',
    });
    const tailMarker = 'FINAL_APPENDIX_SECRET_999';
    const longAnswer = `${'SECTION_BODY_LINE_0123456789 '.repeat(420)}\n${tailMarker}`;
    const aLong = mem.addNode(sLong.id, {
      parentId: uLong.id,
      role: 'assistant',
      content: longAnswer,
    });
    const recLong = await orchestrateCrossSessionRecall({
      query: 'PAGINATION_SPEC_ANCHOR_77 architecture plan',
      sessionId: s3.id,
      recall: true,
    });
    assert.match(recLong.recallBlock, /截断提示/, 'Oversized recalled Block must include truncation escape hint');
    assert.match(recLong.recallBlock, new RegExp(`blockId=${aLong.id}`), 'Truncation hint must carry exact blockId');
    assert.match(recLong.recallBlock, /memory_read_block/);

    const idxEntries = listSessionBlockIndex(sLong.id);
    assert.equal(idxEntries.length, 1);
    assert.equal(idxEntries[0].blockId, aLong.id);
    assert.equal(idxEntries[0].assistantChars, longAnswer.length);

    let reassembled = '';
    let nextOff = 0;
    let pages = 0;
    for (;;) {
      const page = readBlockFull(aLong.id, { part: 'assistant', offset: nextOff, limit: 4000 });
      assert.ok(page);
      const headerEnd = page.text.indexOf('\n');
      const bodyOnly = page.text.slice(headerEnd + 1);
      reassembled += bodyOnly;
      pages += 1;
      if (!page.hasMore) break;
      assert.ok(typeof page.nextOffset === 'number' && page.nextOffset > nextOff);
      nextOff = page.nextOffset;
      assert.ok(pages < 10, 'Pagination must terminate');
    }
    assert.ok(pages >= 3, `Expected multi-page read, got ${pages}`);
    assert.equal(reassembled, longAnswer, 'Paginated readBlockFull must reconstruct 100% exact assistant content');

    // Paginated readBlockDetail with explicit offset
    const longDetailPayload = { output: `DETAIL_HEAD_${'X'.repeat(1600)}_DETAIL_TAIL_Z88` };
    const dmLong = saveBlockDetail({
      sessionId: sLong.id,
      blockId: aLong.id,
      nodeId: aLong.id,
      kind: 'tool_call',
      toolName: 'bash',
      title: 'long output',
      payload: longDetailPayload,
    });
    const dPage1 = readBlockDetail(dmLong.id, { offset: 0, limit: 700 });
    assert.ok(dPage1 && dPage1.hasMore && typeof dPage1.nextOffset === 'number');
    let dAll = dPage1.text.slice(dPage1.text.indexOf('\n') + 1);
    let dOff = dPage1.nextOffset;
    while (dOff !== null) {
      const dp = readBlockDetail(dmLong.id, { offset: dOff, limit: 700 });
      assert.ok(dp);
      dAll += dp.text.slice(dp.text.indexOf('\n') + 1);
      dOff = dp.nextOffset;
    }
    assert.match(dAll, /DETAIL_HEAD_/);
    assert.match(dAll, /_DETAIL_TAIL_Z88/);

    // 6b. Full-text exact `match` verification + structured snapshots formatting + exposeEscapeHatch=false + verify tools
    const dmSnap = saveBlockDetail({
      sessionId: sLong.id,
      blockId: aLong.id,
      nodeId: aLong.id,
      kind: 'tool_call',
      toolName: 'browser_a11y_snapshot',
      title: 'Personalize Form dialog',
      payload: {
        trajectory_id: 't-snap-1',
        page_title: 'Hardware Asset | ServiceNow',
        url: 'https://demo.service-now.com/alm_hardware.do',
        step_range: '1-2',
        outcome: 'success',
        snapshots: [
          {
            steps: [1],
            url: 'https://demo.service-now.com/alm_hardware.do',
            actions: ["click('personalize')"],
            thought: 'Opened Personalize Form dialog.',
            accessibility_tree: [
              "RootWebArea 'Hardware Asset'",
              "  dialog 'Personalize Form'",
              "    checkbox 'Asset tag', checked",
              "    checkbox 'Assigned to', checked",
              "    option '2TB NVMe SSD [+$300.00]'",
            ].join('\n'),
          },
        ],
      },
    });

    // Full untruncated read must explicitly advertise completeness
    const fullSnap = readBlockDetail(dmSnap.id, { maxChars: 4000 });
    assert.ok(fullSnap);
    assert.match(fullSnap.text, /已完整展示，无截断/);
    assert.match(fullSnap.text, /checkbox 'Asset tag'/);

    // Match hit & 0-match 100% full-scan proof
    const matchHit = readBlockDetail(dmSnap.id, { match: 'SSD|300' });
    assert.ok(matchHit && matchHit.verifiedFull === true && (matchHit.totalMatches ?? 0) >= 1);
    assert.match(matchHit.text, /2TB NVMe SSD \[\+\$300\.00\]/);
    assert.match(matchHit.text, /全文精确核验.*100%/);

    const matchMiss = readBlockDetail(dmSnap.id, { match: 'Amortiz' });
    assert.ok(matchMiss && matchMiss.verifiedFull === true && matchMiss.totalMatches === 0);
    assert.match(matchMiss.text, /0 处 — 原件全文确无该关键词/);

    // Block-level match hit & 0-match
    const blkHit = readBlockFull(aLong.id, { part: 'assistant', match: tailMarker });
    assert.ok(blkHit && blkHit.verifiedFull === true && (blkHit.totalMatches ?? 0) >= 1);
    assert.match(blkHit.text, new RegExp(tailMarker));
    const blkMiss = readBlockFull(aLong.id, { part: 'assistant', match: 'NO_SUCH_PHRASE_XYZ' });
    assert.ok(blkMiss && blkMiss.verifiedFull === true && blkMiss.totalMatches === 0);

    // exposeEscapeHatch=false must keep link & truncation notice WITHOUT leaking memory_read_* tool names
    const recNoHatch = await orchestrateCrossSessionRecall({
      query: 'PAGINATION_SPEC_ANCHOR_77 architecture plan',
      sessionId: s3.id,
      recall: true,
      exposeEscapeHatch: false,
    });
    assert.match(recNoHatch.recallBlock, /link: sessionId=/);
    assert.match(recNoHatch.recallBlock, /截断提示/);
    assert.doesNotMatch(recNoHatch.recallBlock, /memory_read_block|memory_read_detail|memory_list_session_blocks/);

    // executeMemoryVerifyTool: all 4 tools + scope isolation enforcement
    assert.equal(MEMORY_VERIFY_TOOLS.length, 4);
    const vList = executeMemoryVerifyTool('memory_list_session_blocks', { sessionId: sLong.id }, { allowedSessionIds: new Set([sLong.id]) });
    assert.equal(vList.ok, true);
    assert.match(vList.text, new RegExp(aLong.id));
    assert.match(vList.text, new RegExp(dmSnap.id));

    const vDet = executeMemoryVerifyTool('memory_read_detail', { detailId: dmSnap.id, match: 'Amortiz' }, { allowedSessionIds: new Set([sLong.id]) });
    assert.equal(vDet.ok, true);
    assert.equal(vDet.meta?.verifiedFull, true);
    assert.equal(vDet.meta?.totalMatches, 0);

    const vBlk = executeMemoryVerifyTool('memory_read_block', { blockId: aLong.id, part: 'assistant', match: tailMarker }, { allowedSessionIds: new Set([sLong.id]) });
    assert.equal(vBlk.ok, true);
    assert.equal(vBlk.meta?.verifiedFull, true);

    // 6c. Pure FTS5 detail_fts: 4x delta_tok boost outranks static passer-by, Git-style payload rendering, backfill, scope & zero-orphan cleanup
    const sStatic = mem.createSession({ title: 'Static Incident List' });
    const uStatic = mem.addNode(sStatic.id, { parentId: null, role: 'user', content: 'Visit incidents page.' });
    const aStatic = mem.addNode(sStatic.id, { parentId: uStatic.id, role: 'assistant', content: 'Viewed static page.' });
    const dmStatic = saveBlockDetail({
      id: 'dt-static-passerby',
      sessionId: sStatic.id,
      blockId: aStatic.id,
      nodeId: aStatic.id,
      kind: 'tool_call',
      toolName: 'browser_a11y_snapshot',
      title: 'Steps 1-2 · Incidents View',
      payload: {
        format: 'git_a11y_v2',
        trajectory_id: sStatic.id,
        page_title: 'Incidents View',
        step_range: '1-2',
        outcome: 'success',
        delta_summary: '',
        base_snapshot: {
          steps: [1],
          pruned_tree: "RootWebArea 'Incidents View'\n  button 'Personalize Form'\n  menuitem 'Filters', expanded=False",
        },
        step_diffs: [],
      },
    });

    const sDelta = mem.createSession({ title: 'Opened Personalize Form' });
    const uDelta = mem.addNode(sDelta.id, { parentId: null, role: 'user', content: 'Customize incident form.' });
    const aDelta = mem.addNode(sDelta.id, { parentId: uDelta.id, role: 'assistant', content: 'Opened dialog.' });
    const dmDelta = saveBlockDetail({
      id: 'dt-delta-opened',
      sessionId: sDelta.id,
      blockId: aDelta.id,
      nodeId: aDelta.id,
      kind: 'tool_call',
      toolName: 'browser_a11y_snapshot',
      title: 'Steps 1-4 · Incidents View',
      payload: {
        format: 'git_a11y_v2',
        trajectory_id: sDelta.id,
        page_title: 'Incidents View',
        step_range: '1-4',
        outcome: 'success',
        delta_summary: "s2 click(button 'Personalize Form') -> +dialog 'Personalize Form' | items: Assigned to, Cost\ns3 click(menuitem 'Filters') -> +menu 'Filters' | items: Incident Mobile, Incident Portal",
        base_snapshot: {
          steps: [1],
          pruned_tree: "RootWebArea 'Incidents View'\n  button 'Personalize Form'\n  menuitem 'Filters', expanded=False",
        },
        step_diffs: [
          {
            step: 2,
            grounded_action: "click(button 'Personalize Form')",
            changed: ["~menuitem 'Filters': expanded=False -> expanded=True"],
            added: ["dialog 'Personalize Form'", "  checkbox 'Assigned to', checked", "  checkbox 'Cost'"],
            removed_count: 0,
          },
        ],
      },
      indexDeltaText: "s2 click(button 'Personalize Form') -> +dialog 'Personalize Form' | items: Assigned to, Cost\ns3 click(menuitem 'Filters') -> +menu 'Filters' | items: Incident Mobile, Incident Portal",
    });

    // Git-style rendering surfaces transitions summary & diffs before base snapshot
    const renderedGit = readBlockDetail(dmDelta.id, { maxChars: 4000 });
    assert.ok(renderedGit);
    assert.match(renderedGit.text, /\[State Transitions Summary\]/);
    assert.match(renderedGit.text, /\[Step Diffs\]/);
    assert.match(renderedGit.text, /~CHANGED:/);
    assert.match(renderedGit.text, /\+NEW:/);
    assert.match(renderedGit.text, /\[Base Snapshot/);
    assert.ok(renderedGit.text.indexOf('[Step Diffs]') < renderedGit.text.indexOf('[Base Snapshot'));

    // 4x delta_tok boost must rank dmDelta (#1) above dmStatic when both mention 'Personalize Form'
    const ftsHits = searchBlockDetails('Personalize Form', {
      allowedSessionIds: new Set([sStatic.id, sDelta.id]),
    });
    assert.ok(ftsHits.length >= 2);
    assert.equal(ftsHits[0].detailId, dmDelta.id, 'Delta-matched detail must outrank static passer-by');
    assert.equal(ftsHits[0].matchedInDelta, true);
    assert.equal(ftsHits[0].matchMode, 'strict');
    assert.equal(ftsHits[1].detailId, dmStatic.id);
    assert.equal(ftsHits[1].matchedInDelta, false);
    assert.equal(ftsHits[1].matchMode, 'strict');

    // 3-word non-existent query must have 0 strict hits AND filter out 1-word relaxed noise
    const noisyHits = searchBlockDetails('Alpha Beta Personalize', {
      allowedSessionIds: new Set([sStatic.id, sDelta.id]),
    });
    assert.equal(noisyHits.length, 0, '3-word query with only 1 matching word must filter out 1-word relaxed noise');

    // 2-word query with 0 strict hits in sStatic-only scope must clearly advertise 0 exact matches + relaxed fallback
    const vSearchRelaxed = executeMemoryVerifyTool(
      'memory_search_details',
      { query: 'Personalize Nonexistent' },
      { allowedSessionIds: new Set([sStatic.id]) },
    );
    assert.equal(vSearchRelaxed.ok, true);
    assert.equal(vSearchRelaxed.meta?.strictCount, 0);
    assert.match(vSearchRelaxed.text, /精确全词命中: 0 条/);
    assert.match(vSearchRelaxed.text, /部分词匹配/);

    // executeMemoryVerifyTool('memory_search_details') respects scope isolation
    const vSearchOk = executeMemoryVerifyTool(
      'memory_search_details',
      { query: 'Incident Mobile' },
      { allowedSessionIds: new Set([sDelta.id]) },
    );
    assert.equal(vSearchOk.ok, true);
    assert.match(vSearchOk.text, /dt-delta-opened/);
    assert.match(vSearchOk.text, /状态变化命中/);

    const vSearchDenied = executeMemoryVerifyTool(
      'memory_search_details',
      { query: 'Incident Mobile' },
      { allowedSessionIds: new Set([s1.id]) },
    );
    assert.equal(vSearchDenied.ok, true);
    assert.equal(vSearchDenied.meta?.count, 0, 'Out-of-scope detail must never leak via memory_search_details');

    const vSearchStaticOnly = executeMemoryVerifyTool(
      'memory_search_details',
      { query: 'Incident Mobile' },
      { allowedSessionIds: new Set([sStatic.id]) },
    );
    assert.equal(vSearchStaticOnly.ok, true);
    assert.ok(!(vSearchStaticOnly.meta?.detailIds || []).includes(dmDelta.id), 'sDelta detail must never leak into sStatic-only scope');

    // Out-of-scope session must be rejected across read/list tools
    const deniedScope = { allowedSessionIds: new Set([s1.id]) };
    assert.equal(executeMemoryVerifyTool('memory_list_session_blocks', { sessionId: sLong.id }, deniedScope).ok, false);
    assert.equal(executeMemoryVerifyTool('memory_read_detail', { detailId: dmSnap.id, match: 'SSD' }, deniedScope).ok, false);
    assert.equal(executeMemoryVerifyTool('memory_read_block', { blockId: aLong.id }, deniedScope).ok, false);

    // Backfill rebuilds detail_fts cleanly after wipe
    mem.db.runRaw('DELETE FROM detail_fts');
    const bf = backfillDetailFts();
    assert.ok(bf.indexed >= 4, `Expected backfillDetailFts to restore details, got ${bf.indexed}`);
    assert.equal(searchBlockDetails('Incident Mobile')[0]?.detailId, dmDelta.id);

    // Privacy zero-orphan cleanup on removeNodeDetails & deleteSession
    removeNodeDetails(sDelta.id, [aDelta.id]);
    assert.equal(
      searchBlockDetails('Incident Mobile').some((h) => h.detailId === dmDelta.id),
      false,
      'removeNodeDetails must remove dmDelta from searchBlockDetails',
    );
    const ftsLeftDelta = mem.db.queryRaw('SELECT count(*) AS cnt FROM detail_fts WHERE detail_id = ?', dmDelta.id);
    assert.equal(ftsLeftDelta[0]?.cnt, 0, 'removeNodeDetails must leave zero orphan rows in detail_fts');

    // 7. Physical privacy cleanup on session delete
    const detDir = path.join(mem.detailsDir, s2.id);
    assert.ok(fs.existsSync(detDir));
    mem.deleteSession(s2.id);
    assert.equal(fs.existsSync(detDir), false, 'Deleting session must remove physical details/<sid>/ directory');
    assert.equal(
      searchBlockDetails('COLD_DETAIL_TOKEN_99').some((h) => h.sessionId === s2.id),
      false,
      'deleteSession must remove s2 details from searchBlockDetails',
    );
    const ftsLeftS2 = mem.db.queryRaw('SELECT count(*) AS cnt FROM detail_fts WHERE session_id = ?', s2.id);
    assert.equal(ftsLeftS2[0]?.cnt, 0, 'deleteSession must leave zero orphan rows in detail_fts');
  } finally {
    mem.close();
    await rm(tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});

test('multi-instance standalone isolation: sequential openStandaloneMemory hooks & zero cross-DB leakage', async () => {
  const dir1 = await mkdtemp(path.join(os.tmpdir(), 'memory-manage-iso1-'));
  const dir2 = await mkdtemp(path.join(os.tmpdir(), 'memory-manage-iso2-'));
  let mem1 = null;
  let mem2 = null;
  try {
    mem1 = openStandaloneMemory({ dataDir: dir1 });
    const s1 = mem1.createSession({ title: 'Instance One' });
    const u1 = mem1.addNode(s1.id, { parentId: null, role: 'user', content: 'Project OrionX7791 launch notes.' });
    mem1.addNode(s1.id, { parentId: u1.id, role: 'assistant', content: 'Acknowledged OrionX7791.' });
    const hit1 = await hybridSearchChunks('OrionX7791', { limit: 5 });
    assert.equal(hit1.hits.length, 1);
    mem1.close();
    mem1 = null;

    mem2 = openStandaloneMemory({ dataDir: dir2 });
    const s2 = mem2.createSession({ title: 'Instance Two' });
    const u2 = mem2.addNode(s2.id, { parentId: null, role: 'user', content: 'Catalog LyraQ8842 shipping manifest.' });
    const a2a = mem2.addNode(s2.id, { parentId: u2.id, role: 'assistant', content: 'First answer LyraQ8842.' });
    const a2b = mem2.addNode(s2.id, { parentId: u2.id, role: 'assistant', content: 'Second answer LyraQ8842.' });

    // Write-through hooks must work on the second standalone host in the same process
    const hit2 = await hybridSearchChunks('LyraQ8842', { limit: 5 });
    assert.ok(hit2.hits.some((h) => h.sessionId === s2.id), 'Second standalone instance must index nodes via write-through');
    const leak = await hybridSearchChunks('OrionX7791', { limit: 5 });
    assert.equal(leak.hits.length, 0, 'Closed DB1 tokens must not leak into DB2');

    // Branch switch hook must fire on the second instance
    mem2.setLeaf(s2.id, a2a.id);
    assert.equal(getBlock(a2a.id)?.isActive, true);
    assert.equal(getBlock(a2b.id)?.isActive, false);

    // Detail cleanup on deleteSession must fire on the second instance
    const dm = saveBlockDetail({
      sessionId: s2.id,
      blockId: a2a.id,
      nodeId: a2a.id,
      kind: 'tool_call',
      toolName: 'bash',
      title: 'iso2 detail',
      payload: { output: 'ISO2_DETAIL_SECRET' },
    });
    assert.equal(searchBlockDetails('ISO2_DETAIL_SECRET').length, 1);
    const detDir = path.join(mem2.detailsDir, s2.id);
    assert.ok(fs.existsSync(detDir));
    mem2.deleteSession(s2.id);
    assert.equal(fs.existsSync(detDir), false);
    assert.equal(searchBlockDetails('ISO2_DETAIL_SECRET').length, 0);
    assert.equal(readBlockDetail(dm.id), null);
  } finally {
    mem1?.close();
    mem2?.close();
    await rm(dir1, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
    await rm(dir2, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});

test('standalone SQLite: nested transaction poison rollback & boolean WHERE binding', async () => {
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'memory-manage-tx-'));
  const mem = openStandaloneMemory({ dataDir: tmpDir });
  try {
    const s = mem.createSession({ title: 'Tx & Bool Test' });
    const u = mem.addNode(s.id, { parentId: null, role: 'user', content: 'Hello world' });
    const a1 = mem.addNode(s.id, { parentId: u.id, role: 'assistant', content: 'Answer 1' });
    const a2 = mem.addNode(s.id, { parentId: u.id, role: 'assistant', content: 'Answer 2' });
    mem.setLeaf(s.id, a1.id);

    // Boolean WHERE binding must work without node:sqlite TypeError
    const activeBlocks = mem.db.all('blocks', { sessionId: s.id, isActive: true });
    assert.equal(activeBlocks.length, 1);
    assert.equal(activeBlocks[0].id, a1.id);
    const inactiveBlocks = mem.db.all('blocks', { sessionId: s.id, isActive: false });
    assert.equal(inactiveBlocks.length, 1);
    assert.equal(inactiveBlocks[0].id, a2.id);

    await upsertProfileFact({ category: 'constraint', fact: 'Pinned boolean test rule', pinned: true });
    await upsertProfileFact({ category: 'preference', fact: 'Unpinned boolean test pref', pinned: false });
    assert.equal(mem.db.all('userProfileFacts', { pinned: true }).length, 1);
    assert.equal(mem.db.all('userProfileFacts', { pinned: false }).length, 1);

    // Nested transaction poison semantics: swallowed inner error must still roll back outer tx
    assert.throws(() => {
      mem.db.transaction(() => {
        mem.db.upsert('meta', { key: 'poison_probe', value: 'should_rollback' });
        try {
          mem.db.transaction(() => {
            throw new Error('inner failure');
          });
        } catch {
          // caller swallows inner failure
        }
      });
    }, /failed nested transaction/);
    assert.equal(mem.db.get('meta', { key: 'poison_probe' }), null, 'Outer transaction must have rolled back');
  } finally {
    mem.close();
    await rm(tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});

test('fail-closed allowedSessionIds, >200 fuzzy isolation, single-line match windowing & normalizeUsage', async () => {
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'memory-manage-scope-'));
  const mem = openStandaloneMemory({ dataDir: tmpDir });
  try {
    const s = mem.createSession({ title: 'Sensitive Session' });
    const u = mem.addNode(s.id, { parentId: null, role: 'user', content: 'Secret project codename HYPERION_ZEPHYR_88.' });
    const a = mem.addNode(s.id, { parentId: u.id, role: 'assistant', content: 'Noted HYPERION_ZEPHYR_88.' });
    const singleLineBig = `${'A'.repeat(15_000)} NEEDLE_AT_OFFSET_15K ${'B'.repeat(5_000)}`;
    const dm = saveBlockDetail({
      sessionId: s.id,
      blockId: a.id,
      nodeId: a.id,
      kind: 'tool_call',
      toolName: 'dump',
      title: 'minified single line payload',
      payload: { output: singleLineBig },
    });
    await upsertProfileFact({
      category: 'project',
      fact: 'Working on HYPERION_ZEPHYR_88',
      sourceSessionId: s.id,
      sourceBlockId: a.id,
      pinned: false,
    });

    // Empty allowedSessionIds must fail closed (deny all, never fail open)
    const emptyScope = new Set();
    assert.equal((await hybridSearchChunks('HYPERION_ZEPHYR_88', { allowedSessionIds: emptyScope })).hits.length, 0);
    assert.equal(searchBlockDetails('NEEDLE_AT_OFFSET_15K', { allowedSessionIds: emptyScope }).length, 0);
    assert.equal(readBlockFull(a.id, { allowedSessionIds: emptyScope }), null);
    assert.equal(readBlockDetail(dm.id, { allowedSessionIds: emptyScope }), null);
    assert.equal(listSessionBlockIndex(s.id, { allowedSessionIds: emptyScope }).length, 0);
    assert.equal(executeMemoryVerifyTool('memory_read_block', { blockId: a.id }, { allowedSessionIds: emptyScope }).ok, false);
    const profEmpty = await matchProfileFacts('HYPERION_ZEPHYR_88', { allowedSessionIds: emptyScope, includePinned: false });
    assert.equal(profEmpty.items.length, 0);

    // >200-session allowedSessionIds excluding `s.id` must NOT leak `s` via zero-config fuzzy fallback
    const bigUnrelatedScope = new Set(Array.from({ length: 250 }, (_, i) => `other-session-${i}`));
    const fuzzyRes = await hybridSearchChunks('HYPERION_ZEPHY_88', { allowedSessionIds: bigUnrelatedScope });
    assert.equal(fuzzyRes.hits.length, 0, 'Zero-config fuzzy fallback must enforce allowedSessionIds when size > 200');

    // Single-line 20K payload match must center around offset 15K instead of truncating it away
    const matched = readBlockDetail(dm.id, { match: 'NEEDLE_AT_OFFSET_15K' });
    assert.ok(matched && matched.verifiedFull === true && matched.totalMatches === 1);
    assert.match(matched.text, /NEEDLE_AT_OFFSET_15K/, 'Oversized single-line match must include centered match substring');

    // normalizeUsage preserves prompt_cache_hit_tokens, prompt_cache_miss_tokens & reasoning_tokens
    const uNorm = normalizeUsage({
      prompt_tokens: 1000,
      completion_tokens: 200,
      prompt_cache_hit_tokens: 600,
      completion_tokens_details: { reasoning_tokens: 150 },
    });
    assert.ok(uNorm);
    assert.equal(uNorm.prompt_tokens, 1000);
    assert.equal(uNorm.completion_tokens, 200);
    assert.equal(uNorm.total_tokens, 1200);
    assert.equal(uNorm.prompt_cache_hit_tokens, 600);
    assert.equal(uNorm.prompt_cache_miss_tokens, 400);
    assert.equal(uNorm.reasoning_tokens, 150);
  } finally {
    mem.close();
    await rm(tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});
