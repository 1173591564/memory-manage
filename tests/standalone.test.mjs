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
import crypto from 'node:crypto';
import fs from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import {
  MEMORY_VERIFY_TOOLS,
  applyUtilityEma,
  backfillDetailFts,
  buildDeterministicCoreDigest,
  buildTimelineHeader,
  classifyFollowupSignal,
  clearFeedbackLearnerState,
  computeFactRetentionScore,
  computeSessionBlocks,
  executeMemoryVerifyTool,
  exportAllProfileFacts,
  formatCoreProfileDigestForPrompt,
  formatProfileFactsForPrompt,
  getBlock,
  getBlockSignalsBatch,
  getCoreProfileDigest,
  getPendingFeedbackTrace,
  hasNestedRelationCue,
  hybridSearchChunks,
  importProfileFacts,
  indexDetailMetaSlice,
  isEvolutionQuery,
  listBlockDetails,
  listProfileFacts,
  listSessionBlockIndex,
  markBlockSuperseded,
  matchProfileFacts,
  normalizeUsage,
  openStandaloneMemory,
  orchestrateCrossSessionRecall,
  pruneExcessProfileFacts,
  readBlockDetail,
  readBlockFull,
  recallCrossSessionMemory,
  recordTurnRecallTrace,
  refreshCoreProfileDigest,
  removeNodeDetails,
  saveBlockDetail,
  saveMemoryCheckpoint,
  searchBlockDetails,
  selectExistingFactsForExtraction,
  supersedeProfileFact,
  updateBlockUtility,
  updateProfileFact,
  updateProfileFactUtility,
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

test('mvp-4 phase 1: v6->v7 zero-reembed upgrade, block signal preservation, L1 version chain, sortBy & dual-view timeline', async () => {
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'memory-manage-mvp4-p1-'));
  let mem = null;
  try {
    // 1. Pre-populate a legacy v6 SQLite schema (without v7 columns) + an existing vector BLOB in searchChunks
    const dbPath = path.join(tmpDir, 'memory.db');
    const raw = new DatabaseSync(dbPath);
    raw.exec(`
      CREATE TABLE sessions (
        id TEXT PRIMARY KEY,
        title TEXT,
        model TEXT,
        createdAt INTEGER,
        updatedAt INTEGER,
        leafId TEXT,
        hermesId TEXT,
        hermesGen INTEGER,
        deepSeedPending INTEGER
      );
      CREATE TABLE nodes (
        id TEXT PRIMARY KEY,
        sessionId TEXT,
        parentId TEXT,
        role TEXT,
        content TEXT,
        reasoning TEXT,
        model TEXT,
        createdAt INTEGER,
        deep INTEGER,
        artifactHtml TEXT,
        tools TEXT,
        files TEXT,
        annotations TEXT,
        serverCalls TEXT,
        usage TEXT
      );
      CREATE TABLE blocks (
        id TEXT PRIMARY KEY,
        sessionId TEXT,
        userNodeId TEXT,
        assistantNodeId TEXT,
        turnIndex INTEGER,
        isActive INTEGER,
        hasDetails INTEGER,
        detailSummary TEXT,
        createdAt INTEGER,
        updatedAt INTEGER
      );
      CREATE TABLE userProfileFacts (
        id TEXT PRIMARY KEY,
        category TEXT,
        fact TEXT,
        sourceSessionId TEXT,
        sourceBlockId TEXT,
        pinned INTEGER,
        confidence REAL,
        vecModel TEXT,
        vecDim INTEGER,
        vecCodec TEXT,
        vecScale REAL,
        vec BLOB,
        createdAt INTEGER,
        updatedAt INTEGER
      );
      CREATE TABLE searchChunks (
        id TEXT PRIMARY KEY,
        sessionId TEXT,
        nodeId TEXT,
        blockId TEXT,
        turnIndex INTEGER,
        sliceType TEXT,
        kind TEXT,
        role TEXT,
        title TEXT,
        section TEXT,
        chunkIndex INTEGER,
        sourceCreatedAt INTEGER,
        isActive INTEGER,
        content TEXT,
        tokens TEXT,
        contentHash TEXT,
        vecModel TEXT,
        vecDim INTEGER,
        vecCodec TEXT,
        vecScale REAL,
        vec BLOB,
        updatedAt INTEGER
      );
    `);
    const legacyContent = 'legacy vec probe';
    const legacyTitle = 'Legacy Session';
    const legacyHash = crypto
      .createHash('sha256')
      .update(`v2\n${legacyTitle}\n\n${legacyContent}`)
      .digest('hex')
      .slice(0, 16);
    const sampleVec = Buffer.from([10, 20, 30, 40]);
    raw.prepare(
      'INSERT INTO sessions (id, title, model, createdAt, updatedAt, leafId) VALUES (?, ?, ?, ?, ?, ?)',
    ).run('legacy-sess', legacyTitle, 'default', 1700000000000, 1700000000000, 'legacy-node');
    raw.prepare(
      'INSERT INTO nodes (id, sessionId, parentId, role, content, createdAt) VALUES (?, ?, ?, ?, ?, ?)',
    ).run('legacy-node', 'legacy-sess', null, 'user', legacyContent, 1700000000000);
    raw.prepare(
      'INSERT INTO searchChunks (id, sessionId, nodeId, blockId, turnIndex, sliceType, kind, role, title, section, chunkIndex, sourceCreatedAt, isActive, content, tokens, contentHash, vecModel, vecDim, vecCodec, vecScale, vec, updatedAt) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
    ).run(
      'legacy-sess:legacy-node:0', 'legacy-sess', 'legacy-node', 'legacy-node', 0, 'message',
      'message', 'user', legacyTitle, '', 0, 1700000000000, 1,
      legacyContent, legacyContent, legacyHash, 'test-model', 4, 'i8', 0.01, sampleVec, 1700000000000,
    );
    raw.prepare(
      'INSERT INTO userProfileFacts (id, category, fact, confidence, pinned, createdAt, updatedAt) VALUES (?, ?, ?, ?, ?, ?, ?)',
    ).run('legacy-pf-1', 'preference', 'Legacy preference before v7', 0.9, 0, 1700000000000, 1700000000000);
    raw.close();

    // Open with standalone v7: must migrate in-place WITHOUT clearing searchChunks vectors
    mem = openStandaloneMemory({ dataDir: tmpDir });
    const legacyChunk = mem.db.get('searchChunks', { id: 'legacy-sess:legacy-node:0' });
    assert.ok(legacyChunk && legacyChunk.vec && legacyChunk.vecDim === 4 && legacyChunk.vecModel === 'test-model', 'v6->v7 upgrade must preserve existing searchChunks vectors (Zero-Re-Embed)');
    const legacyFact = listProfileFacts().find((f) => f.id === 'legacy-pf-1');
    assert.ok(legacyFact && legacyFact.status === 'active', 'Legacy userProfileFacts rows must default to status=active');

    // 2. Block signal preservation across pending -> paired transition and subsequent syncSessionBlocks
    const sPres = mem.createSession({ title: 'Signal Preservation' });
    const uPres = mem.addNode(sPres.id, { parentId: null, role: 'user', content: 'Preserve dynamic utility state please.' });
    assert.equal(updateBlockUtility(uPres.id, { utilityBias: 0.42, utilityCount: 3, hubNoiseCount: 1, lastHelpfulAt: 1710000000000 }), true);
    const aPres = mem.addNode(sPres.id, { parentId: uPres.id, role: 'assistant', content: 'Acknowledged pairing.' });
    const pairedBlock = getBlock(aPres.id);
    assert.ok(pairedBlock, 'Paired block must exist');
    assert.equal(pairedBlock.utilityBias, 0.42, 'Pending user block utilityBias must migrate onto paired assistant block');
    assert.equal(pairedBlock.utilityCount, 3);
    assert.equal(pairedBlock.hubNoiseCount, 1);
    assert.equal(pairedBlock.lastHelpfulAt, 1710000000000);

    // Adding a second turn triggers syncSessionBlocks again — earlier block signals must remain intact
    const uPres2 = mem.addNode(sPres.id, { parentId: aPres.id, role: 'user', content: 'Second turn in same session.' });
    mem.addNode(sPres.id, { parentId: uPres2.id, role: 'assistant', content: 'Second reply.' });
    const afterSync = getBlock(aPres.id);
    assert.equal(afterSync?.utilityBias, 0.42, 'syncSessionBlocks must not wipe existing block utilityBias');
    assert.equal(afterSync?.utilityCount, 3);

    // 3. Multi-date sessions + L1 version chain + supersededByBlockId demotion vs evolution exemption + sortBy + dual-view timeline
    const tsJan = Date.parse('2026-01-10T10:00:00Z');
    const tsMar = Date.parse('2026-03-15T10:00:00Z');
    const tsMay = Date.parse('2026-05-20T10:00:00Z');

    const sJan = mem.createSession({ title: 'January Drink Note' });
    const uJan = mem.addNode(sJan.id, {
      parentId: null,
      role: 'user',
      content: 'My favorite morning drink is oat latte espresso brew every workday.',
      createdAt: tsJan,
    });
    const aJan = mem.addNode(sJan.id, {
      parentId: uJan.id,
      role: 'assistant',
      content: 'Noted: oat latte espresso brew.',
      createdAt: tsJan + 1000,
    });

    const sMar = mem.createSession({ title: 'March Drink Shift' });
    const uMar = mem.addNode(sMar.id, {
      parentId: null,
      role: 'user',
      content: 'Switching my favorite morning drink from oat latte espresso brew to matcha green tea now.',
      createdAt: tsMar,
    });
    const aMar = mem.addNode(sMar.id, {
      parentId: uMar.id,
      role: 'assistant',
      content: 'Updated your morning drink to matcha green tea.',
      createdAt: tsMar + 1000,
    });

    const sMay = mem.createSession({ title: 'May Drink Final' });
    const uMay = mem.addNode(sMay.id, {
      parentId: null,
      role: 'user',
      content: 'Actually my favorite morning drink is now pure cold brew black coffee instead of matcha.',
      createdAt: tsMay,
    });
    const aMay = mem.addNode(sMay.id, {
      parentId: uMay.id,
      role: 'assistant',
      content: 'Got it, favorite morning drink is pure cold brew black coffee.',
      createdAt: tsMay + 1000,
    });

    // L1 version chain: upsert Jan -> update Mar (recordHistory) -> update May (recordHistory)
    const pfDrink = await upsertProfileFact({
      category: 'preference',
      fact: 'Morning drink: oat latte espresso brew',
      sourceSessionId: sJan.id,
      sourceNodeId: uJan.id,
      sourceBlockId: aJan.id,
    });
    const pfMar = await updateProfileFact(pfDrink.id, {
      fact: 'Morning drink: matcha green tea',
      sourceSessionId: sMar.id,
      sourceNodeId: uMar.id,
      sourceBlockId: aMar.id,
      recordHistory: true,
    });
    assert.ok(pfMar && pfMar.history && pfMar.history.length === 1);
    assert.match(pfMar.history[0].fact, /oat latte/);
    assert.equal(getBlock(aJan.id)?.supersededByBlockId, aMar.id, 'Updating L1 fact with new sourceBlockId must mark old block superseded');

    const pfMay = await updateProfileFact(pfDrink.id, {
      fact: 'Morning drink: pure cold brew black coffee',
      sourceSessionId: sMay.id,
      sourceNodeId: uMay.id,
      sourceBlockId: aMay.id,
      recordHistory: true,
    });
    assert.ok(pfMay && pfMay.history && pfMay.history.length === 2);
    assert.equal(getBlock(aMar.id)?.supersededByBlockId, aMay.id);
    assert.equal(getBlockSignalsBatch([aJan.id, aMar.id, aMay.id]).get(aJan.id)?.supersededByBlockId, aMar.id);

    // formatProfileFactsForPrompt includes inline history trail
    const formattedProfile = formatProfileFactsForPrompt([{
      ...pfMay,
      score: 1,
      matchType: 'pinned',
    }]);
    assert.match(formattedProfile, /演变前曾为/);
    assert.match(formattedProfile, /oat latte/);

    // supersedeProfileFact soft-hides from active list while keeping in includeSuperseded
    const pfTemp = await upsertProfileFact({
      category: 'habit',
      fact: 'Temporary keto diet trial',
      sourceSessionId: sJan.id,
      sourceBlockId: aJan.id,
    });
    assert.equal(supersedeProfileFact(pfTemp.id, { newBlockId: aMay.id }), true);
    assert.equal(listProfileFacts().some((f) => f.id === pfTemp.id), false, 'Superseded fact must not appear in default active listProfileFacts()');
    assert.equal(listProfileFacts({ includeSuperseded: true }).some((f) => f.id === pfTemp.id && f.status === 'superseded'), true);

    // Search: superseded block is penalized on normal factual queries, exempt on evolution queries
    const scopeDrinks = new Set([sJan.id, sMar.id, sMay.id]);
    const normalRes = await hybridSearchChunks('favorite morning drink', {
      allowedSessionIds: scopeDrinks,
      limit: 6,
      useRerank: false,
    });
    assert.ok(normalRes.hits.length >= 3);
    assert.equal(normalRes.hits[0].sessionId, sMay.id, 'Active May block must outrank superseded Jan/Mar blocks on normal factual query');
    assert.equal(normalRes.hits.find((h) => h.sessionId === sJan.id)?.supersededByBlockId, aMay.id);

    assert.equal(isEvolutionQuery('How did my favorite morning drink change previously?'), true);
    assert.equal(isEvolutionQuery('我之前为什么换了喜欢的饮品？'), true);
    assert.equal(isEvolutionQuery('What is my favorite morning drink?'), false);

    // sortBy time_asc & time_desc
    const ascRes = await hybridSearchChunks('favorite morning drink', {
      allowedSessionIds: scopeDrinks,
      limit: 6,
      useRerank: false,
      includeSuperseded: true,
      sortBy: 'time_asc',
    });
    assert.equal(ascRes.hits[0].sessionId, sJan.id, 'sortBy=time_asc must place Jan first');
    assert.equal(ascRes.hits[ascRes.hits.length - 1].sessionId, sMay.id, 'sortBy=time_asc must place May last');

    const descRes = await hybridSearchChunks('favorite morning drink', {
      allowedSessionIds: scopeDrinks,
      limit: 6,
      useRerank: false,
      includeSuperseded: true,
      sortBy: 'time_desc',
    });
    assert.equal(descRes.hits[0].sessionId, sMay.id, 'sortBy=time_desc must place May first');
    assert.equal(descRes.hits[descRes.hits.length - 1].sessionId, sJan.id, 'sortBy=time_desc must place Jan last');

    // Dual-view timeline header + chronological body ordering in recallCrossSessionMemory
    const tl = buildTimelineHeader([
      { relRank: 1, labelPrefix: '历史', sourceDate: '2026-05-20', sourceCreatedAt: tsMay, title: 'May Drink Final' },
      { relRank: 2, labelPrefix: '历史', sourceDate: '2026-01-10', sourceCreatedAt: tsJan, title: 'January Drink Note', superseded: true },
    ]);
    assert.match(tl, /【证据时间轴/);
    assert.ok(tl.indexOf('2026-01-10') < tl.indexOf('2026-05-20'), 'Timeline overview must sort chronologically OLD -> NEW');
    assert.match(tl, /最相关/);
    assert.match(tl, /已被后续更新取代/);

    // Same-date entries return empty timeline header (zero overhead when no multi-date span)
    assert.equal(
      buildTimelineHeader([
        { relRank: 1, labelPrefix: '历史', sourceDate: '2026-05-20', title: 'A' },
        { relRank: 2, labelPrefix: '历史', sourceDate: '2026-05-20', title: 'B' },
      ]),
      '',
    );

    const recalled = await recallCrossSessionMemory({
      query: 'How did my favorite morning drink evolve?',
      allowedSessionIds: scopeDrinks,
      limit: 4,
      useRerank: false,
    });
    assert.ok(recalled.items.length >= 2);
    assert.match(recalled.promptBlock, /【证据时间轴/);
    const posJan = recalled.promptBlock.indexOf('January Drink Note');
    const posMay = recalled.promptBlock.indexOf('May Drink Final');
    // Both timeline header and body entries must place Jan before May
    assert.ok(posJan > 0 && posMay > posJan, 'Dual-view recall block must present older Jan record before newer May record');
    assert.match(recalled.promptBlock, /最新记录/);
    assert.match(recalled.promptBlock, /已被后续更新取代/);
  } finally {
    mem?.close();
    await rm(tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});

test('mvp-4 phase 2: >120 extraction window, smart 200-fact utility eviction & scoped <=200-char core digest', async () => {
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'memory-manage-mvp4-p2-'));
  const mem = openStandaloneMemory({ dataDir: tmpDir });
  try {
    // 1. selectExistingFactsForExtraction eliminates >120 blind spot
    const now = Date.now();
    const syntheticFacts = Array.from({ length: 160 }, (_, idx) => ({
      id: `pf-syn-${idx}`,
      category: 'preference',
      fact: idx === 155
        ? 'Strictly avoids lactose and uses oat milk for espresso drinks'
        : `Routine note number ${idx} about general topic alpha`,
      sourceSessionId: null,
      sourceBlockId: null,
      pinned: idx === 0,
      confidence: 0.9,
      status: 'active',
      createdAt: now - idx * 60_000,
      updatedAt: now - idx * 60_000,
    }));
    const selected = selectExistingFactsForExtraction(
      syntheticFacts,
      'Today I switched my espresso order because of lactose intolerance.',
      120,
    );
    assert.equal(selected.length, 120);
    assert.ok(selected.some((f) => f.id === 'pf-syn-0'), 'Pinned fact must always stay in extraction window');
    assert.ok(selected.some((f) => f.id === 'pf-syn-155'), 'Topic-matching older fact #155 must survive into 120-fact extraction window');

    // 2. Smart utility eviction keeps durable high-utility identity/constraint facts & soft-marks excess as forgotten
    const oldTs = now - 120 * 86_400_000;
    const scoreHigh = computeFactRetentionScore({
      category: 'identity',
      confidence: 0.95,
      utilityBias: 0.8,
      helpfulCount: 4,
      updatedAt: oldTs,
      createdAt: oldTs,
    }, now);
    const scoreLow = computeFactRetentionScore({
      category: 'preference',
      confidence: 0.5,
      utilityBias: -0.6,
      helpfulCount: 0,
      updatedAt: oldTs,
      createdAt: oldTs,
    }, now);
    assert.ok(scoreHigh > scoreLow, 'High-utility identity fact must outscore low-utility stale preference');

    // Insert 12 facts directly and prune with small cap=8 to verify retention & soft-forgotten status
    mem.db.transaction(() => {
      mem.db.upsert('userProfileFacts', {
        id: 'pf-keep-identity',
        category: 'identity',
        fact: 'Senior distributed systems engineer based in Tokyo',
        pinned: false,
        confidence: 0.95,
        status: 'active',
        utilityBias: 0.9,
        utilityCount: 5,
        helpfulCount: 5,
        lastHelpfulAt: now,
        createdAt: oldTs,
        updatedAt: oldTs,
      });
      for (let i = 0; i < 11; i += 1) {
        mem.db.upsert('userProfileFacts', {
          id: `pf-filler-${i}`,
          category: 'preference',
          fact: `Disposable low utility filler preference ${i}`,
          pinned: false,
          confidence: 0.4,
          status: 'active',
          utilityBias: -0.5,
          utilityCount: 2,
          helpfulCount: 0,
          lastHelpfulAt: null,
          createdAt: oldTs - i * 1000,
          updatedAt: oldTs - i * 1000,
        });
      }
    });
    const pruned = pruneExcessProfileFacts(8, 50);
    assert.equal(pruned.forgotten, 4);
    const activeAfterPrune = listProfileFacts();
    assert.equal(activeAfterPrune.length, 8);
    assert.ok(activeAfterPrune.some((f) => f.id === 'pf-keep-identity'), 'High-utility identity fact must survive smart eviction');
    const forgottenCount = listProfileFacts({ includeSuperseded: true }).filter((f) => f.status === 'forgotten').length;
    assert.equal(forgottenCount, 4, 'Evicted active facts must be soft-marked forgotten');

    // Clear filler facts for clean core digest test
    for (const f of listProfileFacts({ includeSuperseded: true })) {
      mem.db.delete('userProfileFacts', { id: f.id });
    }

    // 3. Global <=200-char core digest + strict allowedSessionIds scope isolation + zero-domain-word injection
    const sUser = mem.createSession({ title: 'User Background' });
    const u1 = mem.addNode(sUser.id, { parentId: null, role: 'user', content: 'I am an outdoor minimalist architect who prefers concise technical advice.' });
    const a1 = mem.addNode(sUser.id, { parentId: u1.id, role: 'assistant', content: 'Got it.' });

    await upsertProfileFact({
      category: 'identity',
      fact: 'Minimalist architect who loves outdoor trail running',
      sourceSessionId: sUser.id,
      sourceBlockId: a1.id,
    });
    await upsertProfileFact({
      category: 'constraint',
      fact: 'Dislikes verbose fluff; always prefers direct structured takeaways',
      sourceSessionId: sUser.id,
      sourceBlockId: a1.id,
    });

    const detDigest = buildDeterministicCoreDigest(listProfileFacts(), 200);
    assert.ok(detDigest.length > 20 && detDigest.length <= 200);

    const refreshed = await refreshCoreProfileDigest({ force: true });
    assert.ok(refreshed && refreshed.text.length > 20 && refreshed.text.length <= 220);
    assert.match(formatCoreProfileDigestForPrompt(refreshed), /【用户核心底色（常驻）】/);

    // Scope isolation checks
    assert.equal(getCoreProfileDigest({ allowedSessionIds: new Set() }), null, 'Empty allowedSessionIds must fail closed');
    assert.equal(getCoreProfileDigest({ allowedSessionIds: new Set(['unrelated-sid']) }), null, 'Unrelated scope must not leak core digest');
    assert.ok(getCoreProfileDigest({ allowedSessionIds: new Set([sUser.id]) }), 'Matching scope must return core digest');

    // Zero-domain-word generic prompt still receives core digest in orchestrateCrossSessionRecall
    const sCur = mem.createSession({ title: 'Generic Prompt' });
    const recGeneric = await orchestrateCrossSessionRecall({
      query: 'How should I handle a stressful week ahead?',
      sessionId: sCur.id,
      recall: true,
    });
    assert.ok(recGeneric.coreDigest && recGeneric.coreDigest.length > 0);
    assert.match(recGeneric.recallBlock, /【用户核心底色（常驻）】/);
    assert.match(recGeneric.recallBlock, /Minimalist architect/);

    // Fail-closed orchestrateCrossSessionRecall with empty allowedSessionIds must inject zero core digest
    const recEmpty = await orchestrateCrossSessionRecall({
      query: 'How should I handle a stressful week ahead?',
      sessionId: sCur.id,
      recall: true,
      allowedSessionIds: new Set(),
    });
    assert.equal(recEmpty.recallBlock, '');
  } finally {
    mem.close();
    await rm(tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});

test('mvp-4 phase 3: hasNestedRelationCue catches implicit multi-hop chains without 1-hop false positives', () => {
  const positives = [
    'Where did the religion associated with the Bagratuni Dynasty come into existence?',
    'Which language is used as the official language in the country where The Indianapolis Star comes from?',
    'At which educational organization did the author of the Lorentz ether theory receive their education?',
    'What is the birthplace of the person who created Indiana Jones?',
    "What languages does Amber Heard's significant other know how to speak, write, or sign?",
    'Where was the birthplace of the founder of the institution that created Cardinal Stritch University?',
    'what kind of music does "Born in the U.S.A." fall under according to its performer?',
    'Which sports discipline did Jim Kelly specialize in?',
    '我导师毕业的学校的校长是谁？',
    '我同事推荐的那家餐厅在哪个区？',
  ];
  for (const q of positives) {
    assert.equal(hasNestedRelationCue(q), true, `Expected nested relation cue for: ${q}`);
  }

  const negatives = [
    'Which sport is Salem-Keizer Volcanoes associated with?',
    'What is the country of citizenship of Dan Christensen?',
    'Who is the developer of Apple DOS?',
    'Who is the author of David Copperfield?',
    'Who is Igor of Kiev married to?',
    'Can you recommend a good novel for a quiet weekend?',
    '我最喜欢的咖啡品牌是什么？',
  ];
  for (const q of negatives) {
    assert.equal(hasNestedRelationCue(q), false, `Expected NO nested relation cue for 1-hop query: ${q}`);
  }
});

test('mvp-4 phase 4: bounded EMA utility bias, Q1-A1-Q2 / 5-tuple gate, hub-noise cooling & ranking safety', async () => {
  // 1. Bounded EMA convergence & hub-noise cooling
  let q = 0;
  let cnt = 0;
  let hub = 0;
  for (let i = 0; i < 12; i += 1) {
    const s = applyUtilityEma(q, cnt, 1, hub);
    q = s.utilityBias;
    cnt = s.utilityCount;
    hub = s.hubNoiseCount;
  }
  assert.ok(q > 0.9 && q <= 1.0, `Positive EMA must converge inside (0.9, 1.0], got ${q}`);
  assert.equal(cnt, 12);
  assert.equal(hub, 0);

  // Repeated neutral retrievals (r=0) cool down hub noise once >= 3
  let hq = 0;
  let hc = 0;
  let hh = 0;
  for (let i = 0; i < 4; i += 1) {
    const s = applyUtilityEma(hq, hc, 0, hh);
    hq = s.utilityBias;
    hc = s.utilityCount;
    hh = s.hubNoiseCount;
  }
  assert.ok(hq < 0 && hq >= -1.0, `Hub noise cooling after 4 neutral hits must push bias negative, got ${hq}`);
  assert.equal(hh, 4);

  // 2. Fast rule gate: correction, confirmation, 5-tuple deferral & unrelated topic skip
  assert.equal(classifyFollowupSignal('推荐镜头', '建议佳能 RF50', '不对，我早就换成索尼了', false), 'evaluate_3tuple');
  assert.equal(classifyFollowupSignal('推荐镜头', '建议索尼 FE35', '谢谢，就按这个方案买', false), 'evaluate_3tuple');
  assert.equal(classifyFollowupSignal('推荐镜头', '建议索尼 FE35', '为什么？', false), 'defer_5tuple');
  assert.equal(classifyFollowupSignal('推荐镜头', '建议索尼 FE35', '为什么？', true), 'evaluate_3tuple');
  assert.equal(classifyFollowupSignal('推荐镜头', '建议索尼 FE35', '帮我查一下明天的台风路径', false), 'skip');

  // 3. Pending trace ring buffer & delayed A2 capture
  clearFeedbackLearnerState();
  recordTurnRecallTrace({
    sessionId: 'sess-fb-1',
    turnId: 'turn-1',
    query1: 'Which lens should I pack?',
    answer1: 'Pack your Canon 50mm.',
    recalledBlockIds: ['blk-a', 'blk-b'],
    recalledFactIds: ['pf-1'],
    createdAt: Date.now(),
  });
  const tr = getPendingFeedbackTrace('sess-fb-1');
  assert.ok(tr && tr.recalledBlockIds.length === 2);
  tr.delayed = true;
  tr.q2 = 'Why?';
  recordTurnRecallTrace({
    sessionId: 'sess-fb-1',
    turnId: 'turn-2',
    query1: 'Why?',
    answer1: 'Because of your past portrait shoot.',
    recalledBlockIds: [],
    recalledFactIds: [],
    createdAt: Date.now(),
  });
  assert.equal(getPendingFeedbackTrace('sess-fb-1')?.a2, 'Because of your past portrait shoot.');

  // 4. Retrieval ranking integration & anti-false-premise safety
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'memory-manage-mvp4-p4-'));
  const mem = openStandaloneMemory({ dataDir: tmpDir });
  try {
    const sBad = mem.createSession({ title: 'Camera Note A' });
    const uBad = mem.addNode(sBad.id, { parentId: null, role: 'user', content: 'Mirrorless travel camera kit lightweight setup notes.' });
    const aBad = mem.addNode(sBad.id, { parentId: uBad.id, role: 'assistant', content: 'Noted kit A.' });

    const sGood = mem.createSession({ title: 'Camera Note B' });
    const uGood = mem.addNode(sGood.id, { parentId: null, role: 'user', content: 'Mirrorless travel camera kit lightweight setup notes.' });
    const aGood = mem.addNode(sGood.id, { parentId: uGood.id, role: 'assistant', content: 'Noted kit B.' });

    // Penalize sBad (-0.8) and reward sGood (+0.8)
    assert.equal(updateBlockUtility(aBad.id, { utilityBias: -0.8, utilityCount: 3, hubNoiseCount: 2 }), true);
    assert.equal(updateBlockUtility(aGood.id, { utilityBias: 0.8, utilityCount: 3, hubNoiseCount: 0, lastHelpfulAt: Date.now() }), true);

    const res = await hybridSearchChunks('mirrorless travel camera kit', {
      allowedSessionIds: new Set([sBad.id, sGood.id]),
      limit: 5,
      useRerank: false,
    });
    assert.ok(res.hits.length >= 2);
    assert.equal(res.hits[0].sessionId, sGood.id, 'Helpful block (+0.8 bias) must outrank penalized block (-0.8 bias)');
    assert.equal(res.hits[0].utilityBias, 0.8);

    // Unrelated query must STILL return 0 hits (positive bias NEVER breaks relevance/false-premise safety)
    const unrel = await hybridSearchChunks('quantum superconducting qubit cryostat', {
      allowedSessionIds: new Set([sBad.id, sGood.id]),
      limit: 5,
      useRerank: false,
    });
    assert.equal(unrel.hits.length, 0, 'High utility bias must never surface unrelated blocks');

    // Profile utility update persistence
    const pf = await upsertProfileFact({ category: 'equipment', fact: 'Primary camera is Sony A7C II' });
    assert.equal(updateProfileFactUtility(pf.id, { utilityBias: 0.65, utilityCount: 2, helpfulCount: 2, lastHelpfulAt: Date.now() }), true);
    const savedPf = listProfileFacts().find((f) => f.id === pf.id);
    assert.equal(savedPf?.utilityBias, 0.65);
    assert.equal(savedPf?.helpfulCount, 2);
  } finally {
    mem.close();
    await rm(tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});
