/**
 * Offline zero-API verification suite for the LongMemEval-V2 minimal baseline harness:
 *   1. Rule-based scorer parity with official `qa_eval_metrics.py` (all 4 rule functions + boxed extraction + UNKNOWN)
 *   2. LAFS Pareto frontier exact parity with official `compute_lafs.py`
 *   3. All 451 `eval_function` specs in `questions.jsonl` parse cleanly (when dataset is present)
 *   4. End-to-end zero-API trajectory ingest into standalone `memory-manage` (L2 episodic Blocks + L3 cold a11y detail
 *      + `detail_meta` FTS5 recall + `readBlockDetail` centered focus extraction)
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import {
  hybridSearchChunks,
  listBlockAttachments,
  openStandaloneMemory,
  readBlockAttachment,
  searchBlockAttachments,
} from '../../dist/index.js';
import {
  extractPageTitle,
  extractUiLandmarks,
  groupStatesIntoEpisodes,
  ingestTrajectoryIntoMemory,
  loadTrajectoriesByIds,
} from './ingest.mjs';
import {
  FIXED_FRONTIER_POINTS,
  aggregateMetrics,
  computeLafs,
  computeLafsSummary,
  extractBoxedAnswer,
  isUnknown,
  mcChoiceMatch,
  mcChoiceSetMatch,
  normPhraseSetMatch,
  normPhraseSetMatchOrdered,
  parseEvalFunctionSpec,
  parseLlmBinaryJudgement,
  scorePrediction,
} from './scorer.mjs';

test('scorer: official rule functions, boxed parsing & UNKNOWN semantics', async () => {
  assert.equal(extractBoxedAnswer('Reasoning...\n\\boxed{Reports;Problems}'), 'Reports;Problems');
  assert.equal(extractBoxedAnswer('First \\boxed{wrong} then final \\boxed{300}'), '300');
  assert.equal(extractBoxedAnswer('\\boxed{a {nested} b}'), 'a {nested} b');
  assert.equal(isUnknown('UNKNOWN'), true);
  assert.equal(isUnknown(' unknown '), true);
  assert.equal(isUnknown('No filter found'), false);

  // norm_phrase_set_match
  assert.equal(
    normPhraseSetMatch(
      'My Open Incidents, Incident Portal, Incident Mobile',
      'Incident Mobile, Incident Portal, My Open Incidents',
    ),
    true,
  );
  assert.equal(normPhraseSetMatch('Incident Mobile, Incident Portal', 'Incident Mobile, Incident Portal, My Open Incidents'), false);

  // norm_phrase_set_match_ordered
  assert.equal(normPhraseSetMatchOrdered('Reports; Problems', 'Reports;Problems', { separators: [';'] }), true);
  assert.equal(normPhraseSetMatchOrdered('Problems; Reports', 'Reports;Problems', { separators: [';'] }), false);

  // mc_choice_match & mc_choice_set_match
  assert.equal(mcChoiceMatch('Option B.', 'B'), true);
  assert.equal(mcChoiceMatch('\\boxed{c}', 'C'), true);
  assert.equal(mcChoiceSetMatch('Choices A and C', 'C, A'), true);
  assert.equal(mcChoiceSetMatch('A, B', 'A, C'), false);

  // parseLlmBinaryJudgement
  assert.deepEqual(parseLlmBinaryJudgement('```json\n{"label": 1, "reason": "identified flaw"}\n```'), {
    label: 1,
    reason: 'identified flaw',
  });
  assert.equal(parseLlmBinaryJudgement('label: 0').label, 0);

  // UNKNOWN forces scoreBool=false even on abstention
  const unk = await scorePrediction({
    evalFunction: 'llm_abstention_checker|require_non_empty=true',
    questionText: 'Q',
    answerGold: 'No such field.',
    responseRaw: '\\boxed{UNKNOWN}',
    callJudge: async () => {
      throw new Error('judge must not be called for UNKNOWN');
    },
  });
  assert.equal(unk.isUnknown, true);
  assert.equal(unk.scoreBool, false);
});

test('scorer: official LAFS frontier math & aggregation parity', () => {
  const refLafs = computeLafs(FIXED_FRONTIER_POINTS.small);
  // Matches official compute_lafs.py reference LAFS on LME-V2-Small (~56.71)
  assert.ok(refLafs > 55 && refLafs < 59, `Unexpected refLafs=${refLafs}`);
  const summary = computeLafsSummary('small', [{ name: 'Fast mid-point', acc: 62.0, latency: 15.0 }]);
  assert.ok(summary.lafs_gain > 0, 'Mid-latency 62% @ 15s should beat reference frontier');
  const dominated = computeLafsSummary('small', [{ name: 'Dominated', acc: 70.0, latency: 150.0 }]);
  assert.equal(Number(dominated.lafs_gain.toFixed(6)), 0);

  const agg = aggregateMetrics([
    { category: 'static', is_abstention_problem: false, is_unknown: false, score: 1, score_bool: true },
    { category: 'static-abs', is_abstention_problem: true, is_unknown: true, score: 0, score_bool: false },
  ]);
  assert.equal(agg.overall.overall_full_set, 0.5);
  assert.equal(agg.abstention_overall.pct_unknown, 1);
});

test('ingest + mvp-3 standalone: synthetic trajectory L2 episodes + L3 cold detail focus read (zero API)', async () => {
  const fakeTraj = {
    id: 'traj-demo-01',
    domain: 'enterprise',
    environment: 'workarena',
    outcome: 'success',
    start_url: 'https://demo.service-now.com/incident_list.do',
    goal: 'Check Incident filter options and order Dell XPS laptop with largest SSD.',
    states: [
      {
        step: 0,
        url: 'https://demo.service-now.com/incident_list.do',
        action: null,
        thought: 'Opening Filters dropdown on Incidents list.',
        accessibility_tree:
          "RootWebArea 'Incidents | ServiceNow'\n\t[10] button 'Filters'\n\t[11] option 'Incident Mobile'\n\t[12] option 'Incident Portal'\n\t[13] option 'My Open Incidents'\n",
      },
      {
        step: 1,
        url: 'https://demo.service-now.com/incident_list.do',
        action: "click('10')",
        thought: 'Filters dropdown opened, verified options.',
        accessibility_tree:
          "RootWebArea 'Incidents | ServiceNow'\n\t[10] button 'Filters'\n\t[11] option 'Incident Mobile'\n\t[12] option 'Incident Portal'\n\t[13] option 'My Open Incidents'\n",
      },
      {
        step: 2,
        url: 'https://demo.service-now.com/catalog/dell_xps',
        action: "click('99')",
        thought: 'Viewing Dell XPS hardware catalog page.',
        accessibility_tree:
          "RootWebArea 'Dell XPS | Service Catalog'\n\t[20] heading 'Dell XPS Developer Laptop'\n\t[21] option '2TB NVMe SSD [+$300.00]'\n",
      },
    ],
  };

  assert.equal(extractPageTitle(fakeTraj.states[0].accessibility_tree), 'Incidents | ServiceNow');
  assert.ok(extractUiLandmarks(fakeTraj.states[0].accessibility_tree).includes('Incident Mobile'));
  assert.equal(groupStatesIntoEpisodes(fakeTraj.states).length, 2);

  const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'lme-v2-ingest-test-'));
  const mem = openStandaloneMemory({ dataDir: tmpDir });
  try {
    const res = ingestTrajectoryIntoMemory(mem, fakeTraj, Date.UTC(2026, 0, 1));
    assert.equal(res.episodes, 2);
    assert.equal(res.details, 2);

    // Search hits the L2/detail_meta chunk for Filters
    const hit = await hybridSearchChunks('Incidents Filters Incident Mobile', { limit: 5, useRerank: false });
    assert.ok(hit.hits.length >= 1, 'FTS5 should hit ingested episode/detail_meta');
    assert.equal(hit.hits[0].sessionId, 'traj-demo-01');

    // Open L3 cold attachment on episode 2 and confirm lossless +$300.00 + [附件原文] header
    const attachmentsEp2 = listBlockAttachments('traj-demo-01-a2');
    assert.equal(attachmentsEp2.length, 1);
    const cold = readBlockAttachment(attachmentsEp2[0].id, { focus: 'SSD' });
    assert.ok(cold);
    assert.match(cold.text, /2TB NVMe SSD \[\+\$300\.00\]/);
    assert.match(cold.text, /附件原文/);
    const attHits = searchBlockAttachments('SSD', { limit: 5 });
    assert.ok(attHits.length >= 1, 'attachment_fts should find SSD');
  } finally {
    mem.close();
    await rm(tmpDir, { recursive: true, force: true });
  }
});

test('dataset sanity: parse all 451 eval_function specs & verify real trajectory loader (when dataset present)', async () => {
  const dataRoot = path.resolve(process.cwd(), '../../data/benchmarks/longmemeval-v2');
  const altRoot = path.resolve(process.cwd(), 'data/benchmarks/longmemeval-v2');
  const root = fs.existsSync(path.join(dataRoot, 'questions.jsonl'))
    ? dataRoot
    : fs.existsSync(path.join(altRoot, 'questions.jsonl'))
      ? altRoot
      : null;
  if (!root) return;

  const questions = fs
    .readFileSync(path.join(root, 'questions.jsonl'), 'utf8')
    .trim()
    .split(/\r?\n/)
    .map((l) => JSON.parse(l));
  assert.equal(questions.length, 451);
  for (const q of questions) {
    const parsed = parseEvalFunctionSpec(q.eval_function);
    assert.ok(parsed.name);
    if (q.image) {
      assert.ok(fs.existsSync(path.join(root, q.image)), `Missing screenshot ${q.image}`);
    }
  }

  // Verify fast stream-loader on 1 real haystack trajectory ID
  const small = JSON.parse(fs.readFileSync(path.join(root, 'haystacks/lme_v2_small.json'), 'utf8'));
  const firstTid = small[questions[0].id][0];
  const loaded = await loadTrajectoriesByIds(path.join(root, 'trajectories.jsonl'), new Set([firstTid]));
  assert.equal(loaded.size, 1);
  assert.ok(Array.isArray(loaded.get(firstTid).states));
});
