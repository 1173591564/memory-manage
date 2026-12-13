/**
 * memory-manage v2.1 Continual Learning & Multimodal Qwen3-VL Verification Suite:
 *   1. Multimodal Qwen3-VL Embedding & Reranker dual-protocol test (OpenAI/SiliconFlow + DashScope native, MRL 1024, image fusion, visual recall)
 *   2. Layer 0 MemRL utility Q, query-conditioned positive/negative prototype contrast, bounded trigger cap (<=2), outdated deactivation + undo, Tool-Rescue FN probe
 *   3. 400-turn synthetic Complaint-Bias replay experiment:
 *        - Tier 1 (N=60) Bayesian Residual Logistic IRLS beats baseline on holdout AUC & MCC without Complaint-Bias recall collapse (TPR >= 0.88)
 *        - Tier 2 (N=400) Residual MLP Arena beats Tier 1 on nonlinear preference interactions while respecting TPR guardrail
 *        - Reset restores pure v2 baseline while preserving 100% of user feedback history
 */
import assert from 'node:assert/strict';
import { once } from 'node:events';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import {
  buildRecallFeatureVector,
  computeBlockFeedbackSignals,
  embedInputs,
  getLearnerStatus,
  indexBlockVisualVector,
  isDashScopeNativeUrl,
  isMultimodalEmbeddingModel,
  isMultimodalRerankModel,
  openStandaloneMemory,
  recallForTurn,
  recordFeedback,
  recordToolRescueFn,
  recordTurnExposures,
  rerankDocuments,
  resetMemoryLearner,
  runVectorBackfillPass,
  trainMemoryLearner,
} from '../dist/index.js';

function mkTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function makeBasisVec(dim, hotIdx, secondaryIdx = -1, secondaryWeight = 0) {
  const arr = new Array(dim).fill(0);
  arr[hotIdx % dim] = 1;
  if (secondaryIdx >= 0) arr[secondaryIdx % dim] += secondaryWeight;
  const norm = Math.hypot(...arr) || 1;
  return arr.map((v) => v / norm);
}

const TINY_IMG = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

test('v2.1 multimodal Qwen3-VL: OpenAI/SiliconFlow split-image fusion, MRL 1024, multimodal rerank & visual block recall', async (t) => {
  const embRequests = [];
  const rrRequests = [];
  const DIM = 16;

  const srv = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));

    if (req.url === '/v1/embeddings') {
      embRequests.push(body);
      const items = Array.isArray(body.input) ? body.input : [body.input];
      const data = items.map((item, idx) => {
        if (typeof item === 'object' && item && item.image) {
          // Visual vector sits on basis 3 (red architecture screenshot)
          return { index: idx, embedding: makeBasisVec(DIM, 3) };
        }
        const txt = String(typeof item === 'string' ? item : item?.text || '').toLowerCase();
        if (txt.includes('architecture') || txt.includes('diagram') || txt.includes('screenshot')) {
          return { index: idx, embedding: makeBasisVec(DIM, 3, 2, 0.2) };
        }
        return { index: idx, embedding: makeBasisVec(DIM, 7) };
      });
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ data }));
      return;
    }

    if (req.url === '/v1/rerank') {
      rrRequests.push(body);
      const docs = Array.isArray(body.documents) ? body.documents : [];
      const results = docs.map((d, i) => {
        const hasImg = typeof d === 'object' && d && !!d.image;
        const txt = String(typeof d === 'string' ? d : d?.text || '').toLowerCase();
        const score = hasImg || txt.includes('architecture') ? 0.91 : 0.12;
        return { index: i, relevance_score: score };
      });
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ results }));
      return;
    }

    res.writeHead(404);
    res.end('not found');
  });
  srv.listen(0, '127.0.0.1');
  await once(srv, 'listening');
  const baseUrl = `http://127.0.0.1:${srv.address().port}/v1`;
  t.after(() => {
    srv.close();
    srv.closeAllConnections();
  });

  // Model & URL detectors
  assert.equal(isMultimodalEmbeddingModel('Qwen/Qwen3-VL-Embedding-8B'), true);
  assert.equal(isMultimodalEmbeddingModel('qwen3-vl-embedding'), true);
  assert.equal(isMultimodalEmbeddingModel('BAAI/bge-m3'), false);
  assert.equal(isMultimodalRerankModel('Qwen/Qwen3-VL-Reranker-8B'), true);
  assert.equal(isMultimodalRerankModel('qwen3-vl-rerank'), true);
  assert.equal(isDashScopeNativeUrl('https://dashscope.aliyuncs.com'), true);
  assert.equal(isDashScopeNativeUrl('https://dashscope.aliyuncs.com/compatible-mode/v1'), false);
  assert.equal(isDashScopeNativeUrl('https://api.siliconflow.cn/v1'), false);

  const dir = mkTempDir('mm-v21-vl-');
  const rt = openStandaloneMemory({
    dataDir: dir,
    config: {
      embeddingBaseUrl: baseUrl,
      embeddingApiKey: 'sk-test',
      embeddingModel: 'Qwen/Qwen3-VL-Embedding-8B',
      rerankBaseUrl: baseUrl,
      rerankModel: 'Qwen/Qwen3-VL-Reranker-8B',
    },
  });
  t.after(() => {
    rt.close();
    fs.rmSync(dir, { recursive: true, force: true });
  });

  // 1. Combined { text, image } on OpenAI/SiliconFlow splits into [{ text }, { image }] and requests dimensions=1024
  const fused = await embedInputs([{ text: 'ordinary note', image: TINY_IMG }]);
  assert.equal(fused.vectors.length, 1);
  assert.equal(embRequests[0].dimensions, 1024, 'Qwen3-VL must default MRL dimensions to 1024');
  assert.equal(embRequests[0].input.length, 2, 'must split { text, image } so visual tokens are not dropped');
  assert.ok(embRequests[0].input.some((x) => typeof x === 'object' && x.image === TINY_IMG));

  // 2. Multimodal rerank sends object query + object docs on Qwen3-VL-Reranker-8B
  const rr = await rerankDocuments(
    { text: 'find diagram', image: TINY_IMG },
    [{ text: 'unrelated note' }, { text: 'system architecture', image: TINY_IMG }],
  );
  assert.ok(rr && rr[0].index === 1 && rr[0].score > 0.8);
  assert.equal(typeof rrRequests[0].query, 'object');
  assert.equal(rrRequests[0].query.image, TINY_IMG);

  // 3. Visual block indexing + cross-modal recall by text query
  const s1 = rt.createSession({ id: 'sess-img', title: 'System Design' });
  rt.appendMessage(s1.id, {
    id: 'u1',
    role: 'user',
    content: 'Look at this uploaded file',
    files: [{ name: 'topology.png', isImage: true, image: TINY_IMG }],
    createdAt: 1_700_000_000_000,
  });
  rt.appendMessage(s1.id, { id: 'a1', parentId: 'u1', role: 'assistant', content: 'Noted the gateway topology.', createdAt: 1_700_000_001_000 });
  await runVectorBackfillPass({ drainAll: true });

  const indexedImg = await indexBlockVisualVector({
    sessionId: s1.id,
    blockId: 'a1',
    image: TINY_IMG,
    imageName: 'topology.png',
    caption: 'gateway drawing',
    createdAt: 1_700_000_001_000,
  });
  assert.equal(indexedImg, true);

  const rec = await recallForTurn({ query: 'Where is that architecture diagram screenshot?' });
  assert.ok(rec.blockIds.includes('a1'), 'text query should cross-modally recall visually indexed block a1');
  assert.equal(rec.items.find((x) => x.blockId === 'a1')?.hasImage, true, 'recalled visual block should carry hasImage=true');
});

test('v2.1 Layer 0: MemRL utility Q, positive/negative prototype contrast, trigger cap <=2, outdated + undo, FN tool rescue', async (t) => {
  const dir = mkTempDir('mm-v21-l0-');
  const rt = openStandaloneMemory({ dataDir: dir });
  t.after(() => {
    rt.close();
    fs.rmSync(dir, { recursive: true, force: true });
  });

  const s1 = rt.createSession({ id: 'sess-ops', title: 'Gateway Ops' });
  rt.appendMessage(s1.id, { id: 'u1', role: 'user', content: 'How to fix upstream timeout 502 on nginx proxy?', createdAt: 1_700_000_000_000 });
  rt.appendMessage(s1.id, { id: 'a1', parentId: 'u1', role: 'assistant', content: 'Increase proxy_read_timeout to 120s and disable proxy_buffering for SSE.', createdAt: 1_700_000_001_000 });

  const qVecNginx = new Float32Array(makeBasisVec(16, 1));
  const qVecDocker = new Float32Array(makeBasisVec(16, 5));

  // Record exposure snapshot on turn 1 (triggerSim=0 -> gap exists)
  const feat0 = buildRecallFeatureVector({ triggerSim: 0, bm25: 3, lexCoverage: 0.8, strictHit: true, rrfScore: 0.02 });
  recordTurnExposures({
    userNodeId: 'turn-1',
    sessionId: 'sess-live',
    queryText: 'why does SSE stream drop after 60 seconds behind nginx',
    queryVec: qVecNginx,
    snapshots: [{ blockId: 'a1', sessionId: s1.id, baseScore: 0.72, features: feat0, injected: true }],
  });

  // Explicit 👍 -> updates MemRL Q > 0 and adds 1 user-learned trigger
  const r1 = recordFeedback({ userNodeId: 'turn-1', sessionId: 'sess-live', blockId: 'a1', label: 1 });
  assert.equal(r1.triggerAdded, true, 'first 👍 when trigger missed should add 1 user-learned trigger');

  // Verify bounded trigger cap <= 2 across 3 distinct turns
  const r2 = recordFeedback({
    userNodeId: 'turn-2', sessionId: 'sess-live', blockId: 'a1', label: 1,
    queryText: 'SSE keepalive timeout fix on reverse proxy', queryVec: qVecNginx, features: feat0,
  });
  const r3 = recordFeedback({
    userNodeId: 'turn-3', sessionId: 'sess-live', blockId: 'a1', label: 1,
    queryText: 'another proxy timeout question for gateway', queryVec: qVecNginx, features: feat0,
  });
  assert.equal(r2.triggerAdded, true, '2nd user trigger admitted');
  assert.equal(r3.triggerAdded, false, '3rd user trigger must be capped at max 2 per block');

  // Explicit 👎 on orthogonal Docker query -> localized negative prototype without erasing Nginx positive prototype!
  recordFeedback({
    userNodeId: 'turn-4', sessionId: 'sess-live', blockId: 'a1', label: -1, reason: 'irrelevant',
    queryText: 'docker compose volume permissions error', queryVec: qVecDocker, features: feat0,
  });

  const sigNearNginx = computeBlockFeedbackSignals(['a1'], qVecNginx).get('a1');
  const sigNearDocker = computeBlockFeedbackSignals(['a1'], qVecDocker).get('a1');
  assert.ok(sigNearNginx.protoContrast > 0.8, `expected strong positive prototype near Nginx, got ${sigNearNginx.protoContrast}`);
  assert.ok(sigNearDocker.protoContrast < -0.8, `expected strong negative prototype near Docker, got ${sigNearDocker.protoContrast}`);

  // Mark outdated -> immediately deactivates block from recallForTurn; Undo reactivates it
  const outRes = recordFeedback({ userNodeId: 'turn-4', sessionId: 'sess-live', blockId: 'a1', label: -1, reason: 'outdated' });
  assert.equal(outRes.blockDeactivated, true);
  const recWhileOutdated = await recallForTurn({ query: 'nginx proxy_read_timeout 502' });
  assert.equal(recWhileOutdated.blockIds.includes('a1'), false, 'outdated block must not be recalled');

  const undoRes = recordFeedback({ userNodeId: 'turn-4', sessionId: 'sess-live', blockId: 'a1', label: 0 });
  assert.equal(undoRes.blockReactivated, true);
  const recAfterUndo = await recallForTurn({ query: 'nginx proxy_read_timeout 502' });
  assert.equal(recAfterUndo.blockIds.includes('a1'), true, 'reactivated block must be recalled again');

  // FN Probe: Tool-Rescue
  const fnRec = recordToolRescueFn({
    userNodeId: 'turn-5',
    sessionId: 'sess-live',
    blockId: 'a1',
    queryText: 'find old gateway timeout note',
    queryVec: qVecNginx,
    features: feat0,
    baseScore: 0.25,
  });
  assert.equal(fnRec?.wasMissed, true);
  assert.equal(fnRec?.label, 2);
  assert.ok(getLearnerStatus().toolRescueCount >= 1);
  assert.ok(getLearnerStatus().toolRescueRate > 0);
});

test('v2.1 400-turn synthetic Complaint-Bias replay: Tier 1 Bayesian IRLS & Tier 2 MLP Arena lift AUC & MCC while keeping TPR >= 0.88', async (t) => {
  const dir = mkTempDir('mm-v21-replay-');
  const rt = openStandaloneMemory({ dataDir: dir });
  t.after(() => {
    rt.close();
    fs.rmSync(dir, { recursive: true, force: true });
  });

  // Deterministic PRNG
  let seed = 0x1234abcd;
  const rand = () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };

  const baseTime = 1_760_000_000_000;
  let posTotal = 0;
  let negTotal = 0;

  // Helper that synthesizes a realistic Complaint-Bias (~72% negative) turn with:
  //   - Cloud Reranker / baseScore distracted by verbose generic old docs;
  //   - User actually values recent operational blocks with attachments + positive prototypes
  //     (and for Tier 2, a genuine nonlinear XOR-like interaction: recent + attachments OR strong trigger + low noise).
  const emitSyntheticBatch = (startIdx, count, mode) => {
    for (let i = startIdx; i < startIdx + count; i += 1) {
      const turnId = `syn-turn-${Math.floor(i / 2)}`;
      const blockId = `syn-blk-${i}`;
      const ts = baseTime + i * 60_000;

      // Decide ground truth with ~28% positive rate (72% Complaint Bias!)
      const isPositive = (i % 4 === 0) || (i % 13 === 0);
      if (isPositive) posTotal += 1;
      else negTotal += 1;

      let ageDays;
      let hasAttachments;
      let rerankScore;
      let triggerSim;
      let protoContrast;
      let utilityQ;
      let baseScore;

      if (mode === 'linear') {
        // Cloud reranker gives misleadingly high scores (0.60–0.85) to verbose old generic docs,
        // while true useful blocks are recent operational notes with attachments & positive prototypes.
        if (isPositive) {
          ageDays = rand() * 8;
          hasAttachments = true;
          rerankScore = 0.48 + rand() * 0.25;
          triggerSim = 0.55 + rand() * 0.35;
          protoContrast = 0.35 + rand() * 0.5;
          utilityQ = 0.25 + rand() * 0.5;
          baseScore = 0.42 + rand() * 0.22;
        } else {
          ageDays = 45 + rand() * 120;
          hasAttachments = rand() < 0.15;
          rerankScore = 0.58 + rand() * 0.30; // semantic distractor!
          triggerSim = rand() * 0.35;
          protoContrast = -0.5 + rand() * 0.4;
          utilityQ = -0.45 + rand() * 0.3;
          baseScore = 0.55 + rand() * 0.28;
        }
      } else {
        // Pure nonlinear XOR interaction on (recencyDecay, structuralRichness) so any linear head
        // stays near chance (~0.55) while the 16->8->1 SiLU Residual MLP solves it cleanly!
        // Positive: (recent AND hasAttachments) OR (old AND NO attachments)
        // Negative: (recent AND NO attachments) OR (old AND hasAttachments)
        const branchA = rand() < 0.5;
        if (isPositive) {
          ageDays = branchA ? (rand() * 3) : (120 + rand() * 40);
          hasAttachments = branchA;
        } else {
          ageDays = branchA ? (rand() * 3) : (120 + rand() * 40);
          hasAttachments = !branchA;
        }
        triggerSim = 0.25 + rand() * 0.35;
        rerankScore = 0.45 + rand() * 0.30;
        protoContrast = (rand() - 0.5) * 0.2;
        utilityQ = (rand() - 0.5) * 0.2;
        baseScore = 0.48 + (rand() - 0.5) * 0.16;
      }

      const features = buildRecallFeatureVector({
        triggerSim,
        triggerLexCov: triggerSim * 0.8,
        contentVecS1: 0.45 + rand() * 0.35,
        contentVecS2: 0.2 + rand() * 0.25,
        bm25: 1.5 + rand() * 3,
        lexCoverage: 0.4 + rand() * 0.5,
        strictHit: rand() < 0.35,
        rrfScore: 0.015 + rand() * 0.015,
        hasRerank: true,
        rerankScore,
        entityHit: rand() < 0.3,
        entityDfRatio: 0.1,
        channelCount: mode === 'nonlinear' ? 1 : (isPositive ? 2 : 1),
        ageDays,
        hasAttachments,
        qaChars: hasAttachments ? 2400 : 80,
        utilityQ,
        protoContrast,
      });

      recordFeedback({
        userNodeId: turnId,
        sessionId: 'sess-replay',
        blockId,
        label: isPositive ? 1 : -1,
        reason: isPositive ? '' : 'irrelevant',
        queryText: '',
        features,
        baseScore,
        nowMs: ts,
      });
    }
  };

  // Phase 1: 60 labeled samples -> Tier 1 Bayesian Residual Logistic IRLS
  emitSyntheticBatch(0, 60, 'linear');
  const t0 = Date.now();
  const st1 = trainMemoryLearner({ force: true, nowMs: baseTime + 70 * 60_000 });
  const ms1 = Date.now() - t0;

  assert.equal(st1.promoted, true, `Tier 1 must pass shadow gate: ${st1.rejectReason}`);
  assert.equal(st1.activeModel, 'linear_bayes');
  assert.equal(st1.tier, 1);
  assert.ok(ms1 < 100, `Tier 1 IRLS full-batch train should be ultra-fast (<100ms), took ${ms1}ms`);
  assert.ok(st1.learnedMetrics.auc > st1.baselineMetrics.auc + 0.15,
    `Tier 1 AUC (${st1.learnedMetrics.auc}) should substantially exceed baseline (${st1.baselineMetrics.auc})`);
  assert.ok(st1.learnedMetrics.mcc > st1.baselineMetrics.mcc + 0.15,
    `Tier 1 MCC (${st1.learnedMetrics.mcc}) should substantially exceed baseline (${st1.baselineMetrics.mcc})`);
  assert.ok(st1.learnedMetrics.tpr >= 0.88,
    `Tier 1 TPR (${st1.learnedMetrics.tpr}) must honor recall guardrail under Complaint Bias`);
  assert.ok(st1.learnedMetrics.fpr < st1.baselineMetrics.fpr,
    `Tier 1 FPR (${st1.learnedMetrics.fpr}) should shrink vs baseline (${st1.baselineMetrics.fpr})`);

  // Phase 2: Fresh nonlinear dataset of 340 samples (total 400 -> unlocks Tier 2 Residual MLP Arena)
  const dir2 = mkTempDir('mm-v21-mlp-');
  const rt2 = openStandaloneMemory({ dataDir: dir2 });
  t.after(() => {
    rt2.close();
    fs.rmSync(dir2, { recursive: true, force: true });
  });
  emitSyntheticBatch(0, 360, 'nonlinear');
  const t1 = Date.now();
  const st2 = trainMemoryLearner({ force: true, nowMs: baseTime + 400 * 60_000 });
  const ms2 = Date.now() - t1;

  assert.equal(st2.promoted, true, `Tier 2 Arena must promote: ${st2.rejectReason}`);
  assert.equal(st2.activeModel, 'residual_mlp', `Expected Tier 2 residual_mlp to beat linear on nonlinear XOR split, got ${st2.activeModel}`);
  assert.equal(st2.tier, 2);
  assert.ok(ms2 < 500, `Tier 2 MLP train should stay fast, took ${ms2}ms`);
  assert.ok(st2.learnedMetrics.auc > st2.baselineMetrics.auc + 0.15);
  assert.ok(st2.learnedMetrics.mcc > st2.baselineMetrics.mcc + 0.15);
  assert.ok(st2.learnedMetrics.tpr >= 0.88);

  // Reset clears adapter weights while keeping all 360 feedback labels intact
  const afterReset = resetMemoryLearner();
  assert.equal(afterReset.activeModel, 'baseline');
  assert.equal(afterReset.promoted, false);
  assert.equal(afterReset.labeledCount, 360);
  assert.ok(negTotal > posTotal * 2, 'replay confirmed realistic Complaint-Bias negative skew');
});
