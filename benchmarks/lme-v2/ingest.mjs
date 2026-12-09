/**
 * Minimal-baseline Trajectory -> `memory-manage (mvp-3)` L2 + L3 ingester for LongMemEval-V2.
 *
 * Zero-hack mapping (uses unmodified `mvp-3` public APIs):
 *   - 1 Trajectory => 1 Session (`id = traj.id`, `title = "[SUCCESS|FAILURE] <goal first line>"`)
 *   - Turn 0 (Overview Block):
 *       user      = Goal + domain/environment + start_url + outcome + step count
 *       assistant = High-level episode roadmap (visited pages + final outcome + last action/thought)
 *   - Turn 1..K (1 Block per consecutive page episode):
 *       user      = Episode header (step range, page title, short URL, actions taken)
 *       assistant = Agent thoughts + compact extracted UI landmarks (NO raw accessibility_tree)
 *       L3 detail = Lossless deduplicated `accessibility_tree` snapshots stored via `saveBlockDetail`
 *                   + 1 compact `<= 320` char `detail_meta` slice via `indexDetailMetaSlice`
 */
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import {
  indexDetailMetaSlice,
  openStandaloneMemory,
  runVectorBackfillPass,
  saveBlockDetail,
} from '../../dist/index.js';
import {
  diffPrunedTrees,
  extractMainAreaLandmarks,
  groundActionWithTree,
  parseBidLookup,
  pruneAccessibilityTree,
} from './a11y-processor.mjs';

export const INGEST_SCHEMA_VERSION = 'lme-v2-mvp3-gitdiff-v2';
const MAX_EPISODE_DETAIL_CHARS = 122_000;

export function extractPageTitle(a11yTree, fallbackUrl = '') {
  const s = String(a11yTree || '');
  const m = /RootWebArea\s+(?:'([^']{1,140})'|"([^"]{1,140})")/.exec(s);
  const title = (m?.[1] || m?.[2] || '').replace(/\s+/g, ' ').trim();
  if (title) return title;
  return shortUrlPath(fallbackUrl) || 'Untitled Page';
}

export function shortUrlPath(rawUrl) {
  const s = String(rawUrl || '').trim();
  if (!s) return '';
  try {
    const u = new URL(s);
    const decodedPath = decodeURIComponent(u.pathname || '/');
    const q = u.search ? decodeURIComponent(u.search).slice(0, 80) : '';
    return `${decodedPath}${q}`.slice(0, 140);
  } catch {
    return s.slice(0, 140);
  }
}

/**
 * Lightweight zero-LLM UI landmark extractor for compact `detail_meta` receipts and episode summaries.
 * Pulls salient headings, buttons, tabs, menus, dialogs, comboboxes, checkboxes, table headers & links.
 */
export function extractUiLandmarks(a11yTree, maxItems = 28) {
  const text = String(a11yTree || '');
  if (!text) return [];
  const noise = new Set([
    'skip to main content',
    'open accessibility preferences',
    'global skip links',
    'toggle navigation',
    'all',
    'favorites',
    'history',
    'workspaces',
    'admin',
    'close',
    'help',
    'search',
  ]);
  const re =
    /\b(heading|button|tab|menuitem|option|dialog|combobox|checkbox|radio|columnheader|textbox|listbox|navigation|banner|region)\s+(?:'([^'\n]{2,64})'|"([^"\n]{2,64})")/g;
  const seen = new Set();
  const out = [];
  let m;
  while ((m = re.exec(text)) !== null) {
    const label = (m[2] || m[3] || '').replace(/\s+/g, ' ').trim();
    if (!label || label.length < 2) continue;
    const key = label.toLowerCase();
    if (noise.has(key) || seen.has(key)) continue;
    seen.add(key);
    out.push(label);
    if (out.length >= maxItems) break;
  }
  return out;
}

/**
 * Group consecutive trajectory states on the same logical page into episodes.
 * Avoids exploding 100-step trajectories into 100 repetitive blocks while keeping each page view addressable.
 */
export function groupStatesIntoEpisodes(states, maxStepsPerEpisode = 12) {
  const episodes = [];
  for (let i = 0; i < states.length; i += 1) {
    const st = states[i] || {};
    const pageTitle = extractPageTitle(st.accessibility_tree, st.url);
    const urlShort = shortUrlPath(st.url);
    const groupKey = `${pageTitle.toLowerCase()}|${urlShort.split('?')[0].toLowerCase()}`;
    const prev = episodes[episodes.length - 1];
    if (prev && prev.groupKey === groupKey && prev.states.length < maxStepsPerEpisode) {
      prev.states.push({ ...st, _idx: i, _pageTitle: pageTitle, _urlShort: urlShort });
    } else {
      episodes.push({
        episodeIndex: episodes.length + 1,
        groupKey,
        pageTitle,
        urlShort,
        url: st.url || '',
        states: [{ ...st, _idx: i, _pageTitle: pageTitle, _urlShort: urlShort }],
      });
    }
  }
  return episodes;
}

/**
 * Build a Git-style cold payload for an episode:
 *   - `base_snapshot`: pruned initial clean page (full structure & states preserved for abstention/verification)
 *   - `step_diffs[]`: every subsequent step's grounded action + `+NEW` / `~CHANGED` diff (zero dropped steps!)
 *   - `delta_summary`: compact state-transition summary fed to `detail_fts.delta_tok` (4x BM25 boost) & L2 Block
 */
export function buildEpisodeColdPayload(traj, ep) {
  const states = ep.states || [];
  let baseIdx = states.findIndex((st) => String(st._prunedTree || '').trim().length > 0);
  if (baseIdx < 0) baseIdx = 0;

  const baseSt = states[baseIdx] || {};
  const basePruned = String(baseSt._prunedTree || '').trim();
  const baseStep = baseSt.step ?? baseSt._idx ?? 0;

  const baseSnapshot = {
    steps: [baseStep],
    url: baseSt.url || ep.url,
    grounded_action: baseSt._groundedAction?.text || '',
    thought: String(baseSt.thought || '').replace(/\s+/g, ' ').trim().slice(0, 420),
    pruned_tree: basePruned,
  };

  const stepDiffs = [];
  const deltaSummaryLines = [];
  let prevPruned = basePruned;
  let droppedSteps = 0;

  for (let i = baseIdx + 1; i < states.length; i += 1) {
    const st = states[i] || {};
    const curPruned = String(st._prunedTree || '').trim();
    const stepNum = st.step ?? st._idx ?? i;
    const actObj = st._groundedAction || { text: String(st.action || '').trim(), isNoop: false };
    const thought = String(st.thought || '').replace(/\s+/g, ' ').trim().slice(0, 360);

    if (!curPruned || curPruned === prevPruned) {
      if (!actObj.text || actObj.isNoop) {
        if (stepDiffs.length) stepDiffs[stepDiffs.length - 1].steps.push(stepNum);
        else baseSnapshot.steps.push(stepNum);
        continue;
      }
      stepDiffs.push({
        step: stepNum,
        steps: [stepNum],
        grounded_action: actObj.text,
        thought,
        changed: [],
        added: [],
        removed_count: 0,
        highlight: '',
      });
      continue;
    }

    const diff = diffPrunedTrees(prevPruned, curPruned);
    prevPruned = curPruned;

    if (!diff.hasChange && (!actObj.text || actObj.isNoop)) {
      if (stepDiffs.length) stepDiffs[stepDiffs.length - 1].steps.push(stepNum);
      else baseSnapshot.steps.push(stepNum);
      continue;
    }

    const entry = diff.isMajorReload
      ? {
          step: stepNum,
          steps: [stepNum],
          url: st.url || ep.url,
          grounded_action: actObj.text,
          thought,
          full_snapshot: curPruned,
          highlight: diff.compactHighlight || `major view update (${curPruned.split('\n').length} lines)`,
        }
      : {
          step: stepNum,
          steps: [stepNum],
          grounded_action: actObj.text,
          thought,
          changed: diff.changedLines,
          added: diff.addedLines,
          removed_count: diff.removedCount,
          highlight: diff.compactHighlight,
        };
    stepDiffs.push(entry);

    if (entry.highlight) {
      const actPart = actObj.text && !actObj.isNoop ? actObj.text : 'update';
      deltaSummaryLines.push(`s${stepNum} ${actPart} -> ${entry.highlight}`);
    }
  }

  let deltaSummary = deltaSummaryLines.join('\n');
  if (deltaSummary.length > 3200) deltaSummary = `${deltaSummary.slice(0, 3199)}…`;

  const payload = {
    format: 'git_a11y_v2',
    trajectory_id: traj.id,
    domain: traj.domain,
    environment: traj.environment,
    outcome: traj.outcome,
    page_title: ep.pageTitle,
    url: ep.url,
    step_range: `${states[0]?.step ?? states[0]?._idx ?? 0}-${states[states.length - 1]?.step ?? states[states.length - 1]?._idx ?? 0}`,
    delta_summary: deltaSummary,
    base_snapshot: baseSnapshot,
    step_diffs: stepDiffs,
  };

  // Enforce 122K budget by trimming ONLY oversized base_snapshot.pruned_tree (NEVER drop step_diffs)
  const rawLen = JSON.stringify(payload).length;
  if (rawLen > MAX_EPISODE_DETAIL_CHARS && baseSnapshot.pruned_tree.length > 4000) {
    const excess = rawLen - MAX_EPISODE_DETAIL_CHARS + 512;
    const keepLen = Math.max(3000, baseSnapshot.pruned_tree.length - excess);
    const head = Math.floor(keepLen * 0.65);
    const tail = Math.max(600, keepLen - head - 32);
    baseSnapshot.pruned_tree = `${baseSnapshot.pruned_tree.slice(0, head)}\n[... base snapshot trimmed to preserve all step diffs ...]\n${baseSnapshot.pruned_tree.slice(-tail)}`;
  }

  return { payload, deltaSummaryLines, droppedSteps };
}

/**
 * Ingest one trajectory into an already-open standalone `memory-manage` instance.
 */
export function ingestTrajectoryIntoMemory(mem, traj, baseTimestampMs) {
  const rawStates = Array.isArray(traj.states) ? traj.states : [];
  // Pre-build bid lookup maps across the FULL trajectory so cross-episode step 0 actions resolve against states[i-1]
  const bidMaps = rawStates.map((st) => parseBidLookup(st?.accessibility_tree || ''));
  let rawTreeChars = 0;
  const states = rawStates.map((st, i) => {
    const rawTree = String(st?.accessibility_tree || '');
    rawTreeChars += rawTree.length;
    const prevMap = i > 0 ? bidMaps[i - 1] : null;
    const curMap = bidMaps[i];
    return {
      ...st,
      _groundedAction: groundActionWithTree(st?.action || '', prevMap, curMap),
      _prunedTree: pruneAccessibilityTree(rawTree),
      _rawTreeLen: rawTree.length,
    };
  });

  const firstGoalLine = String(traj.goal || 'Untitled task')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find(Boolean) || 'Untitled task';
  const sessionTitle = `[${String(traj.outcome || 'unknown').toUpperCase()}] ${firstGoalLine}`.slice(0, 120);
  const episodes = groupStatesIntoEpisodes(states);

  const s = mem.createSession({
    id: traj.id,
    title: sessionTitle,
    model: 'lme-v2-trajectory',
    createdAt: baseTimestampMs,
  });

  // Turn 0: Trajectory overview block (goal + visited page roadmap + outcome + final grounded action)
  const u0 = mem.addNode(s.id, {
    id: `${traj.id}-u0`,
    parentId: null,
    role: 'user',
    content: [
      `[Task Trajectory | id=${traj.id} | domain=${traj.domain}/${traj.environment} | outcome=${traj.outcome} | steps=${states.length} | episodes=${episodes.length}]`,
      `Start URL: ${traj.start_url || ''}`,
      `Goal:\n${String(traj.goal || '').trim()}`,
    ].join('\n'),
    createdAt: baseTimestampMs,
  });

  const pageRoadmap = episodes
    .map((ep) => {
      const a = ep.states[0]?.step ?? ep.states[0]?._idx;
      const b = ep.states[ep.states.length - 1]?.step ?? ep.states[ep.states.length - 1]?._idx;
      return `Ep#${ep.episodeIndex} (steps ${a}-${b}): ${ep.pageTitle} [${ep.urlShort}]`;
    })
    .join('\n');
  const lastState = states[states.length - 1];
  const lastMsgState = [...states].reverse().find(
    (st) => st._groundedAction?.fn === 'send_msg_to_user' || st._groundedAction?.fn === 'report_infeasible',
  );
  const a0 = mem.addNode(s.id, {
    id: `${traj.id}-a0`,
    parentId: u0.id,
    role: 'assistant',
    content: [
      `Outcome: ${traj.outcome} (${states.length} steps across ${episodes.length} page episodes)`,
      `Visited pages:\n${pageRoadmap}`,
      lastMsgState?._groundedAction?.text ? `Final message: ${lastMsgState._groundedAction.text}` : '',
      lastState?._groundedAction?.text && lastState !== lastMsgState
        ? `Final action: ${lastState._groundedAction.text}`
        : '',
      lastState?.thought ? `Final thought: ${String(lastState.thought).trim().slice(0, 500)}` : '',
    ]
      .filter(Boolean)
      .join('\n'),
    createdAt: baseTimestampMs + 1,
  });

  let parentId = a0.id;
  let detailCount = 0;
  let droppedSteps = 0;
  let storedDetailBytes = 0;

  // Turn 1..K: State-Transition Episode Blocks (L2) + Git-Style Pruned/Diff Cold Archive (L3)
  for (const ep of episodes) {
    const turnTs = baseTimestampMs + ep.episodeIndex * 10;
    const stepA = ep.states[0]?.step ?? ep.states[0]?._idx;
    const stepB = ep.states[ep.states.length - 1]?.step ?? ep.states[ep.states.length - 1]?._idx;

    const groundedActions = ep.states
      .map((st) => {
        const ga = st._groundedAction;
        if (!ga || !ga.text || ga.isNoop) return null;
        return `s${st.step ?? st._idx}: ${ga.text}`;
      })
      .filter(Boolean);

    const seenThoughts = new Set();
    const thoughts = [];
    for (const st of ep.states) {
      const th = String(st.thought || '').replace(/\s+/g, ' ').trim();
      if (!th) continue;
      const key = th.slice(0, 100).toLowerCase();
      if (seenThoughts.has(key)) continue;
      seenThoughts.add(key);
      thoughts.push(`s${st.step ?? st._idx}: ${th}`);
    }

    const hasTree = ep.states.some((st) => String(st._prunedTree || '').trim().length > 0);
    const { payload, deltaSummaryLines, droppedSteps: epDropped } = hasTree
      ? buildEpisodeColdPayload(traj, ep)
      : { payload: null, deltaSummaryLines: [], droppedSteps: 0 };
    droppedSteps += epDropped;

    // Extract main-area landmarks (skipping global navbar boilerplate)
    const landmarkSet = new Set();
    const sampleStates =
      ep.states.length <= 2
        ? ep.states
        : [ep.states[0], ep.states[Math.floor(ep.states.length / 2)], ep.states[ep.states.length - 1]];
    for (const st of sampleStates) {
      for (const lm of extractMainAreaLandmarks(st._prunedTree, 18)) landmarkSet.add(lm);
    }
    const mainLandmarks = [...landmarkSet].slice(0, 24);

    const uEp = mem.addNode(s.id, {
      id: `${traj.id}-u${ep.episodeIndex}`,
      parentId,
      role: 'user',
      content: [
        `[Episode ${ep.episodeIndex} | Steps ${stepA}-${stepB} | Page: ${ep.pageTitle}]`,
        `URL: ${ep.urlShort}`,
        groundedActions.length
          ? `Actions: ${groundedActions.join(' ; ').slice(0, 1000)}`
          : 'Actions: (page observation)',
      ].join('\n'),
      createdAt: turnTs,
    });

    const stateChangesBlock = deltaSummaryLines.length
      ? `[State Changes]\n${deltaSummaryLines.map((l) => `- ${l}`).join('\n').slice(0, 1400)}`
      : '';

    const aEp = mem.addNode(s.id, {
      id: `${traj.id}-a${ep.episodeIndex}`,
      parentId: uEp.id,
      role: 'assistant',
      content: [
        stateChangesBlock,
        thoughts.length ? `Thoughts:\n${thoughts.join('\n').slice(0, 1000)}` : 'Thoughts: (none)',
        mainLandmarks.length ? `Main UI: ${mainLandmarks.join(', ')}` : '',
      ]
        .filter(Boolean)
        .join('\n'),
      createdAt: turnTs + 1,
    });
    parentId = aEp.id;

    if (hasTree && payload) {
      const savedMeta = saveBlockDetail({
        id: `dt-${traj.id}-ep${ep.episodeIndex}`,
        sessionId: s.id,
        blockId: aEp.id,
        nodeId: aEp.id,
        kind: 'tool_call',
        toolName: 'browser_a11y_snapshot',
        title: `Steps ${stepA}-${stepB} · ${ep.pageTitle}`.slice(0, 100),
        payload,
        sourceCreatedAt: turnTs + 1,
        indexDeltaText: payload.delta_summary,
      });
      storedDetailBytes += savedMeta.bytes;

      const oneLineDelta = deltaSummaryLines.join(' ; ').replace(/\s+/g, ' ').trim();
      const receipt = oneLineDelta
        ? `[页面变迁] ${ep.pageTitle} (${ep.urlShort}) | ${oneLineDelta}`.slice(0, 320)
        : `[页面快照] ${ep.pageTitle} (${ep.urlShort}) | 主区: ${mainLandmarks.slice(0, 16).join(', ')}`.slice(0, 320);

      indexDetailMetaSlice({
        sessionId: s.id,
        blockId: aEp.id,
        nodeId: aEp.id,
        title: sessionTitle,
        turnIndex: ep.episodeIndex,
        sourceCreatedAt: turnTs + 1,
        content: receipt,
      });
      detailCount += 1;
    }
  }

  return {
    sessionId: s.id,
    steps: states.length,
    episodes: episodes.length,
    details: detailCount,
    droppedSteps,
    rawTreeChars,
    storedDetailBytes,
  };
}

/**
 * Stream-load only the trajectories whose IDs are in `targetIdSet` from `trajectories.jsonl`.
 */
export async function loadTrajectoriesByIds(trajectoriesPath, targetIdSet) {
  const out = new Map();
  const rl = readline.createInterface({
    input: fs.createReadStream(trajectoriesPath, { encoding: 'utf8' }),
    crlfDelay: Infinity,
  });
  for await (const line of rl) {
    if (!line.trim()) continue;
    // Fast pre-check on `"id":"..."` before full JSON.parse of 1MB a11y lines
    const idMatch = /^\{"id"\s*:\s*"([^"]+)"/.exec(line);
    if (idMatch && !targetIdSet.has(idMatch[1])) continue;
    const obj = JSON.parse(line);
    if (targetIdSet.has(obj.id)) {
      out.set(obj.id, obj);
      if (out.size >= targetIdSet.size) break;
    }
  }
  rl.close();
  return out;
}

/**
 * Build or reuse a persistent standalone `memory-manage` DB for one domain's shared LME-V2-Small haystack.
 */
export async function ensureDomainMemory({
  domain,
  trajectoriesPath,
  haystackIds,
  cacheDir,
  runtimeConfig = {},
  skipEmbed = false,
  forceRebuild = false,
  onUsage,
}) {
  const manifestPath = path.join(cacheDir, 'manifest.json');
  const expectedSig = `${INGEST_SCHEMA_VERSION}|${domain}|${haystackIds.length}|${haystackIds[0]}|${haystackIds[haystackIds.length - 1]}`;
  let needIngest = forceRebuild || !fs.existsSync(manifestPath);
  if (!needIngest) {
    try {
      const m = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
      if (m.signature !== expectedSig) needIngest = true;
    } catch {
      needIngest = true;
    }
  }

  if (needIngest && fs.existsSync(cacheDir)) {
    fs.rmSync(cacheDir, { recursive: true, force: true });
  }
  fs.mkdirSync(cacheDir, { recursive: true });

  const mem = openStandaloneMemory({
    dataDir: cacheDir,
    config: (skipEmbed || needIngest)
      ? { ...runtimeConfig, embeddingBaseUrl: '', embeddingApiKey: '' }
      : runtimeConfig,
    onUsage,
  });

  let manifest = null;
  if (needIngest) {
    const t0 = Date.now();
    const indexById = new Map();
    for (let i = 0; i < haystackIds.length; i += 1) {
      if (!indexById.has(haystackIds[i])) indexById.set(haystackIds[i], i);
    }
    const baseMs = Date.UTC(2026, 0, 1);
    let ingestedCount = 0;
    let totalSteps = 0;
    let totalEpisodes = 0;
    let totalDetails = 0;
    let droppedSteps = 0;
    let rawTreeChars = 0;
    let storedDetailBytes = 0;

    // Stream line-by-line and ingest each matched trajectory immediately inside one SQLite tx so RAM & time stay linear O(N)
    const rl = readline.createInterface({
      input: fs.createReadStream(trajectoriesPath, { encoding: 'utf8' }),
      crlfDelay: Infinity,
    });
    for await (const line of rl) {
      if (!line.trim()) continue;
      const idMatch = /^\{"id"\s*:\s*"([^"]+)"/.exec(line);
      if (idMatch && !indexById.has(idMatch[1])) continue;
      const traj = JSON.parse(line);
      const orderIdx = indexById.get(traj.id);
      if (orderIdx === undefined) continue;
      indexById.delete(traj.id);
      const r = mem.db.transaction(() => ingestTrajectoryIntoMemory(mem, traj, baseMs + orderIdx * 3_600_000));
      ingestedCount += 1;
      totalSteps += r.steps;
      totalEpisodes += r.episodes;
      totalDetails += r.details;
      droppedSteps += r.droppedSteps || 0;
      rawTreeChars += r.rawTreeChars || 0;
      storedDetailBytes += r.storedDetailBytes || 0;
      if (ingestedCount % 100 === 0 || ingestedCount === haystackIds.length) {
        console.log(`[lme-v2][${domain}][ingest] ${ingestedCount}/${haystackIds.length} trajectories (episodes=${totalEpisodes}, details=${totalDetails}, elapsed=${((Date.now() - t0) / 1000).toFixed(1)}s)`);
      }
      if (indexById.size === 0) break;
    }
    rl.close();
    if (indexById.size > 0) {
      throw new Error(`Expected ${haystackIds.length} trajectories for ${domain}, missing ${indexById.size}`);
    }
    if (!skipEmbed) {
      mem.setConfig(runtimeConfig);
    }
    const rawTreeMB = Number((rawTreeChars / (1024 * 1024)).toFixed(2));
    const storedDetailMB = Number((storedDetailBytes / (1024 * 1024)).toFixed(2));
    const compressionRatio = storedDetailBytes > 0 ? Number((rawTreeChars / storedDetailBytes).toFixed(2)) : 0;
    manifest = {
      schemaVersion: INGEST_SCHEMA_VERSION,
      signature: expectedSig,
      domain,
      trajectoryCount: haystackIds.length,
      totalSteps,
      totalEpisodes,
      totalDetails,
      droppedSteps,
      rawTreeMB,
      storedDetailMB,
      compressionRatio,
      ingestMs: Date.now() - t0,
      builtAt: new Date().toISOString(),
    };
    fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2));
  } else {
    manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  }

  let embedResult = { embedded: 0, failed: 0 };
  if (!skipEmbed && runtimeConfig.embeddingBaseUrl && runtimeConfig.embeddingModel) {
    embedResult = await runVectorBackfillPass({ drainAll: true });
  }

  return { mem, manifest, embedResult, rebuilt: needIngest };
}
