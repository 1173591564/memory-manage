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

export const INGEST_SCHEMA_VERSION = 'lme-v2-mvp3-baseline-v1';
const MAX_EPISODE_DETAIL_CHARS = 118_000;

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
 * Build a lossless deduplicated cold payload for an episode (keeping unique a11y trees within the 128K detail cap).
 */
export function buildEpisodeColdPayload(traj, ep) {
  const uniqueSnapshots = [];
  let lastTree = null;
  for (const st of ep.states) {
    const tree = String(st.accessibility_tree || '');
    const stepNum = st.step ?? st._idx;
    if (tree && tree === lastTree && uniqueSnapshots.length > 0) {
      const tail = uniqueSnapshots[uniqueSnapshots.length - 1];
      tail.steps.push(stepNum);
      if (st.action) tail.actions.push(`step ${stepNum}: ${st.action}`);
      continue;
    }
    lastTree = tree;
    uniqueSnapshots.push({
      steps: [stepNum],
      url: st.url || ep.url,
      actions: st.action ? [`step ${stepNum}: ${st.action}`] : [],
      thought: String(st.thought || '').slice(0, 600),
      accessibility_tree: tree,
    });
  }

  // Fit within MAX_EPISODE_DETAIL_CHARS: keep first + last + richest snapshots if an episode is huge
  const serializedLen = (snaps) =>
    snaps.reduce((acc, s) => acc + s.accessibility_tree.length + 220, 0);
  let kept = uniqueSnapshots;
  if (serializedLen(kept) > MAX_EPISODE_DETAIL_CHARS && kept.length > 1) {
    const first = kept[0];
    const last = kept[kept.length - 1];
    const middle = kept.slice(1, -1).sort((a, b) => b.accessibility_tree.length - a.accessibility_tree.length);
    const chosen = [first, last];
    let budget = MAX_EPISODE_DETAIL_CHARS - serializedLen(chosen);
    for (const snap of middle) {
      const cost = snap.accessibility_tree.length + 220;
      if (cost <= budget) {
        chosen.push(snap);
        budget -= cost;
      }
    }
    chosen.sort((a, b) => a.steps[0] - b.steps[0]);
    kept = chosen;
  }

  return {
    trajectory_id: traj.id,
    domain: traj.domain,
    environment: traj.environment,
    outcome: traj.outcome,
    page_title: ep.pageTitle,
    url: ep.url,
    step_range: `${ep.states[0]?.step ?? ep.states[0]?._idx}-${ep.states[ep.states.length - 1]?.step ?? ep.states[ep.states.length - 1]?._idx}`,
    snapshots: kept,
  };
}

/**
 * Ingest one trajectory into an already-open standalone `memory-manage` instance.
 */
export function ingestTrajectoryIntoMemory(mem, traj, baseTimestampMs) {
  const states = Array.isArray(traj.states) ? traj.states : [];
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

  // Turn 0: Trajectory overview block (goal + visited page index + outcome)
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
  const a0 = mem.addNode(s.id, {
    id: `${traj.id}-a0`,
    parentId: u0.id,
    role: 'assistant',
    content: [
      `Outcome: ${traj.outcome} (${states.length} steps across ${episodes.length} page episodes)`,
      `Visited pages:\n${pageRoadmap}`,
      lastState?.action ? `Final action: ${lastState.action}` : '',
      lastState?.thought ? `Final thought: ${String(lastState.thought).trim().slice(0, 500)}` : '',
    ]
      .filter(Boolean)
      .join('\n'),
    createdAt: baseTimestampMs + 1,
  });

  let parentId = a0.id;
  let detailCount = 0;

  // Turn 1..K: Per-page episode blocks + L3 cold accessibility_tree snapshots
  for (const ep of episodes) {
    const turnTs = baseTimestampMs + ep.episodeIndex * 10;
    const stepA = ep.states[0]?.step ?? ep.states[0]?._idx;
    const stepB = ep.states[ep.states.length - 1]?.step ?? ep.states[ep.states.length - 1]?._idx;
    const actions = ep.states
      .map((st) => (st.action ? `s${st.step ?? st._idx}: ${st.action}` : null))
      .filter(Boolean);
    const thoughts = ep.states
      .map((st) => {
        const th = String(st.thought || '').replace(/\s+/g, ' ').trim();
        return th ? `s${st.step ?? st._idx}: ${th}` : null;
      })
      .filter(Boolean);

    // Aggregate UI landmarks across the episode (first + last state capture both before/after dropdowns/dialogs)
    const landmarkSet = new Set();
    const sampleStates =
      ep.states.length <= 2 ? ep.states : [ep.states[0], ep.states[Math.floor(ep.states.length / 2)], ep.states[ep.states.length - 1]];
    for (const st of sampleStates) {
      for (const lm of extractUiLandmarks(st.accessibility_tree, 22)) landmarkSet.add(lm);
    }
    const landmarks = [...landmarkSet].slice(0, 32);

    const uEp = mem.addNode(s.id, {
      id: `${traj.id}-u${ep.episodeIndex}`,
      parentId,
      role: 'user',
      content: [
        `[Episode ${ep.episodeIndex} | Steps ${stepA}-${stepB} | Page: ${ep.pageTitle}]`,
        `URL: ${ep.urlShort}`,
        actions.length ? `Actions: ${actions.join(' ; ').slice(0, 800)}` : 'Actions: (page observation)',
      ].join('\n'),
      createdAt: turnTs,
    });

    const aEp = mem.addNode(s.id, {
      id: `${traj.id}-a${ep.episodeIndex}`,
      parentId: uEp.id,
      role: 'assistant',
      content: [
        thoughts.length ? `Thoughts:\n${thoughts.join('\n').slice(0, 1400)}` : 'Thoughts: (none)',
        landmarks.length ? `UI landmarks: ${landmarks.join(', ')}` : '',
      ]
        .filter(Boolean)
        .join('\n'),
      createdAt: turnTs + 1,
    });
    parentId = aEp.id;

    // Store lossless deduplicated a11y trees into L3 cold archive
    const hasTree = ep.states.some((st) => String(st.accessibility_tree || '').trim().length > 0);
    if (hasTree) {
      const payload = buildEpisodeColdPayload(traj, ep);
      saveBlockDetail({
        id: `dt-${traj.id}-ep${ep.episodeIndex}`,
        sessionId: s.id,
        blockId: aEp.id,
        nodeId: aEp.id,
        kind: 'tool_call',
        toolName: 'browser_a11y_snapshot',
        title: `Steps ${stepA}-${stepB} · ${ep.pageTitle}`.slice(0, 100),
        payload,
        sourceCreatedAt: turnTs + 1,
      });
      const receipt = `[页面快照] ${ep.pageTitle} (${ep.urlShort}) | steps ${stepA}-${stepB} | UI: ${landmarks.slice(0, 18).join(', ')}`;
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
    config: skipEmbed ? { ...runtimeConfig, embeddingBaseUrl: '', embeddingApiKey: '' } : runtimeConfig,
  });

  let manifest = null;
  if (needIngest) {
    const t0 = Date.now();
    const targetSet = new Set(haystackIds);
    const trajMap = await loadTrajectoriesByIds(trajectoriesPath, targetSet);
    if (trajMap.size !== targetSet.size) {
      throw new Error(`Expected ${targetSet.size} trajectories for ${domain}, found ${trajMap.size}`);
    }
    const baseMs = Date.UTC(2026, 0, 1);
    let totalSteps = 0;
    let totalEpisodes = 0;
    let totalDetails = 0;
    for (let i = 0; i < haystackIds.length; i += 1) {
      const traj = trajMap.get(haystackIds[i]);
      const r = ingestTrajectoryIntoMemory(mem, traj, baseMs + i * 3_600_000);
      totalSteps += r.steps;
      totalEpisodes += r.episodes;
      totalDetails += r.details;
    }
    manifest = {
      schemaVersion: INGEST_SCHEMA_VERSION,
      signature: expectedSig,
      domain,
      trajectoryCount: haystackIds.length,
      totalSteps,
      totalEpisodes,
      totalDetails,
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
