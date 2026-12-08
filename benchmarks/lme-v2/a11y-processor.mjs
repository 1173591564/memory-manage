/**
 * Deterministic, zero-LLM Web Accessibility Tree processor for LongMemEval-V2:
 *   1. Action Grounding (`groundActionWithTree`): resolves transient bid IDs like `click('a790')`
 *      using the BEFORE snapshot (`states[i-1]`, fallback `states[i]`) into semantic actions like
 *      `click(menuitem 'Filters')`.
 *   2. Semantic A11y Pruning (`pruneAccessibilityTree`): preserves role, hierarchy, sibling order,
 *      container boundaries (`dialog`/`menu`/`listbox`/`form`) and state attributes (`value`,
 *      `required`, `checked`, `expanded`, `selected=True`, `disabled`, `readonly`, `focused`),
 *      while stripping transient bids, screen-reader boilerplate, duplicate `StaticText`, PUA glyphs,
 *      and folding huge (>15-row) repetitive data tables.
 *   3. Git-Style Step Diff (`diffPrunedTrees`): extracts both `+NEW` subtrees (with nearest enclosing
 *      container header) and `~CHANGED` value/state mutations (e.g., `Priority: '5 - Planning' -> '3 - Moderate'`),
 *      plus a compact 1-line highlight for L2 `[State Changes]` and `detail_fts.delta_tok`.
 */

const CONTAINER_ROLES = new Set([
  'dialog',
  'alertdialog',
  'menu',
  'menubar',
  'listbox',
  'region',
  'navigation',
  'form',
  'tabpanel',
  'main',
  'complementary',
  'banner',
  'contentinfo',
  'alert',
  'status',
  'table',
  'grid',
  'treegrid',
]);

const HIGH_SIGNAL_CONTAINER_ROLES = new Set([
  'dialog',
  'alertdialog',
  'menu',
  'listbox',
  'alert',
  'form',
  'tabpanel',
]);

const BID_ACTION_FNS = new Set([
  'click',
  'dblclick',
  'fill',
  'select_option',
  'press',
  'clear',
  'focus',
  'hover',
]);

const EMPTY_WRAPPER_ROLES = new Set([
  'generic',
  'none',
  'presentation',
  'LayoutTable',
  'LayoutTableRow',
  'LayoutTableCell',
  'LineBreak',
  'InlineTextBox',
]);

const SALIENT_LANDMARK_ROLES = new Set([
  'heading',
  'dialog',
  'alertdialog',
  'menu',
  'menuitem',
  'tab',
  'button',
  'combobox',
  'checkbox',
  'radio',
  'textbox',
  'searchbox',
  'listbox',
  'option',
  'columnheader',
  'alert',
  'link',
]);

function cleanGlyphs(str) {
  return String(str || '')
    .replace(/[\ue000-\uf8ff]/g, '')
    .replace(/\\u[ef][0-9a-f]{3}/gi, '')
    .replace(/\u00a0/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function measureIndentDepth(rawLine) {
  let tabs = 0;
  let spaces = 0;
  for (let i = 0; i < rawLine.length; i += 1) {
    const ch = rawLine[i];
    if (ch === '\t') tabs += 1;
    else if (ch === ' ') spaces += 1;
    else break;
  }
  return tabs + Math.floor(spaces / 2);
}

/**
 * Parse a single accessibility tree line (raw or pruned) into structured role, name, bid, and attributes.
 */
function parseAxLine(rawLine) {
  const depth = measureIndentDepth(rawLine);
  let rest = rawLine.trim();
  if (!rest) return null;

  let bid = null;
  const bidMatch = /^\[([A-Za-z0-9_-]+)\]\s+/.exec(rest);
  if (bidMatch) {
    bid = bidMatch[1];
    rest = rest.slice(bidMatch[0].length);
  }

  const roleMatch = /^([A-Za-z_][A-Za-z0-9_-]*)(?:\s+(.*))?$/.exec(rest);
  if (!roleMatch) {
    return { depth, bid, role: '', name: cleanGlyphs(rest), attrsRaw: '', raw: rest };
  }
  const role = roleMatch[1];
  let tail = (roleMatch[2] || '').trim();

  let name = '';
  if (tail.startsWith("'") || tail.startsWith('"')) {
    const q = tail[0];
    let i = 1;
    let escaped = false;
    for (; i < tail.length; i += 1) {
      if (escaped) {
        escaped = false;
        continue;
      }
      if (tail[i] === '\\') {
        escaped = true;
        continue;
      }
      if (tail[i] === q) break;
    }
    if (i < tail.length) {
      name = cleanGlyphs(tail.slice(1, i).replace(/\\'/g, "'").replace(/\\"/g, '"'));
      tail = tail.slice(i + 1).trim();
    } else {
      name = cleanGlyphs(tail.slice(1));
      tail = '';
    }
  }

  if (tail.startsWith(',')) tail = tail.slice(1).trim();
  return { depth, bid, role, name, attrsRaw: tail, raw: rest };
}

/**
 * Extract only semantically meaningful attributes from an a11y attribute tail.
 */
function extractSemanticAttrs(attrsRaw) {
  const s = String(attrsRaw || '').trim();
  if (!s) return { kept: [], value: null, states: {} };

  const kept = [];
  const states = {};
  let value = null;

  // Match value='...' or value="..." (including escaped quotes)
  const valRe = /\bvalue=(?:'((?:\\'|[^'])*)'|"((?:\\"|[^"])*)")/;
  const vm = valRe.exec(s);
  if (vm) {
    const rawVal = cleanGlyphs((vm[1] ?? vm[2] ?? '').replace(/\\'/g, "'").replace(/\\"/g, '"'));
    if (rawVal) {
      value = rawVal.length > 120 ? `${rawVal.slice(0, 119)}…` : rawVal;
      kept.push(`value='${value}'`);
      states.value = value;
    }
  }

  const levelM = /\blevel=(\d+)/.exec(s);
  if (levelM) {
    kept.push(`level=${levelM[1]}`);
    states.level = levelM[1];
  }

  const expandedM = /\bexpanded=(True|False)\b/i.exec(s);
  if (expandedM) {
    const v = expandedM[1].toLowerCase() === 'true' ? 'True' : 'False';
    // Keep expanded=True always; keep expanded=False only if it's meaningful (we keep both for diffing transitions)
    kept.push(`expanded=${v}`);
    states.expanded = v;
  }

  const checkedM = /\bchecked(?:=(True|False|mixed))?\b/i.exec(s);
  if (checkedM) {
    const v = checkedM[1] ? checkedM[1] : 'True';
    kept.push(checkedM[1] ? `checked=${v}` : 'checked');
    states.checked = v.toLowerCase();
  }

  const selectedM = /\bselected=(True)\b/i.exec(s);
  if (selectedM) {
    kept.push('selected=True');
    states.selected = 'true';
  }

  const pressedM = /\bpressed=['"]?(true|mixed)['"]?/i.exec(s);
  if (pressedM) {
    kept.push(`pressed=${pressedM[1].toLowerCase()}`);
    states.pressed = pressedM[1].toLowerCase();
  }

  if (/\brequired\b/i.test(s)) {
    kept.push('required');
    states.required = 'true';
  }
  if (/\bdisabled\b/i.test(s)) {
    kept.push('disabled');
    states.disabled = 'true';
  }
  if (/\breadonly\b/i.test(s)) {
    kept.push('readonly');
    states.readonly = 'true';
  }
  if (/\binvalid\b/i.test(s)) {
    kept.push('invalid');
    states.invalid = 'true';
  }
  if (/\bfocused\b/i.test(s)) {
    kept.push('focused');
    states.focused = 'true';
  }

  return { kept, value, states };
}

/**
 * Parse a raw accessibility tree into a `bid -> element descriptor` lookup map.
 */
export function parseBidLookup(rawTree) {
  const map = new Map();
  const text = String(rawTree || '');
  if (!text) return map;

  const containerStack = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const parsed = parseAxLine(rawLine);
    if (!parsed || !parsed.role) continue;

    while (containerStack.length && containerStack[containerStack.length - 1].depth >= parsed.depth) {
      containerStack.pop();
    }

    if (parsed.bid) {
      const { kept } = extractSemanticAttrs(parsed.attrsRaw);
      const flags = kept.filter((k) => k === 'required' || k.startsWith('checked') || k.startsWith('expanded=True') || k === 'disabled');
      const nearestNamedContainer = [...containerStack]
        .reverse()
        .find((c) => HIGH_SIGNAL_CONTAINER_ROLES.has(c.role) && c.name);
      map.set(parsed.bid, {
        role: parsed.role,
        name: parsed.name,
        flags,
        container: nearestNamedContainer ? `${nearestNamedContainer.role} '${nearestNamedContainer.name}'` : '',
      });
    }

    if (CONTAINER_ROLES.has(parsed.role)) {
      containerStack.push({ depth: parsed.depth, role: parsed.role, name: parsed.name });
    }
  }
  return map;
}

function splitTopLevelArgs(argStr) {
  const args = [];
  let cur = '';
  let quote = null;
  let escaped = false;
  let depth = 0;
  for (let i = 0; i < argStr.length; i += 1) {
    const ch = argStr[i];
    if (escaped) {
      cur += ch;
      escaped = false;
      continue;
    }
    if (quote) {
      cur += ch;
      if (ch === '\\') escaped = true;
      else if (ch === quote) quote = null;
      continue;
    }
    if (ch === "'" || ch === '"') {
      quote = ch;
      cur += ch;
    } else if (ch === '(' || ch === '[' || ch === '{') {
      depth += 1;
      cur += ch;
    } else if (ch === ')' || ch === ']' || ch === '}') {
      depth = Math.max(0, depth - 1);
      cur += ch;
    } else if (ch === ',' && depth === 0) {
      args.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) args.push(cur.trim());
  return args;
}

function unquoteArg(s) {
  const t = String(s || '').trim();
  if ((t.startsWith("'") && t.endsWith("'")) || (t.startsWith('"') && t.endsWith('"'))) {
    return t.slice(1, -1).replace(/\\'/g, "'").replace(/\\"/g, '"');
  }
  return t;
}

/**
 * Ground a raw BrowserGym action (`click('a790')`, `fill('190', 'val', True)`) against
 * `prevTree` (BEFORE state, primary) with fallback to `curTree`.
 * Accepts either raw tree strings or pre-built `Map`s from `parseBidLookup`.
 */
export function groundActionWithTree(rawAction, prevTreeOrMap, curTreeOrMap) {
  const act = String(rawAction || '').trim();
  if (!act) return { text: '', isNoop: true, fn: '', grounded: false };

  const fnMatch = /^([a-zA-Z_][a-zA-Z0-9_]*)\(([\s\S]*)\)$/.exec(act);
  if (!fnMatch) {
    return { text: act.replace(/\s+/g, ' ').slice(0, 220), isNoop: false, fn: 'other', grounded: false };
  }
  const fn = fnMatch[1];
  const rawArgsStr = fnMatch[2];

  if (fn === 'noop') {
    return { text: act, isNoop: true, fn, grounded: true };
  }

  if (fn === 'send_msg_to_user' || fn === 'report_infeasible') {
    const args = splitTopLevelArgs(rawArgsStr);
    const msg = unquoteArg(args[0] || rawArgsStr).replace(/\s+/g, ' ').trim();
    return {
      text: `${fn}("${msg.slice(0, 260)}")`,
      isNoop: false,
      fn,
      grounded: true,
    };
  }

  if (!BID_ACTION_FNS.has(fn)) {
    return { text: act.replace(/\s+/g, ' ').slice(0, 220), isNoop: false, fn, grounded: true };
  }

  const args = splitTopLevelArgs(rawArgsStr);
  if (!args.length) return { text: act, isNoop: false, fn, grounded: false };

  const bid = unquoteArg(args[0]);
  const prevMap = prevTreeOrMap instanceof Map ? prevTreeOrMap : parseBidLookup(prevTreeOrMap);
  let info = prevMap.get(bid);
  if (!info && curTreeOrMap) {
    const curMap = curTreeOrMap instanceof Map ? curTreeOrMap : parseBidLookup(curTreeOrMap);
    info = curMap.get(bid);
  }

  if (!info) {
    return { text: act.replace(/\s+/g, ' ').slice(0, 220), isNoop: false, fn, grounded: false };
  }

  const shortName = info.name.length > 64 ? `${info.name.slice(0, 63)}…` : info.name;
  const flagTag = info.flags.length ? ` [${info.flags.join(',')}]` : '';
  const targetDesc = shortName ? `${info.role} '${shortName}'${flagTag}` : `${info.role}${flagTag}`;
  const containerSuffix = info.container ? ` @ ${info.container}` : '';

  // Keep meaningful secondary args (e.g., fill text, select_option value, press key); drop trailing boolean `True/False` on fill
  let extraArgs = args.slice(1);
  if (fn === 'fill' && extraArgs.length >= 2 && /^(True|False)$/i.test(extraArgs[extraArgs.length - 1])) {
    extraArgs = extraArgs.slice(0, -1);
  }
  const extraStr = extraArgs.length
    ? `, ${extraArgs.map((a) => (a.length > 80 ? `${a.slice(0, 79)}…'` : a)).join(', ')}`
    : '';

  return {
    text: `${fn}(${targetDesc}${extraStr})${containerSuffix}`,
    isNoop: false,
    fn,
    grounded: true,
    targetRole: info.role,
    targetName: info.name,
    container: info.container,
  };
}

/**
 * Semantic pruning of a raw accessibility tree:
 * preserves structure, container nesting, sibling order, and semantic states while stripping protocol noise.
 */
export function pruneAccessibilityTree(rawTree, opts = {}) {
  const text = String(rawTree || '');
  if (!text.trim()) return '';
  const maxTableRows = Number.isFinite(Number(opts.maxTableRows)) ? Number(opts.maxTableRows) : 15;
  const keepHeadRows = 6;
  const keepTailRows = 2;

  const rawLines = text.split(/\r?\n/);
  const nodes = [];

  let skipSubtreeDepth = -1;
  // Track depth adjustments when dropping empty wrapper elements
  const keptDepthStack = []; // { rawDepth, outDepth, role, name }

  for (const rawLine of rawLines) {
    const parsed = parseAxLine(rawLine);
    if (!parsed || !parsed.role) continue;

    if (skipSubtreeDepth >= 0) {
      if (parsed.depth > skipSubtreeDepth) continue;
      skipSubtreeDepth = -1;
    }

    // Skip pure skip-links navigation and empty live announcement boilerplate
    if (
      (parsed.role === 'navigation' && /^global skip links$/i.test(parsed.name))
      || (parsed.role === 'region' && /^there are 0 announcements displayed$/i.test(parsed.name))
    ) {
      skipSubtreeDepth = parsed.depth;
      continue;
    }

    while (keptDepthStack.length && keptDepthStack[keptDepthStack.length - 1].rawDepth >= parsed.depth) {
      keptDepthStack.pop();
    }

    const { kept: semanticAttrs, states } = extractSemanticAttrs(parsed.attrsRaw);
    // Drop verbose `expanded=False` on low-value unpinned/trivial items? Keep `expanded=False` on controls so state flips diff cleanly!
    const hasMeaningfulAttrs = semanticAttrs.length > 0;

    // Drop purely empty wrappers (`generic ''`, `none`, `presentation`, `LayoutTable*`)
    if (EMPTY_WRAPPER_ROLES.has(parsed.role) && !parsed.name && !hasMeaningfulAttrs) {
      continue;
    }
    if ((parsed.role === 'region' || parsed.role === 'group') && !parsed.name && !hasMeaningfulAttrs) {
      continue;
    }
    // Drop unpinned empty navigation menus (ServiceNow boilerplate)
    if (parsed.role === 'navigation' && /^unpinned .+ menu$/i.test(parsed.name) && !hasMeaningfulAttrs) {
      continue;
    }

    // Drop StaticText that verbatim repeats its immediate kept parent's accessible name
    const parent = keptDepthStack.length ? keptDepthStack[keptDepthStack.length - 1] : null;
    if (parsed.role === 'StaticText') {
      if (!parsed.name && !hasMeaningfulAttrs) continue;
      if (parent && parent.name && parsed.name && parent.name.toLowerCase() === parsed.name.toLowerCase() && !hasMeaningfulAttrs) {
        continue;
      }
    }

    const outDepth = parent ? parent.outDepth + 1 : 0;
    // Compact representation: avoid trailing empty quotes when no name
    const namePart = parsed.name ? ` '${parsed.name}'` : '';
    // Keep only non-default expanded=False when useful; drop `expanded=False` on StaticText (never happens)
    const attrPart = semanticAttrs.length ? `, ${semanticAttrs.join(', ')}` : '';
    const lineBody = `${parsed.role}${namePart}${attrPart}`;

    const node = {
      rawDepth: parsed.depth,
      outDepth,
      role: parsed.role,
      name: parsed.name,
      states,
      body: lineBody,
      inProtectedContainer: keptDepthStack.some(
        (a) => a.role === 'dialog' || a.role === 'alertdialog' || a.role === 'menu' || a.role === 'form',
      ),
    };
    nodes.push(node);
    keptDepthStack.push({ rawDepth: parsed.depth, outDepth, role: parsed.role, name: parsed.name });
  }

  // Smart large data-table row folding (only when > maxTableRows sibling `row` subtrees outside dialog/menu/form)
  const foldedNodes = foldLargeTableRows(nodes, maxTableRows, keepHeadRows, keepTailRows);

  return foldedNodes.map((n) => `${'  '.repeat(n.outDepth)}${n.body}`).join('\n');
}

function foldLargeTableRows(nodes, maxTableRows, keepHeadRows, keepTailRows) {
  if (nodes.length <= maxTableRows * 2) return nodes;

  // Identify contiguous spans of `row` subtrees at the same outDepth
  const out = [];
  let i = 0;
  while (i < nodes.length) {
    const cur = nodes[i];
    if (cur.role !== 'row' || cur.inProtectedContainer) {
      out.push(cur);
      i += 1;
      continue;
    }
    const rowDepth = cur.outDepth;
    const rowBlocks = [];
    let j = i;
    while (j < nodes.length && nodes[j].role === 'row' && nodes[j].outDepth === rowDepth && !nodes[j].inProtectedContainer) {
      const start = j;
      let end = j + 1;
      while (end < nodes.length && nodes[end].outDepth > rowDepth) end += 1;
      const slice = nodes.slice(start, end);
      const isHeader = slice.some((n) => n.role === 'columnheader');
      const isActive = slice.some((n) => n.states.focused || n.states.selected);
      rowBlocks.push({ slice, isHeader, isActive });
      j = end;
    }

    const dataRows = rowBlocks.filter((b) => !b.isHeader);
    if (dataRows.length <= maxTableRows) {
      for (const b of rowBlocks) out.push(...b.slice);
    } else {
      let dataIdx = 0;
      let omitted = 0;
      const totalData = dataRows.length;
      for (const b of rowBlocks) {
        if (b.isHeader) {
          if (omitted > 0) {
            out.push({ outDepth: rowDepth, body: `[... ${omitted} more rows omitted]` });
            omitted = 0;
          }
          out.push(...b.slice);
          continue;
        }
        const keep = dataIdx < keepHeadRows || dataIdx >= totalData - keepTailRows || b.isActive;
        dataIdx += 1;
        if (keep) {
          if (omitted > 0) {
            out.push({ outDepth: rowDepth, body: `[... ${omitted} more rows omitted]` });
            omitted = 0;
          }
          out.push(...b.slice);
        } else {
          omitted += 1;
        }
      }
      if (omitted > 0) {
        out.push({ outDepth: rowDepth, body: `[... ${omitted} more rows omitted]` });
      }
    }
    i = j;
  }
  return out;
}

function parsePrunedLines(prunedTree) {
  const out = [];
  const stack = [];
  for (const rawLine of String(prunedTree || '').split(/\r?\n/)) {
    const parsed = parseAxLine(rawLine);
    if (!parsed || !parsed.role) continue;
    while (stack.length && stack[stack.length - 1].depth >= parsed.depth) {
      stack.pop();
    }
    const { kept, states } = extractSemanticAttrs(parsed.attrsRaw);
    // Normalization for diffing ignores pure `focused` jitter so clicking around doesn't fake diffs
    const nonFocusAttrs = kept.filter((a) => a !== 'focused');
    const stableSig = `${parsed.role}${parsed.name ? ` '${parsed.name}'` : ''}${nonFocusAttrs.length ? `, ${nonFocusAttrs.join(', ')}` : ''}`;
    const stateSig = nonFocusAttrs.join(', ');
    const nearestContainer = [...stack].reverse().find((c) => CONTAINER_ROLES.has(c.role));
    const entry = {
      depth: parsed.depth,
      raw: rawLine,
      trimmed: rawLine.trim(),
      role: parsed.role,
      name: parsed.name,
      stableSig,
      stateSig,
      states,
      container: nearestContainer ? `${nearestContainer.role}${nearestContainer.name ? ` '${nearestContainer.name}'` : ''}` : '',
      containerRaw: nearestContainer ? nearestContainer.trimmed : '',
    };
    out.push(entry);
    stack.push({ depth: parsed.depth, role: parsed.role, name: parsed.name, trimmed: entry.trimmed });
  }
  return out;
}

/**
 * Git-style step-to-step diff between two pruned accessibility trees.
 * Captures BOTH `+NEW` subtrees (with parent container header) AND `~CHANGED` value/state mutations.
 */
export function diffPrunedTrees(prevPruned, curPruned) {
  const prevEntries = parsePrunedLines(prevPruned);
  const curEntries = parsePrunedLines(curPruned);

  const prevStableSet = new Set(prevEntries.map((e) => e.stableSig));
  const curStableSet = new Set(curEntries.map((e) => e.stableSig));

  // Build map of `(role, name)` -> Set of stateSigs in prev for value/state mutation detection
  const prevStateByKey = new Map();
  for (const e of prevEntries) {
    if (!e.name) continue;
    const key = `${e.role}|${e.name.toLowerCase()}`;
    let set = prevStateByKey.get(key);
    if (!set) {
      set = new Set();
      prevStateByKey.set(key, set);
    }
    set.add(e.stateSig);
  }

  const changedLines = [];
  const changedStableSigs = new Set();
  const seenChangeKey = new Set();

  for (const e of curEntries) {
    if (prevStableSet.has(e.stableSig)) continue;
    if (!e.name) continue;
    const key = `${e.role}|${e.name.toLowerCase()}`;
    const prevSigs = prevStateByKey.get(key);
    if (prevSigs && prevSigs.size > 0 && !prevSigs.has(e.stateSig)) {
      const oldSig = [...prevSigs][0] || '(none)';
      const newSig = e.stateSig || '(none)';
      // Only report meaningful value/state mutations (skip empty -> empty)
      if (oldSig !== newSig) {
        const dedupKey = `${key}|${oldSig}|${newSig}`;
        if (!seenChangeKey.has(dedupKey)) {
          seenChangeKey.add(dedupKey);
          changedLines.push(`~${e.role} '${e.name}': ${oldSig} -> ${newSig}`);
          changedStableSigs.add(e.stableSig);
        }
      }
    }
  }

  const rawAdded = curEntries.filter((e) => !prevStableSet.has(e.stableSig) && !changedStableSigs.has(e.stableSig));
  const removedCount = prevEntries.filter((e) => !curStableSet.has(e.stableSig)).length;
  const isMajorReload = curEntries.length > 40 && rawAdded.length > curEntries.length * 0.6;

  // Format added lines while injecting nearest enclosing container header once per container group
  const addedLines = [];
  const addedSigSet = new Set(rawAdded.map((e) => e.stableSig));
  let lastContainerInjected = '';
  for (const e of rawAdded) {
    if (
      e.containerRaw
      && !addedSigSet.has(e.containerRaw.replace(/,\s*focused\b/g, ''))
      && e.containerRaw !== lastContainerInjected
      && e.role !== 'RootWebArea'
    ) {
      addedLines.push(`[in ${e.container}]`);
      lastContainerInjected = e.containerRaw;
    } else if (!e.containerRaw) {
      lastContainerInjected = '';
    }
    addedLines.push(e.raw);
  }

  // Build compact 1-line high-signal highlight for L2 `[State Changes]` & `detail_fts.delta_tok`
  const highlightParts = [];
  for (const ch of changedLines.slice(0, 6)) {
    highlightParts.push(ch);
  }
  const newContainers = [];
  const newItems = [];
  const seenHl = new Set();
  for (const e of rawAdded) {
    if (HIGH_SIGNAL_CONTAINER_ROLES.has(e.role)) {
      const tag = `+${e.role}${e.name ? ` '${e.name}'` : ''}`;
      if (!seenHl.has(tag)) {
        seenHl.add(tag);
        newContainers.push(tag);
      }
    } else if (
      (SALIENT_LANDMARK_ROLES.has(e.role) || e.role === 'StaticText')
      && e.name
      && e.name.length <= 72
    ) {
      const tag = e.role === 'StaticText' ? e.name : `${e.name}`;
      const k = tag.toLowerCase();
      if (!seenHl.has(k)) {
        seenHl.add(k);
        newItems.push(tag);
      }
    }
  }
  if (newContainers.length) highlightParts.push(newContainers.slice(0, 4).join(', '));
  if (newItems.length) {
    const prefix = newContainers.length ? 'items: ' : '+';
    highlightParts.push(`${prefix}${newItems.slice(0, 14).join(', ')}`);
  }

  let compactHighlight = highlightParts.join(' | ');
  if (compactHighlight.length > 320) compactHighlight = `${compactHighlight.slice(0, 319)}…`;

  return {
    changedLines,
    addedLines,
    removedCount,
    isMajorReload,
    compactHighlight,
    hasChange: changedLines.length > 0 || rawAdded.length > 0,
  };
}

/**
 * Extract main-area UI landmarks from a pruned tree, skipping global navigation chrome
 * (`navigation 'Primary'`, `navigation 'Global skip links'`).
 */
export function extractMainAreaLandmarks(prunedTree, maxItems = 24) {
  const text = String(prunedTree || '');
  if (!text) return [];
  const noise = new Set([
    'all',
    'favorites',
    'history',
    'workspaces',
    'admin',
    'close',
    'help',
    'search',
    'clear',
    'more menus',
  ]);
  const out = [];
  const seen = new Set();
  let skipDepth = -1;

  for (const rawLine of text.split(/\r?\n/)) {
    const parsed = parseAxLine(rawLine);
    if (!parsed || !parsed.role) continue;
    if (skipDepth >= 0) {
      if (parsed.depth > skipDepth) continue;
      skipDepth = -1;
    }
    if (parsed.role === 'navigation' && /^(primary|global skip links)$/i.test(parsed.name)) {
      skipDepth = parsed.depth;
      continue;
    }
    if (!SALIENT_LANDMARK_ROLES.has(parsed.role) || !parsed.name || parsed.name.length < 2) continue;
    const isContainerLabel = parsed.role === 'dialog' || parsed.role === 'alertdialog' || parsed.role === 'menu';
    const key = isContainerLabel ? `${parsed.role}:${parsed.name.toLowerCase()}` : parsed.name.toLowerCase();
    if (noise.has(parsed.name.toLowerCase()) || seen.has(key)) continue;
    seen.add(key);

    const { states } = extractSemanticAttrs(parsed.attrsRaw);
    const suffix = states.required ? ' (required)' : states.checked ? ` (${states.checked})` : '';
    const label = isContainerLabel
      ? `${parsed.role}:${parsed.name}${suffix}`
      : `${parsed.name}${suffix}`;
    out.push(label);
    if (out.length >= maxItems) break;
  }
  return out;
}
