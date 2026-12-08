import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  diffPrunedTrees,
  extractMainAreaLandmarks,
  groundActionWithTree,
  parseBidLookup,
  pruneAccessibilityTree,
} from './a11y-processor.mjs';

const RAW_BEFORE = `RootWebArea 'Incidents View | ServiceNow', focused
\t[56] navigation 'Global skip links', visible
\t\t[57] link 'Skip to main content', clickable
\t[233] region 'There are 0 announcements displayed', visible, live='polite', relevant='additions text'
\t[62] navigation 'Primary', visible
\t\tnavigation 'Unpinned All menu', live='polite', relevant='additions text'
\t\t[79] button 'All', clickable, visible, expanded=False
\t\t[80] button 'Favorites', clickable, visible, expanded=False
\t[100] main ''
\t\t[101] generic ''
\t\t\t[a788] menuitem 'View \\uf135', visible, hasPopup='menu', expanded=False
\t\t\t[a790] menuitem 'Filters \\uf135', visible, hasPopup='menu', expanded=False
\t\t\t[a810] combobox 'Impact', clickable, visible, required, value='2 - Medium'
\t\t\t[a811] combobox 'Priority', clickable, visible, value='5 - Planning'
\t\t\t\tStaticText 'Priority'
\t\t\t[a812] button 'Submit', clickable, visible
\t\t\t\tStaticText 'Submit'`;

const RAW_AFTER = `RootWebArea 'Incidents View | ServiceNow', focused
\t[56] navigation 'Global skip links', visible
\t\t[57] link 'Skip to main content', clickable
\t[233] region 'There are 0 announcements displayed', visible, live='polite', relevant='additions text'
\t[62] navigation 'Primary', visible
\t\tnavigation 'Unpinned All menu', live='polite', relevant='additions text'
\t\t[79] button 'All', clickable, visible, expanded=False
\t\t[80] button 'Favorites', clickable, visible, expanded=False
\t[100] main ''
\t\t[101] generic ''
\t\t\t[a788] menuitem 'View \\uf135', visible, hasPopup='menu', expanded=False
\t\t\t[a790] menuitem 'Filters \\uf135', visible, focused, hasPopup='menu', expanded=True, controls='inc_flt'
\t\t\t[a798] menu 'Filters', clickable, visible, orientation='vertical'
\t\t\t\t[a800] menuitem 'Edit personal filters', visible
\t\t\t\t\tStaticText 'Edit personal filters'
\t\t\t\t[a807] menuitem 'Incident Mobile', visible
\t\t\t\t[a808] menuitem 'Incident Portal', visible
\t\t\t\t[a809] menuitem 'My Open Incidents', visible
\t\t\t[a810] combobox 'Impact', clickable, visible, required, value='1 - High'
\t\t\t[a811] combobox 'Priority', clickable, visible, value='3 - Moderate'
\t\t\t\tStaticText 'Priority'
\t\t\t[a812] button 'Submit', clickable, visible
\t\t\t\tStaticText 'Submit'`;

test('groundActionWithTree resolves bid against prevTree first and cleans PUA glyphs', () => {
  const prevMap = parseBidLookup(RAW_BEFORE);
  const curMap = parseBidLookup(RAW_AFTER);

  const g1 = groundActionWithTree("click('a790')", prevMap, curMap);
  assert.equal(g1.grounded, true);
  assert.equal(g1.isNoop, false);
  assert.equal(g1.text, "click(menuitem 'Filters')");

  const g2 = groundActionWithTree("fill('a810', '1 - High', True)", prevMap, curMap);
  assert.equal(g2.grounded, true);
  assert.match(g2.text, /fill\(combobox 'Impact' \[required\], '1 - High'\)/);

  // Fallback to curTree when bid only exists in curTree (e.g. newly opened menu item)
  const g3 = groundActionWithTree("click('a807')", prevMap, curMap);
  assert.equal(g3.grounded, true);
  assert.equal(g3.text, "click(menuitem 'Incident Mobile') @ menu 'Filters'");

  // Noop detection
  const gNoop = groundActionWithTree('noop(wait_ms=2500)', prevMap, curMap);
  assert.equal(gNoop.isNoop, true);

  // send_msg_to_user kept cleanly
  const gMsg = groundActionWithTree('send_msg_to_user("Done: 3 items")', prevMap, curMap);
  assert.equal(gMsg.isNoop, false);
  assert.match(gMsg.text, /send_msg_to_user\("Done: 3 items"\)/);
});

test('pruneAccessibilityTree strips boilerplate & duplicate StaticText while preserving roles, order, and states', () => {
  const pruned = pruneAccessibilityTree(RAW_BEFORE);
  assert.doesNotMatch(pruned, /Global skip links|Skip to main content/);
  assert.doesNotMatch(pruned, /0 announcements displayed|Unpinned All menu/);
  assert.doesNotMatch(pruned, /\[a790\]|clickable|visible|live=|relevant=|\\uf135/);
  assert.doesNotMatch(pruned, /generic ''/);
  // Duplicate StaticText 'Submit' and 'Priority' must be dropped
  assert.doesNotMatch(pruned, /StaticText 'Submit'/);
  assert.doesNotMatch(pruned, /StaticText 'Priority'/);
  // Essential semantic states & order preserved
  assert.match(pruned, /menuitem 'Filters', expanded=False/);
  assert.match(pruned, /combobox 'Impact', value='2 - Medium', required/);
  assert.match(pruned, /combobox 'Priority', value='5 - Planning'/);
  assert.ok(pruned.indexOf("combobox 'Impact'") < pruned.indexOf("combobox 'Priority'"));
});

test('pruneAccessibilityTree folds >15-row data tables but never folds dialogs or forms', () => {
  const rows = [];
  rows.push("RootWebArea 'List'");
  rows.push("\t[1] table 'Incidents'");
  rows.push("\t\t[2] row ''");
  rows.push("\t\t\t[3] columnheader 'Number'");
  for (let i = 1; i <= 20; i += 1) {
    rows.push(`\t\t[${10 + i}] row ''`);
    rows.push(`\t\t\t[${100 + i}] gridcell 'INC${String(i).padStart(4, '0')}'${i === 12 ? ', focused' : ''}`);
  }
  rows.push("\t[500] dialog 'Personalize Form'");
  for (let i = 1; i <= 20; i += 1) {
    rows.push(`\t\t[${600 + i}] checkbox 'Field ${i}', checked`);
  }

  const pruned = pruneAccessibilityTree(rows.join('\n'));
  assert.match(pruned, /columnheader 'Number'/);
  assert.match(pruned, /INC0001/);
  assert.match(pruned, /INC0006/);
  assert.match(pruned, /INC0012/, 'Focused row inside folded table must be preserved');
  assert.match(pruned, /INC0020/);
  assert.match(pruned, /more rows omitted/);
  // All 20 checkboxes inside dialog must be preserved
  assert.match(pruned, /checkbox 'Field 1', checked/);
  assert.match(pruned, /checkbox 'Field 12', checked/);
  assert.match(pruned, /checkbox 'Field 20', checked/);
});

test('diffPrunedTrees captures +NEW menu subtree AND ~CHANGED value/state flips', () => {
  const prevP = pruneAccessibilityTree(RAW_BEFORE);
  const curP = pruneAccessibilityTree(RAW_AFTER);
  const diff = diffPrunedTrees(prevP, curP);

  assert.equal(diff.hasChange, true);
  assert.equal(diff.isMajorReload, false);

  // ~CHANGED captures both expanded flip and Priority/Impact value flips
  const changedJoined = diff.changedLines.join('\n');
  assert.match(changedJoined, /~menuitem 'Filters': expanded=False -> expanded=True/);
  assert.match(changedJoined, /~combobox 'Priority': value='5 - Planning' -> value='3 - Moderate'/);
  assert.match(changedJoined, /~combobox 'Impact': value='2 - Medium', required -> value='1 - High', required/);

  // +NEW captures newly opened menu and its items
  const addedJoined = diff.addedLines.join('\n');
  assert.match(addedJoined, /menu 'Filters'/);
  assert.match(addedJoined, /menuitem 'Incident Mobile'/);
  assert.match(addedJoined, /menuitem 'Incident Portal'/);
  assert.match(addedJoined, /menuitem 'My Open Incidents'/);

  // Compact highlight includes both changed values and new menu items
  assert.match(diff.compactHighlight, /Priority/);
  assert.match(diff.compactHighlight, /3 - Moderate/);
  assert.match(diff.compactHighlight, /\+menu 'Filters'/);
  assert.match(diff.compactHighlight, /Incident Mobile/);

  // Main-area landmarks skip Primary nav ('All', 'Favorites')
  const landmarks = extractMainAreaLandmarks(curP);
  assert.ok(!landmarks.includes('All'));
  assert.ok(!landmarks.includes('Favorites'));
  assert.ok(landmarks.some((x) => x.includes('Impact (required)')));
  assert.ok(landmarks.some((x) => x.includes('menu:Filters')));
});
