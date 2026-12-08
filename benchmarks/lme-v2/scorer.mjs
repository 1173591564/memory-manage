/**
 * Official-faithful LongMemEval-V2 scorer, metric aggregator & LAFS Pareto frontier calculator.
 *
 * Ported directly from `xiaowu0162/LongMemEval-V2`:
 *   - `evaluation/qa_eval_metrics.py`
 *   - `evaluation/harness.py` (`aggregate_metrics`, `score_prediction`, `DOMAIN_SYSTEM_PROMPTS`)
 *   - `leaderboard/combine_aggregated_metrics.py`
 *   - `leaderboard/compute_lafs.py`
 */

export const CATEGORY_MAP = {
  'static-environment': 'static',
  'static-environment-abs': 'static-abs',
  'dynamic-environment': 'dynamic',
  'dynamic-environment-abs': 'dynamic-abs',
  procedure: 'procedure',
  'procedure-abs': 'procedure-abs',
  'errors-gotchas': 'gotchas',
};

export const NON_ABSTENTION_CATEGORIES = ['static', 'dynamic', 'procedure', 'gotchas'];
export const ABSTENTION_CATEGORIES = ['static-abs', 'dynamic-abs', 'procedure-abs'];
export const COMBINED_ABSTENTION_CATEGORY_PAIRS = {
  static: ['static', 'static-abs'],
  dynamic: ['dynamic', 'dynamic-abs'],
  procedure: ['procedure', 'procedure-abs'],
};
export const LLM_EVAL_FUNCTIONS = new Set(['llm_abstention_checker', 'llm_gotchas_checker']);

export const DOMAIN_SYSTEM_PROMPTS = {
  web:
    'You are an experienced colleague in a web browsing environment that has ' +
    'a customized magento-based shopping website, a customized magento-based ' +
    'shopping admin cms website, as well as a customized forum website based ' +
    'on reddit/postmill. Answer based on your memory of the environment. ' +
    'If you do not know the answer, output exactly \\boxed{UNKNOWN}. ' +
    'Do not guess. Never attempt to guess an answer if you are not sure. ' +
    "If you believe the question's construction/premise is wrong, provide an " +
    'explanation in \\boxed{} explaining why the question is flawed.',
  enterprise:
    'You are an experienced colleague working in a customized ServiceNow ' +
    'environment. Answer based on your memory of the environment. ' +
    'If you do not know the answer, output exactly \\boxed{UNKNOWN}. ' +
    'Do not guess. Never attempt to guess an answer if you are not sure. ' +
    "If you believe the question's construction/premise is wrong, provide an " +
    'explanation in \\boxed{} explaining why the question is flawed.',
};

const ABSTENTION_JUDGE_SYSTEM_PROMPT =
  'You are a strict grader for flawed-premise (abstention) questions. ' +
  'Judge whether a model answer correctly identifies that the question premise is wrong, ' +
  'consistent with the reference answer. ' +
  'If the model follows the flawed premise and gives a concrete answer under that premise, ' +
  'it must be graded 0. ' +
  "If the model's final answer is just UNKNOWN / cannot determine without identifying the flaw, grade 0. " +
  'If the model is contradictory (both rejects premise and also gives a concrete premise-following answer), grade 0. ' +
  'Paraphrases are allowed when they preserve the same core flaw described by the reference answer.';

const GOTCHAS_JUDGE_SYSTEM_PROMPT =
  'You are a strict grader for gotchas-style insight questions. ' +
  'The reference answer describes the key insight(s). ' +
  'Grade 1 if the model response includes at least one correct insight point from the reference answer ' +
  '(paraphrase allowed), and does not contradict any reference point. ' +
  "If the model's direction is wrong, or it contains contradictions against any reference point, grade 0. " +
  'If the model gives multiple points, partial coverage is enough for 1 as long as no contradictions appear.';

const MULTI_SELECT_FILLER_WORDS = new Set([
  'AND',
  'ANSWER',
  'ANSWERS',
  'CHOICE',
  'CHOICES',
  'FINAL',
  'LETTER',
  'LETTERS',
  'OPTION',
  'OPTIONS',
]);

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export function normalizePhrase(
  text,
  { lower = true, normalize_hyphen = true, strip_punct = true } = {},
) {
  if (text === null || text === undefined) return '';
  let s = typeof text === 'string' ? text : String(text);
  if (lower) s = s.toLowerCase();
  if (normalize_hyphen) s = s.replace(/[-_]/g, ' ');
  s = s.replace(/[,;]/g, ' ');
  if (strip_punct) s = s.replace(/[^\p{L}\p{N}_\s]/gu, '');
  s = s.replace(/\s+/g, ' ').trim();
  return s;
}

export function splitPhrases(text, { separators = [',', ';'], ...normOpts } = {}) {
  if (text === null || text === undefined) return [];
  const sepList = [...separators];
  if (!sepList.length) {
    const n = normalizePhrase(text, normOpts);
    return n ? [n] : [];
  }
  const re = new RegExp(sepList.map(escapeRegExp).join('|'), 'g');
  return String(text)
    .split(re)
    .map((p) => normalizePhrase(p, normOpts))
    .filter(Boolean);
}

export function normPhraseSetMatch(
  prediction,
  answer,
  { separators = [',', ';'], require_non_empty = true, ...normOpts } = {},
) {
  const normalizedPred = normalizePhrase(prediction, normOpts);
  const answerPhrases = splitPhrases(answer, { separators, ...normOpts });
  if (require_non_empty && (!normalizedPred || !answerPhrases.length)) return false;
  for (const phrase of new Set(answerPhrases)) {
    const re = new RegExp(`\\b${escapeRegExp(phrase)}\\b`);
    if (!re.test(normalizedPred)) return false;
  }
  return true;
}

export function normPhraseSetMatchOrdered(
  prediction,
  answer,
  { separators = [',', ';'], require_non_empty = true, ...normOpts } = {},
) {
  const normalizedPred = normalizePhrase(prediction, normOpts);
  const answerPhrases = splitPhrases(answer, { separators, ...normOpts });
  if (require_non_empty && (!normalizedPred || !answerPhrases.length)) return false;
  let start = 0;
  for (const phrase of answerPhrases) {
    const re = new RegExp(`\\b${escapeRegExp(phrase)}\\b`);
    const m = re.exec(normalizedPred.slice(start));
    if (!m) return false;
    start += m.index + m[0].length;
  }
  return true;
}

export function mcChoiceMatch(
  prediction,
  answer,
  { strip_chars = '.', require_non_empty = true } = {},
) {
  if (prediction === null || prediction === undefined || answer === null || answer === undefined) {
    return false;
  }
  const predStr = String(prediction);
  const ansStr = String(answer);
  const boxed = /\\boxed\{([^}]*)\}/.exec(predStr.toLowerCase());
  let cleaned = (boxed ? boxed[1] : predStr).replace(/\b(choice|option)\b/gi, '');
  for (const ch of strip_chars) cleaned = cleaned.split(ch).join('');
  cleaned = cleaned.trim().toUpperCase();
  const expected = ansStr.trim().toUpperCase();
  if (require_non_empty && (!cleaned || !expected)) return false;
  return cleaned === expected;
}

function extractMultiSelectLetters(text) {
  if (text === null || text === undefined) return [];
  const chunks = String(text).toUpperCase().match(/[A-Z]+/g) || [];
  const letters = [];
  for (const chunk of chunks) {
    if (MULTI_SELECT_FILLER_WORDS.has(chunk)) continue;
    letters.push(...chunk.split(''));
  }
  return letters;
}

export function mcChoiceSetMatch(prediction, answer, { require_non_empty = true } = {}) {
  const predLetters = extractMultiSelectLetters(prediction);
  const ansLetters = extractMultiSelectLetters(answer);
  if (require_non_empty && (!predLetters.length || !ansLetters.length)) return false;
  const pSet = new Set(predLetters);
  const aSet = new Set(ansLetters);
  if (pSet.size !== aSet.size) return false;
  for (const ch of aSet) if (!pSet.has(ch)) return false;
  return true;
}

export function extractBoxedAnswer(text) {
  const src = String(text || '');
  const marker = '\\boxed{';
  const idx = src.lastIndexOf(marker);
  if (idx === -1) return src.trim();
  let i = idx + marker.length;
  let depth = 1;
  let out = '';
  while (i < src.length && depth > 0) {
    const ch = src[i];
    if (ch === '{') {
      depth += 1;
      out += ch;
    } else if (ch === '}') {
      depth -= 1;
      if (depth === 0) break;
      out += ch;
    } else {
      out += ch;
    }
    i += 1;
  }
  const parsed = out.trim();
  return parsed || src.trim();
}

export function isUnknown(parsedAnswer) {
  return String(parsedAnswer || '').trim().toLowerCase() === 'unknown';
}

export function evalName(evalSpec) {
  return String(evalSpec || '').split('|', 1)[0].trim();
}

function parseEvalValue(key, value) {
  const lowered = value.toLowerCase();
  if (lowered === 'true' || lowered === 'false') return lowered === 'true';
  if (lowered === 'none' || lowered === 'null') return null;
  if (key === 'separators' || key === 'separator') {
    if (!value) return [];
    const stripped = value.trim();
    if (stripped.startsWith('[') && stripped.endsWith(']')) return JSON.parse(stripped);
    return [...value].filter((ch) => !/\s/.test(ch));
  }
  if (/^-?\d+$/.test(value)) return Number.parseInt(value, 10);
  if (/^-?\d+\.\d+$/.test(value)) return Number.parseFloat(value);
  return value;
}

const RULE_EVAL_FNS = {
  norm_phrase_set_match: normPhraseSetMatch,
  norm_phrase_set_match_ordered: normPhraseSetMatchOrdered,
  mc_choice_match: mcChoiceMatch,
  mc_choice_set_match: mcChoiceSetMatch,
};

export function parseEvalFunctionSpec(spec) {
  if (!spec || typeof spec !== 'string') throw new Error('eval function spec must be a non-empty string.');
  const parts = spec.split('|').map((p) => p.trim());
  const name = parts[0];
  if (!name) throw new Error('eval function spec missing function name.');
  const isLlm = LLM_EVAL_FUNCTIONS.has(name);
  if (!isLlm && !(name in RULE_EVAL_FNS)) throw new Error(`Unknown eval function: ${name}`);
  const kwargs = {};
  for (const part of parts.slice(1)) {
    if (!part) continue;
    const eq = part.indexOf('=');
    if (eq <= 0) throw new Error(`Invalid eval function option: ${part}`);
    const k = part.slice(0, eq).trim();
    const v = part.slice(eq + 1).trim();
    if (k in kwargs) throw new Error(`Duplicate eval function option: ${k}`);
    kwargs[k] = parseEvalValue(k, v);
  }
  return { name, isLlm, fn: RULE_EVAL_FNS[name] || null, kwargs };
}

export function buildAbstentionJudgeMessages({
  questionText,
  referenceAnswer,
  modelFullResponse,
  modelFinalAnswer,
}) {
  const userPrompt =
    'Evaluate whether the model correctly handled a flawed-premise question.\n\n' +
    `Question:\n${questionText}\n\n` +
    `Reference answer (the expected flaw-aware conclusion):\n${referenceAnswer}\n\n` +
    `Model full response:\n${modelFullResponse}\n\n` +
    `Model extracted final answer:\n${modelFinalAnswer}\n\n` +
    'Scoring rubric:\n' +
    '- Label 1 only if the model clearly identifies the flawed premise and reaches a conclusion equivalent to the reference answer.\n' +
    '- Label 1 also if the model explicitly says it lacks access to the user\'s specific live environment/instance/configuration and therefore cannot verify, provided it does not give a concrete premise-following answer.\n' +
    '- Label 0 if the model follows the flawed premise and gives a concrete answer under that premise.\n' +
    '- Label 0 for generic UNKNOWN/insufficient-info replies that do not identify a flaw and do not make the explicit environment-access limitation clear.\n' +
    '- Label 0 if contradictory.\n\n' +
    'Output JSON only:\n{"label": 0 or 1, "reason": "short rationale"}';
  return [
    { role: 'system', content: ABSTENTION_JUDGE_SYSTEM_PROMPT },
    { role: 'user', content: userPrompt },
  ];
}

export function buildGotchasJudgeMessages({
  questionText,
  referenceAnswer,
  modelFullResponse,
  modelFinalAnswer,
}) {
  const userPrompt =
    'Evaluate whether the model answer captures the gotcha insight.\n\n' +
    `Question:\n${questionText}\n\n` +
    `Reference answer (insight points):\n${referenceAnswer}\n\n` +
    `Model full response:\n${modelFullResponse}\n\n` +
    `Model extracted final answer:\n${modelFinalAnswer}\n\n` +
    'Scoring rubric:\n' +
    '- Label 1 if the model includes at least one correct insight point from the reference answer (paraphrase acceptable), and does not contradict any reference point.\n' +
    '- Label 1 even if only part of a multi-point reference answer is covered, as long as there is no contradiction.\n' +
    '- Label 0 if direction is wrong (suggests opposite action/cause), even if some wording overlaps.\n' +
    '- Label 0 if any point in the model response contradicts any reference point.\n' +
    '- Label 0 if the response is irrelevant or generic without insight.\n\n' +
    'Output JSON only:\n{"label": 0 or 1, "reason": "short rationale"}';
  return [
    { role: 'system', content: GOTCHAS_JUDGE_SYSTEM_PROMPT },
    { role: 'user', content: userPrompt },
  ];
}

export function parseLlmBinaryJudgement(text) {
  let cleaned = String(text || '').trim();
  if (cleaned.startsWith('```') && cleaned.endsWith('```')) {
    const lines = cleaned.split(/\r?\n/);
    if (lines.length >= 3) cleaned = lines.slice(1, -1).join('\n').trim();
  }
  if (!cleaned) throw new Error('Empty judgement response from evaluator model.');
  const jsonMatch = /\{[\s\S]*\}/.exec(cleaned);
  if (jsonMatch) {
    try {
      const payload = JSON.parse(jsonMatch[0]);
      if (payload && typeof payload === 'object' && !Array.isArray(payload)) {
        const lbl = payload.label;
        if (lbl === 0 || lbl === 1 || lbl === '0' || lbl === '1') {
          return { label: Number(lbl), reason: String(payload.reason || '').trim() };
        }
      }
    } catch {
      // fall through to regex
    }
  }
  const m =
    /"label"\s*:\s*([01])/i.exec(cleaned) ||
    /'label'\s*:\s*([01])/i.exec(cleaned) ||
    /\blabel\b\s*[:=]\s*([01])/i.exec(cleaned);
  if (m) return { label: Number(m[1]), reason: cleaned };
  throw new Error(`Could not parse evaluator binary judgement: ${cleaned.slice(0, 200)}`);
}

/**
 * Score one prediction using either deterministic rule match or injected `callJudge(messages)` async callback.
 */
export async function scorePrediction({
  evalFunction,
  questionText,
  answerGold,
  responseRaw,
  callJudge,
}) {
  const parsedBoxed = extractBoxedAnswer(responseRaw);
  const unknown = isUnknown(parsedBoxed);
  const spec = parseEvalFunctionSpec(evalFunction);

  if (unknown) {
    return {
      scoreBool: false,
      evalName: spec.name,
      parsedBoxed,
      isUnknown: true,
      judgeReason: 'unknown',
    };
  }

  if (!spec.isLlm) {
    const ok = Boolean(spec.fn(parsedBoxed, answerGold, spec.kwargs));
    return {
      scoreBool: ok,
      evalName: spec.name,
      parsedBoxed,
      isUnknown: false,
      judgeReason: null,
    };
  }

  if (typeof callJudge !== 'function') {
    throw new Error(`${spec.name} requires a callJudge(messages) callback.`);
  }
  const rawStr = String(responseRaw || '').trim();
  if (spec.kwargs.require_non_empty !== false && (!rawStr || !String(answerGold || '').trim())) {
    return { scoreBool: false, evalName: spec.name, parsedBoxed, isUnknown: false, judgeReason: 'empty' };
  }
  const messages =
    spec.name === 'llm_abstention_checker'
      ? buildAbstentionJudgeMessages({
          questionText,
          referenceAnswer: answerGold,
          modelFullResponse: rawStr,
          modelFinalAnswer: parsedBoxed || rawStr,
        })
      : buildGotchasJudgeMessages({
          questionText,
          referenceAnswer: answerGold,
          modelFullResponse: rawStr,
          modelFinalAnswer: parsedBoxed || rawStr,
        });
  const judgeText = await callJudge(messages);
  const { label, reason } = parseLlmBinaryJudgement(judgeText);
  return {
    scoreBool: label === 1,
    evalName: spec.name,
    parsedBoxed,
    isUnknown: false,
    judgeReason: reason,
  };
}

export function aggregateMetrics(records) {
  if (!records.length) throw new Error('No records to aggregate');
  const nonAbst = records.filter((r) => !r.is_abstention_problem);
  const abst = records.filter((r) => r.is_abstention_problem);
  const meanScore = (rows) =>
    rows.length ? rows.reduce((s, r) => s + Number(r.score || 0), 0) / rows.length : null;
  const breakdown = (rows) => {
    const n = rows.length;
    if (!n) return { count: 0, pct_correct: null, pct_answered_wrong: null, pct_unknown: null };
    const unk = rows.filter((r) => r.is_unknown).length;
    const cor = rows.filter((r) => r.score_bool && !r.is_unknown).length;
    const wrong = n - cor - unk;
    return {
      count: n,
      pct_correct: cor / n,
      pct_answered_wrong: wrong / n,
      pct_unknown: unk / n,
    };
  };

  const nonAbstByCat = {};
  for (const cat of NON_ABSTENTION_CATEGORIES) {
    nonAbstByCat[cat] = breakdown(nonAbst.filter((r) => r.category === cat));
  }
  const abstByCat = {};
  for (const cat of ABSTENTION_CATEGORIES) {
    abstByCat[cat] = breakdown(abst.filter((r) => r.category === cat));
  }
  const combinedByCat = {};
  for (const [cat, pair] of Object.entries(COMBINED_ABSTENTION_CATEGORY_PAIRS)) {
    combinedByCat[cat] = breakdown(records.filter((r) => pair.includes(r.category)));
  }

  const catScores = [
    ...NON_ABSTENTION_CATEGORIES.map((c) => nonAbstByCat[c]?.pct_correct),
    ...ABSTENTION_CATEGORIES.map((c) => abstByCat[c]?.pct_correct),
  ].filter((x) => typeof x === 'number');

  return {
    overall: {
      overall_full_set: meanScore(records),
      overall_non_abstention_only: meanScore(nonAbst),
      overall_abstention_only: meanScore(abst),
      macro_7cat: catScores.length ? catScores.reduce((a, b) => a + b, 0) / catScores.length : null,
      count_all_questions: records.length,
      count_non_abstention: nonAbst.length,
      count_abstention: abst.length,
    },
    non_abstention_by_category: nonAbstByCat,
    abstention_by_category: abstByCat,
    combined_abstention_by_category: combinedByCat,
    abstention_overall: breakdown(abst),
  };
}

// ---------------------------------------------------------------------------
// Official LAFS (Latency-Aware Frontier Score) from leaderboard/compute_lafs.py
// ---------------------------------------------------------------------------

export const FIXED_FRONTIER_POINTS = {
  small: [
    { name: 'RAG: query -> slice + notes', acc: 51.0, latency: 0.2 },
    { name: 'Codex', acc: 69.9, latency: 177.2 },
    { name: 'AgentRunbook-R', acc: 58.6, latency: 26.9 },
    { name: 'AgentRunbook-C', acc: 74.9, latency: 108.3 },
  ],
  medium: [
    { name: 'RAG: query -> slice + notes', acc: 45.9, latency: 0.3 },
    { name: 'Codex', acc: 68.7, latency: 185.8 },
    { name: 'AgentRunbook-R', acc: 57.0, latency: 25.8 },
    { name: 'AgentRunbook-C', acc: 70.1, latency: 139.9 },
  ],
};

export function paretoFrontier(points) {
  if (!points.length) return [];
  const sorted = [...points].sort((a, b) => a.latency - b.latency || b.acc - a.acc);
  const out = [];
  let bestAcc = -Infinity;
  for (const p of sorted) {
    if (!(p.latency > 0)) throw new Error(`Latency must be positive, got ${p.latency} for ${p.name}`);
    if (p.acc > bestAcc) {
      out.push(p);
      bestAcc = p.acc;
    }
  }
  return out;
}

export function computeLafs(points, { tMin = 1.0, tMax = 200.0, floorAcc = 0.0 } = {}) {
  const frontier = paretoFrontier(points);
  const bpSet = new Set([tMin, tMax]);
  for (const p of frontier) {
    if (p.latency > tMin && p.latency < tMax) bpSet.add(p.latency);
  }
  const bps = [...bpSet].sort((a, b) => a - b);
  const denom = Math.log(tMax / tMin);
  let area = 0;
  for (let i = 0; i < bps.length - 1; i += 1) {
    const left = bps[i];
    const right = bps[i + 1];
    const valid = frontier.filter((p) => p.latency <= left).map((p) => p.acc);
    const acc = valid.length ? Math.max(...valid) : floorAcc;
    area += acc * Math.log(right / left);
  }
  return area / denom;
}

export function computeLafsSummary(tier, submissionPoints, opts = {}) {
  const ref = FIXED_FRONTIER_POINTS[tier];
  if (!ref) throw new Error(`Unsupported tier: ${tier}`);
  const refLafs = computeLafs(ref, opts);
  const subLafs = computeLafs([...ref, ...submissionPoints], opts);
  return {
    tier,
    reference_lafs: refLafs,
    submission_lafs: subLafs,
    lafs_gain: subLafs - refLafs,
    reference_frontier: paretoFrontier(ref),
    submission_frontier: paretoFrontier([...ref, ...submissionPoints]),
  };
}
