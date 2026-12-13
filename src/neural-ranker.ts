/**
 * Three-Tier Continual Learning Ranker (pure TypeScript Float32Array, zero dependencies).
 *
 * Implements CONTRACT-V2.1-LEARNING §3–§4:
 *   - Tier 0 (<20 labeled): Layer 0 MemRL utility Q & query-conditioned prototype gentle nudge;
 *   - Tier 1 (>=20 labeled): 16-dim Bayesian Residual Logistic Head solved via exact full-batch IRLS
 *     (Newton-Raphson, globally convex, <1ms) with posterior covariance H^-1 for bounded UCB exploration;
 *   - Tier 2 (>=300 labeled): Tiny 16->8->1 Residual MLP (zero-init output, 145 params) trained with
 *     class-balanced BCE + within-turn Pairwise RankNet via full-batch AdamW, promoted only when beating
 *     both v2 baseline and Tier 1 on temporal holdout AUC & MCC with TPR recall guardrail.
 */
import { getDb } from './host.js';
import { errorMessage } from './errors.js';
import {
  FEATURE_DIM,
  loadFeedbackDataset,
  setFeedbackLabeledListener,
} from './feedback-store.js';
import type {
  ConfusionMatrixMetrics,
  LearnerStatus,
  LearnerTier,
  MemoryFeedbackRecord,
} from './types.js';

export const META_LEARNER_KEY = 'memory_learner_v1';
export const TIER1_MIN_SAMPLES = 20;
export const TIER2_MIN_SAMPLES = 300;
const MIN_VAL_SAMPLES = 6;
const RETRAIN_DEBOUNCE_LABELS = 5;
const TIME_DECAY_DAYS = 90;
const UCB_GAMMA = 0.35;
const MLP_HIDDEN = 8;

export interface ResidualMlpWeights {
  /** Row-major [MLP_HIDDEN x FEATURE_DIM] */
  w1: number[];
  /** [MLP_HIDDEN] */
  b1: number[];
  /** [MLP_HIDDEN] */
  w2: number[];
  b2: number;
}

export interface PersistedLearnerArtifact {
  version: 1;
  tier: LearnerTier;
  activeModel: 'baseline' | 'linear_bayes' | 'residual_mlp';
  alpha: number;
  gateThreshold: number;
  linearWeights: number[];
  /** Row-major [FEATURE_DIM x FEATURE_DIM] posterior covariance H^-1 */
  hessianInv: number[];
  mlpWeights: ResidualMlpWeights | null;
  promoted: boolean;
  rejectReason: string;
  labeledCountAtTrain: number;
  lastTrainedAt: number;
  baselineMetrics: ConfusionMatrixMetrics | null;
  learnedMetrics: ConfusionMatrixMetrics | null;
}

const cachedArtifactByDb = new WeakMap<object, PersistedLearnerArtifact | null>();
let pendingLabelsSinceTrain = 0;
let autoTrainTimer: ReturnType<typeof setTimeout> | null = null;

/* ---------- Math Primitives ---------- */

export function sigmoid(z: number): number {
  if (z >= 35) return 1 - 1e-15;
  if (z <= -35) return 1e-15;
  return 1 / (1 + Math.exp(-z));
}

export function logitClipped(p: number): number {
  const c = Math.max(0.02, Math.min(0.98, Number.isFinite(p) ? p : 0.5));
  return Math.log(c / (1 - c));
}

function silu(x: number): number {
  return x * sigmoid(x);
}

function siluGrad(x: number): number {
  const s = sigmoid(x);
  return s * (1 + x * (1 - s));
}

export function computeAlpha(labeledCount: number): number {
  if (labeledCount < TIER1_MIN_SAMPLES) return 0;
  return Math.max(0, Math.min(1, (labeledCount - 15) / 35));
}

function clampFeature(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return 0;
  return v < min ? min : (v > max ? max : v);
}

export interface FeatureBuildInput {
  triggerSim?: number;
  triggerLexCov?: number;
  contentVecS1?: number;
  contentVecS2?: number;
  bm25?: number;
  lexCoverage?: number;
  strictHit?: boolean;
  rrfScore?: number;
  hasRerank?: boolean;
  rerankScore?: number;
  entityHit?: boolean;
  entityDfRatio?: number;
  channelCount?: number;
  ageDays?: number;
  hasAttachments?: boolean;
  qaChars?: number;
  utilityQ?: number;
  protoContrast?: number;
}

/** Build the locked 16-dim normalized feature vector (CONTRACT-V2.1-LEARNING §3). */
export function buildRecallFeatureVector(inp: FeatureBuildInput): number[] {
  const bm25Norm = Math.min(1, Math.log1p(Math.max(0, inp.bm25 || 0)) / 4);
  const rrfNorm = Math.min(1, Math.max(0, inp.rrfScore || 0) * 30);
  const entityScore = inp.entityHit ? Math.max(0, 1 - clampFeature(inp.entityDfRatio || 0, 0, 1)) : 0;
  const recencyDecay = Math.exp(-Math.max(0, inp.ageDays || 0) / 45);
  const lenTerm = Math.min(1, Math.log1p(Math.max(0, inp.qaChars || 0)) / 8);
  const structuralRichness = (inp.hasAttachments ? 0.5 : 0) + 0.5 * lenTerm;
  return [
    clampFeature(inp.triggerSim || 0, 0, 1),
    clampFeature(inp.triggerLexCov || 0, 0, 1),
    clampFeature(inp.contentVecS1 || 0, 0, 1),
    clampFeature(inp.contentVecS2 || 0, 0, 1),
    clampFeature(bm25Norm, 0, 1),
    clampFeature(inp.lexCoverage || 0, 0, 1),
    inp.strictHit ? 1 : 0,
    clampFeature(rrfNorm, 0, 1),
    inp.hasRerank ? 1 : 0,
    clampFeature(inp.rerankScore || 0, 0, 1),
    clampFeature(entityScore, 0, 1),
    clampFeature((inp.channelCount || 0) / 3, 0, 1),
    clampFeature(recencyDecay, 0, 1),
    clampFeature(structuralRichness, 0, 1),
    clampFeature(inp.utilityQ || 0, -1, 1),
    clampFeature(inp.protoContrast || 0, -1, 1),
  ].map((v) => Math.round(v * 10000) / 10000);
}

/* ---------- Linear Algebra (16x16 Gauss-Jordan Inversion with Partial Pivoting) ---------- */

function invertSymmetricPD(mat: Float64Array, n: number): Float64Array | null {
  const aug = new Float64Array(n * 2 * n);
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j < n; j += 1) {
      aug[i * 2 * n + j] = mat[i * n + j] + (i === j ? 1e-6 : 0);
    }
    aug[i * 2 * n + n + i] = 1;
  }

  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    let pivotAbs = Math.abs(aug[col * 2 * n + col]);
    for (let r = col + 1; r < n; r += 1) {
      const a = Math.abs(aug[r * 2 * n + col]);
      if (a > pivotAbs) {
        pivotAbs = a;
        pivotRow = r;
      }
    }
    if (pivotAbs < 1e-12) return null;
    if (pivotRow !== col) {
      for (let j = 0; j < 2 * n; j += 1) {
        const tmp = aug[col * 2 * n + j];
        aug[col * 2 * n + j] = aug[pivotRow * 2 * n + j];
        aug[pivotRow * 2 * n + j] = tmp;
      }
    }
    const diag = aug[col * 2 * n + col];
    for (let j = 0; j < 2 * n; j += 1) aug[col * 2 * n + j] /= diag;
    for (let r = 0; r < n; r += 1) {
      if (r === col) continue;
      const factor = aug[r * 2 * n + col];
      if (factor === 0) continue;
      for (let j = 0; j < 2 * n; j += 1) {
        aug[r * 2 * n + j] -= factor * aug[col * 2 * n + j];
      }
    }
  }

  const inv = new Float64Array(n * n);
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j < n; j += 1) {
      inv[i * n + j] = aug[i * 2 * n + n + j];
    }
  }
  return inv;
}

function quadForm(x: readonly number[], mat: readonly number[], n: number): number {
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    const xi = x[i] || 0;
    if (xi === 0) continue;
    let row = 0;
    const off = i * n;
    for (let j = 0; j < n; j += 1) {
      row += (mat[off + j] || 0) * (x[j] || 0);
    }
    sum += xi * row;
  }
  return sum > 0 ? sum : 0;
}

/* ---------- Training Sample Preparation (Complaint-Bias Immune Weighting) ---------- */

interface PreparedSample {
  userNodeId: string;
  x: Float64Array;
  z0: number;
  y: 0 | 1;
  weight: number;
}

function prepareSamples(records: MemoryFeedbackRecord[], nowMs: number): PreparedSample[] {
  const dayMs = 86_400_000;
  let rawPosW = 0;
  let rawNegW = 0;

  const temp = records.map((r) => {
    const y: 0 | 1 = (r.label === 1 || r.label === 2) ? 1 : 0;
    const ts = r.labeledAt || r.createdAt || nowMs;
    const ageDays = Math.max(0, (nowMs - ts) / dayMs);
    const timeW = Math.exp(-ageDays / TIME_DECAY_DAYS);
    const srcW = r.wasMissed ? 1.5 : (r.label === 2 ? 0.6 : 1.0);
    const baseW = timeW * srcW;
    if (y === 1) rawPosW += baseW;
    else rawNegW += baseW;
    return { r, y, baseW };
  });

  // Inverse-frequency class balance + recall protection factor (1.25x on positives),
  // clamped so extreme skew never explodes gradients.
  const totalW = Math.max(1e-6, rawPosW + rawNegW);
  const posScale = rawPosW > 0 ? Math.max(0.5, Math.min(4.0, (0.5 * totalW / rawPosW) * 1.25)) : 1.25;
  const negScale = rawNegW > 0 ? Math.max(0.5, Math.min(4.0, 0.5 * totalW / rawNegW)) : 1.0;

  return temp.map(({ r, y, baseW }) => {
    const x = new Float64Array(FEATURE_DIM);
    for (let i = 0; i < FEATURE_DIM; i += 1) x[i] = r.features[i] || 0;
    return {
      userNodeId: r.userNodeId,
      x,
      z0: logitClipped(r.baseScore),
      y,
      weight: baseW * (y === 1 ? posScale : negScale),
    };
  });
}

/* ---------- Tier 1: Exact Convex IRLS Bayesian Residual Logistic Head ---------- */

function fitBayesianResidualLinear(
  samples: PreparedSample[],
  alpha: number,
  lambda: number,
): { weights: number[]; hessianInv: number[] } {
  const d = FEATURE_DIM;
  const theta = new Float64Array(d);
  const effAlpha = Math.max(0.15, alpha);

  const evalLoss = (w: Float64Array): number => {
    let loss = 0.5 * lambda * w.reduce((s, v) => s + v * v, 0);
    for (const s of samples) {
      let dot = 0;
      for (let i = 0; i < d; i += 1) dot += w[i] * s.x[i];
      const p = sigmoid(s.z0 + effAlpha * dot);
      loss += s.weight * (s.y === 1 ? -Math.log(p) : -Math.log(1 - p));
    }
    return loss;
  };

  let lastH = new Float64Array(d * d);
  for (let i = 0; i < d; i += 1) lastH[i * d + i] = lambda;

  for (let iter = 0; iter < 12; iter += 1) {
    const grad = new Float64Array(d);
    const H = new Float64Array(d * d);
    for (let i = 0; i < d; i += 1) {
      grad[i] = lambda * theta[i];
      H[i * d + i] = lambda;
    }

    for (const s of samples) {
      let dot = 0;
      for (let i = 0; i < d; i += 1) dot += theta[i] * s.x[i];
      const p = sigmoid(s.z0 + effAlpha * dot);
      const err = s.weight * effAlpha * (p - s.y);
      const cur = s.weight * effAlpha * effAlpha * Math.max(1e-6, p * (1 - p));
      for (let i = 0; i < d; i += 1) {
        const xi = s.x[i];
        grad[i] += err * xi;
        const off = i * d;
        for (let j = i; j < d; j += 1) {
          const val = cur * xi * s.x[j];
          H[off + j] += val;
          if (j !== i) H[j * d + i] += val;
        }
      }
    }

    lastH = H;
    const hInv = invertSymmetricPD(H, d);
    if (!hInv) break;

    const step = new Float64Array(d);
    let stepNormSq = 0;
    for (let i = 0; i < d; i += 1) {
      let v = 0;
      const off = i * d;
      for (let j = 0; j < d; j += 1) v += hInv[off + j] * grad[j];
      step[i] = v;
      stepNormSq += v * v;
    }
    if (stepNormSq < 1e-10) break;

    // Backtracking line search for guaranteed monotone convergence
    const curLoss = evalLoss(theta);
    let scale = 1.0;
    const cand = new Float64Array(d);
    let accepted = false;
    for (let ls = 0; ls < 8; ls += 1) {
      for (let i = 0; i < d; i += 1) cand[i] = theta[i] - scale * step[i];
      if (evalLoss(cand) <= curLoss + 1e-9) {
        theta.set(cand);
        accepted = true;
        break;
      }
      scale *= 0.5;
    }
    if (!accepted) break;
  }

  const finalHInv = invertSymmetricPD(lastH, d);
  const hessianInv = finalHInv
    ? Array.from(finalHInv)
    : Array.from({ length: d * d }, (_, idx) => (Math.floor(idx / d) === idx % d ? 1 / Math.max(1, lambda) : 0));

  return { weights: Array.from(theta), hessianInv };
}

/* ---------- Tier 2: Tiny Residual MLP (16 -> 8 SiLU -> 1, Zero-Init Output, AdamW + RankNet) ---------- */

function initMlpWeights(): ResidualMlpWeights {
  // Deterministic PRNG (Mulberry32) so training & tests are 100% reproducible
  let seed = 0x51a7b3c9;
  const rand = () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const scale = Math.sqrt(2 / (FEATURE_DIM + MLP_HIDDEN));
  const w1 = new Array<number>(MLP_HIDDEN * FEATURE_DIM);
  for (let i = 0; i < w1.length; i += 1) {
    w1[i] = (rand() * 2 - 1) * scale;
  }
  return {
    w1,
    b1: new Array<number>(MLP_HIDDEN).fill(0),
    // LoRA-style zero initialization on output layer: step 0 = pure v2 baseline!
    w2: new Array<number>(MLP_HIDDEN).fill(0),
    b2: 0,
  };
}

function forwardMlpDelta(x: ArrayLike<number>, m: ResidualMlpWeights): { delta: number; pre: Float64Array; h: Float64Array } {
  const pre = new Float64Array(MLP_HIDDEN);
  const h = new Float64Array(MLP_HIDDEN);
  let delta = m.b2;
  for (let k = 0; k < MLP_HIDDEN; k += 1) {
    let s = m.b1[k];
    const off = k * FEATURE_DIM;
    for (let j = 0; j < FEATURE_DIM; j += 1) {
      s += m.w1[off + j] * (x[j] || 0);
    }
    pre[k] = s;
    const act = silu(s);
    h[k] = act;
    delta += m.w2[k] * act;
  }
  return { delta, pre, h };
}

function fitResidualMlp(samples: PreparedSample[], alpha: number): ResidualMlpWeights {
  const w = initMlpWeights();
  const effAlpha = Math.max(0.25, alpha);
  const totalParams = MLP_HIDDEN * FEATURE_DIM + MLP_HIDDEN + MLP_HIDDEN + 1;
  const m1 = new Float64Array(totalParams);
  const m2 = new Float64Array(totalParams);
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const wd = 0.015;
  const pairLambda = 0.5;
  const epochs = 140;

  // Pre-index within-turn positive/negative pairs for Pairwise RankNet
  const byTurn = new Map<string, { pos: number[]; neg: number[] }>();
  for (let i = 0; i < samples.length; i += 1) {
    const uid = samples[i].userNodeId;
    if (!uid) continue;
    let g = byTurn.get(uid);
    if (!g) {
      g = { pos: [], neg: [] };
      byTurn.set(uid, g);
    }
    if (samples[i].y === 1) g.pos.push(i);
    else g.neg.push(i);
  }
  const pairs: Array<{ pIdx: number; nIdx: number; weight: number }> = [];
  for (const g of byTurn.values()) {
    if (!g.pos.length || !g.neg.length) continue;
    for (const pIdx of g.pos) {
      for (const nIdx of g.neg) {
        pairs.push({ pIdx, nIdx, weight: Math.min(samples[pIdx].weight, samples[nIdx].weight) });
      }
    }
  }

  const gradW1 = new Float64Array(MLP_HIDDEN * FEATURE_DIM);
  const gradB1 = new Float64Array(MLP_HIDDEN);
  const gradW2 = new Float64Array(MLP_HIDDEN);
  const normFactor = Math.max(1, samples.reduce((s, x) => s + x.weight, 0));

  for (let ep = 1; ep <= epochs; ep += 1) {
    gradW1.fill(0);
    gradB1.fill(0);
    gradW2.fill(0);
    let gradB2 = 0;

    // Forward cache across batch
    const preList: Float64Array[] = new Array(samples.length);
    const hList: Float64Array[] = new Array(samples.length);
    const zList = new Float64Array(samples.length);
    const dZ = new Float64Array(samples.length);

    for (let i = 0; i < samples.length; i += 1) {
      const s = samples[i];
      const f = forwardMlpDelta(s.x, w);
      preList[i] = f.pre;
      hList[i] = f.h;
      const z = s.z0 + effAlpha * f.delta;
      zList[i] = z;
      const p = sigmoid(z);
      dZ[i] = (s.weight * (p - s.y)) / normFactor;
    }

    // Within-turn Pairwise RankNet gradients: log(1 + exp(-(z+ - z-)))
    if (pairs.length > 0) {
      const pairNorm = Math.max(1, pairs.reduce((s, p) => s + p.weight, 0));
      for (const pair of pairs) {
        const diff = zList[pair.pIdx] - zList[pair.nIdx];
        const coeff = (pairLambda * pair.weight * (-sigmoid(-diff))) / pairNorm;
        dZ[pair.pIdx] += coeff;
        dZ[pair.nIdx] -= coeff;
      }
    }

    // Backprop from dZ -> (w2, b2, w1, b1)
    for (let i = 0; i < samples.length; i += 1) {
      const gOut = dZ[i] * effAlpha;
      if (gOut === 0) continue;
      const s = samples[i];
      const h = hList[i];
      const pre = preList[i];
      gradB2 += gOut;
      for (let k = 0; k < MLP_HIDDEN; k += 1) {
        gradW2[k] += gOut * h[k];
        const gPre = gOut * w.w2[k] * siluGrad(pre[k]);
        gradB1[k] += gPre;
        const off = k * FEATURE_DIM;
        for (let j = 0; j < FEATURE_DIM; j += 1) {
          gradW1[off + j] += gPre * s.x[j];
        }
      }
    }

    // Global gradient norm clip (5.0)
    let gNormSq = gradB2 * gradB2;
    for (let i = 0; i < gradW1.length; i += 1) gNormSq += gradW1[i] * gradW1[i];
    for (let i = 0; i < gradB1.length; i += 1) gNormSq += gradB1[i] * gradB1[i];
    for (let i = 0; i < gradW2.length; i += 1) gNormSq += gradW2[i] * gradW2[i];
    const clipScale = gNormSq > 25 ? 5 / Math.sqrt(gNormSq) : 1;

    // Cosine LR schedule: 0.05 -> 0.003
    const lr = 0.003 + 0.5 * (0.05 - 0.003) * (1 + Math.cos((Math.PI * ep) / epochs));
    const bc1 = 1 - Math.pow(beta1, ep);
    const bc2 = 1 - Math.pow(beta2, ep);

    let pCursor = 0;
    const adamUpdate = (val: number, gRaw: number, applyDecay: boolean): number => {
      const g = gRaw * clipScale;
      const idx = pCursor++;
      m1[idx] = beta1 * m1[idx] + (1 - beta1) * g;
      m2[idx] = beta2 * m2[idx] + (1 - beta2) * g * g;
      const mHat = m1[idx] / bc1;
      const vHat = m2[idx] / bc2;
      const decayed = applyDecay ? val * (1 - lr * wd) : val;
      return decayed - (lr * mHat) / (Math.sqrt(vHat) + eps);
    };

    for (let i = 0; i < w.w1.length; i += 1) w.w1[i] = adamUpdate(w.w1[i], gradW1[i], true);
    for (let i = 0; i < w.b1.length; i += 1) w.b1[i] = adamUpdate(w.b1[i], gradB1[i], false);
    for (let i = 0; i < w.w2.length; i += 1) w.w2[i] = adamUpdate(w.w2[i], gradW2[i], true);
    w.b2 = adamUpdate(w.b2, gradB2, false);
  }

  return w;
}

/* ---------- Diagonal Confusion Matrix, AUC, Pairwise Acc & Threshold Calibration ---------- */

export function computeRocAuc(scores: readonly number[], labels: readonly (0 | 1)[]): number {
  let posTotal = 0;
  let negTotal = 0;
  for (const y of labels) {
    if (y === 1) posTotal += 1;
    else negTotal += 1;
  }
  if (posTotal === 0 || negTotal === 0) return 0.5;

  let wins = 0;
  for (let i = 0; i < scores.length; i += 1) {
    if (labels[i] !== 1) continue;
    const sp = scores[i];
    for (let j = 0; j < scores.length; j += 1) {
      if (labels[j] !== 0) continue;
      if (sp > scores[j]) wins += 1;
      else if (sp === scores[j]) wins += 0.5;
    }
  }
  return wins / (posTotal * negTotal);
}

function computeWithinTurnPairwiseAcc(
  scores: readonly number[],
  labels: readonly (0 | 1)[],
  turnIds: readonly string[],
): number | null {
  const groups = new Map<string, { pos: number[]; neg: number[] }>();
  for (let i = 0; i < scores.length; i += 1) {
    const t = turnIds[i];
    if (!t) continue;
    let g = groups.get(t);
    if (!g) {
      g = { pos: [], neg: [] };
      groups.set(t, g);
    }
    if (labels[i] === 1) g.pos.push(scores[i]);
    else g.neg.push(scores[i]);
  }
  let total = 0;
  let wins = 0;
  for (const g of groups.values()) {
    if (!g.pos.length || !g.neg.length) continue;
    for (const sp of g.pos) {
      for (const sn of g.neg) {
        total += 1;
        if (sp > sn) wins += 1;
        else if (sp === sn) wins += 0.5;
      }
    }
  }
  return total > 0 ? wins / total : null;
}

export function evaluateAtThreshold(
  scores: readonly number[],
  labels: readonly (0 | 1)[],
  turnIds: readonly string[],
  threshold: number,
): ConfusionMatrixMetrics {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (let i = 0; i < scores.length; i += 1) {
    const pred = scores[i] >= threshold ? 1 : 0;
    const y = labels[i];
    if (pred === 1 && y === 1) tp += 1;
    else if (pred === 1 && y === 0) fp += 1;
    else if (pred === 0 && y === 1) fn += 1;
    else tn += 1;
  }
  const tpr = tp + fn > 0 ? tp / (tp + fn) : 0;
  const fpr = fp + tn > 0 ? fp / (fp + tn) : 0;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const beta2 = 1.5 * 1.5;
  const f15 = precision + tpr > 0 ? ((1 + beta2) * precision * tpr) / (beta2 * precision + tpr) : 0;
  const denom = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
  const mcc = denom > 0 ? (tp * tn - fp * fn) / denom : 0;
  const auc = computeRocAuc(scores, labels);
  const pairwiseAcc = computeWithinTurnPairwiseAcc(scores, labels, turnIds);

  const r4 = (v: number) => Math.round(v * 10000) / 10000;
  return {
    tp,
    fp,
    fn,
    tn,
    tpr: r4(tpr),
    fpr: r4(fpr),
    precision: r4(precision),
    f15: r4(f15),
    mcc: r4(mcc),
    auc: r4(auc),
    pairwiseAcc: pairwiseAcc === null ? null : r4(pairwiseAcc),
  };
}

/**
 * Search probability threshold tau* maximizing F1.5 subject to the hard TPR recall floor,
 * preventing Complaint-Bias collapse ("stop recalling to eliminate FP").
 */
function calibrateThreshold(
  scores: readonly number[],
  labels: readonly (0 | 1)[],
  turnIds: readonly string[],
  tprFloor: number,
): { threshold: number; metrics: ConfusionMatrixMetrics } {
  const candidates = new Set<number>([0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]);
  for (const s of scores) {
    if (s > 0.05 && s < 0.95) candidates.add(Math.round(s * 1000) / 1000);
  }
  const sorted = [...candidates].sort((a, b) => a - b);

  let bestTau = 0.35;
  let bestMetrics = evaluateAtThreshold(scores, labels, turnIds, bestTau);
  let foundSafe = false;

  for (const tau of sorted) {
    const m = evaluateAtThreshold(scores, labels, turnIds, tau);
    if (m.tpr + 1e-9 >= tprFloor) {
      if (
        !foundSafe
        || m.mcc > bestMetrics.mcc + 0.005
        || (Math.abs(m.mcc - bestMetrics.mcc) <= 0.005 && m.f15 > bestMetrics.f15)
      ) {
        foundSafe = true;
        bestTau = tau;
        bestMetrics = m;
      }
    }
  }

  if (!foundSafe) {
    // Choose highest TPR candidate as fallback
    for (const tau of sorted) {
      const m = evaluateAtThreshold(scores, labels, turnIds, tau);
      if (m.tpr > bestMetrics.tpr || (m.tpr === bestMetrics.tpr && m.mcc > bestMetrics.mcc)) {
        bestTau = tau;
        bestMetrics = m;
      }
    }
  }

  return { threshold: bestTau, metrics: bestMetrics };
}

/* ---------- Persistence in `meta` Table ---------- */

function readPersistedArtifact(): PersistedLearnerArtifact | null {
  const db = getDb();
  const ref = db as unknown as object;
  if (cachedArtifactByDb.has(ref)) return cachedArtifactByDb.get(ref) ?? null;
  try {
    const row = db.get('meta', { key: META_LEARNER_KEY }) as { value?: string } | null;
    if (!row?.value) {
      cachedArtifactByDb.set(ref, null);
      return null;
    }
    const parsed = JSON.parse(row.value) as PersistedLearnerArtifact;
    if (!parsed || parsed.version !== 1) {
      cachedArtifactByDb.set(ref, null);
      return null;
    }
    cachedArtifactByDb.set(ref, parsed);
    return parsed;
  } catch {
    cachedArtifactByDb.set(ref, null);
    return null;
  }
}

function writePersistedArtifact(artifact: PersistedLearnerArtifact | null): void {
  const db = getDb();
  const ref = db as unknown as object;
  if (!artifact) {
    try {
      db.delete('meta', { key: META_LEARNER_KEY });
    } catch { /* ignore */ }
    cachedArtifactByDb.set(ref, null);
    return;
  }
  db.upsert('meta', { key: META_LEARNER_KEY, value: JSON.stringify(artifact) });
  cachedArtifactByDb.set(ref, artifact);
}

export function invalidateLearnerCache(): void {
  try {
    const db = getDb();
    cachedArtifactByDb.delete(db as unknown as object);
  } catch { /* host not configured yet */ }
}

/* ---------- Public Training, Reset, Status & Inference APIs ---------- */

/**
 * Full-batch replay training with temporal 80/20 shadow validation gate.
 * Automatically trains Tier 1 (>=20) and runs the Tier 2 MLP Arena (>=300).
 */
export function trainMemoryLearner(opts?: { force?: boolean; nowMs?: number }): LearnerStatus {
  const now = opts?.nowMs ?? Date.now();
  const { trainable, counts } = loadFeedbackDataset();
  const prev = readPersistedArtifact();
  const n = trainable.length;

  if (n < TIER1_MIN_SAMPLES) {
    return getLearnerStatus();
  }

  // Rolling temporal 80/20 split (last 20% newest labeled items form holdout)
  const valSize = Math.max(MIN_VAL_SAMPLES, Math.floor(n * 0.2));
  const splitIdx = n - valSize;
  const trainRecs = trainable.slice(0, splitIdx);
  const valRecs = trainable.slice(splitIdx);

  const valLabels: Array<0 | 1> = valRecs.map((r) => (r.label === 1 || r.label === 2 ? 1 : 0));
  const valTurns = valRecs.map((r) => r.userNodeId);
  const valHasPos = valLabels.includes(1);
  const valHasNeg = valLabels.includes(0);

  const alpha = computeAlpha(n);
  const lambda = Math.max(0.5, 8.0 / Math.sqrt(Math.max(1, trainRecs.length)));
  const trainSamples = prepareSamples(trainRecs, now);

  // Evaluate deterministic v2 baseline on holdout
  const valBaseScores = valRecs.map((r) => Math.max(0, Math.min(1, r.baseScore)));
  const baseEval = valHasPos && valHasNeg
    ? calibrateThreshold(valBaseScores, valLabels, valTurns, 0.88)
    : null;
  const tprFloor = baseEval ? Math.max(0.88, baseEval.metrics.tpr - 0.03) : 0.88;

  // Train Tier 1 (Bayesian Residual Logistic IRLS)
  const linFit = fitBayesianResidualLinear(trainSamples, alpha, lambda);
  const valLinScores = valRecs.map((r) => {
    const z0 = logitClipped(r.baseScore);
    let dot = 0;
    for (let i = 0; i < FEATURE_DIM; i += 1) dot += linFit.weights[i] * (r.features[i] || 0);
    return sigmoid(z0 + alpha * dot);
  });
  const linEval = valHasPos && valHasNeg
    ? calibrateThreshold(valLinScores, valLabels, valTurns, tprFloor)
    : null;

  // Optional Tier 2 Arena (>=300 labeled samples): Tiny Residual MLP
  let mlpFit: ResidualMlpWeights | null = null;
  let mlpEval: { threshold: number; metrics: ConfusionMatrixMetrics } | null = null;
  if (n >= TIER2_MIN_SAMPLES) {
    mlpFit = fitResidualMlp(trainSamples, alpha);
    const valMlpScores = valRecs.map((r) => {
      const z0 = logitClipped(r.baseScore);
      const { delta } = forwardMlpDelta(r.features, mlpFit!);
      return sigmoid(z0 + alpha * delta);
    });
    if (valHasPos && valHasNeg) {
      mlpEval = calibrateThreshold(valMlpScores, valLabels, valTurns, tprFloor);
    }
  }

  // Shadow Gate Promotion Check
  let promoted = false;
  let activeModel: 'baseline' | 'linear_bayes' | 'residual_mlp' = 'baseline';
  let tier: LearnerTier = 0;
  let gateThreshold = 0.35;
  let bestMetrics: ConfusionMatrixMetrics | null = linEval?.metrics ?? null;
  let rejectReason = '';

  if (!baseEval || !linEval) {
    rejectReason = '验证集缺少正例或负例，等待更多双类标注后再评估上线';
  } else {
    const linPasses = (
      (linEval.metrics.auc >= baseEval.metrics.auc + 0.01
        || (baseEval.metrics.auc >= 0.99 && linEval.metrics.mcc >= baseEval.metrics.mcc + 0.01))
      && linEval.metrics.mcc >= baseEval.metrics.mcc
      && linEval.metrics.tpr + 1e-9 >= tprFloor
    );

    const mlpPasses = !!mlpEval && (
      (mlpEval.metrics.auc >= baseEval.metrics.auc + 0.01
        || (baseEval.metrics.auc >= 0.99 && mlpEval.metrics.mcc >= baseEval.metrics.mcc + 0.01))
      && mlpEval.metrics.mcc >= baseEval.metrics.mcc
      && mlpEval.metrics.tpr + 1e-9 >= tprFloor
    );

    const linComposite = linEval.metrics.auc + 0.5 * linEval.metrics.mcc;
    const mlpComposite = mlpEval ? (mlpEval.metrics.auc + 0.5 * mlpEval.metrics.mcc) : -Infinity;

    if (mlpPasses && (!linPasses || mlpComposite > linComposite + 0.005)) {
      promoted = true;
      activeModel = 'residual_mlp';
      tier = 2;
      gateThreshold = mlpEval!.threshold;
      bestMetrics = mlpEval!.metrics;
    } else if (linPasses) {
      promoted = true;
      activeModel = 'linear_bayes';
      tier = 1;
      gateThreshold = linEval.threshold;
      bestMetrics = linEval.metrics;
    } else {
      rejectReason = `验证集未达门禁（AUC ${baseEval.metrics.auc.toFixed(3)}→${linEval.metrics.auc.toFixed(3)}, MCC ${baseEval.metrics.mcc.toFixed(3)}→${linEval.metrics.mcc.toFixed(3)}, TPR ${(linEval.metrics.tpr * 100).toFixed(0)}%）`;
    }
  }

  // Refit final serving weights on 100% of trainable samples once promoted (keeping holdout metrics honest!)
  let servingLin = linFit;
  let servingMlp = mlpFit;
  if (promoted) {
    const allSamples = prepareSamples(trainable, now);
    const fullLambda = Math.max(0.5, 8.0 / Math.sqrt(Math.max(1, allSamples.length)));
    servingLin = fitBayesianResidualLinear(allSamples, alpha, fullLambda);
    if (activeModel === 'residual_mlp') {
      servingMlp = fitResidualMlp(allSamples, alpha);
    }
  }

  // If rejected and a previous promoted artifact exists, keep previous serving weights while updating diagnostics
  const artifact: PersistedLearnerArtifact = promoted
    ? {
        version: 1,
        tier,
        activeModel,
        alpha,
        gateThreshold,
        linearWeights: servingLin.weights,
        hessianInv: servingLin.hessianInv,
        mlpWeights: servingMlp,
        promoted: true,
        rejectReason: '',
        labeledCountAtTrain: n,
        lastTrainedAt: now,
        baselineMetrics: baseEval?.metrics ?? null,
        learnedMetrics: bestMetrics,
      }
    : {
        version: 1,
        tier: prev?.promoted ? prev.tier : 0,
        activeModel: prev?.promoted ? prev.activeModel : 'baseline',
        alpha: prev?.promoted ? prev.alpha : 0,
        gateThreshold: prev?.promoted ? prev.gateThreshold : 0.35,
        linearWeights: prev?.promoted ? prev.linearWeights : linFit.weights,
        hessianInv: prev?.promoted ? prev.hessianInv : linFit.hessianInv,
        mlpWeights: prev?.promoted ? prev.mlpWeights : mlpFit,
        promoted: !!prev?.promoted,
        rejectReason,
        labeledCountAtTrain: n,
        lastTrainedAt: now,
        baselineMetrics: baseEval?.metrics ?? prev?.baselineMetrics ?? null,
        learnedMetrics: bestMetrics ?? prev?.learnedMetrics ?? null,
      };

  writePersistedArtifact(artifact);
  pendingLabelsSinceTrain = 0;
  return getLearnerStatus();
}

/** Reset learned adapter weights back to pure v2 baseline while preserving ALL user feedback labels. */
export function resetMemoryLearner(): LearnerStatus {
  writePersistedArtifact(null);
  pendingLabelsSinceTrain = 0;
  return getLearnerStatus();
}

/** Return complete continual learning status & 2x2 diagonal metrics for UI dashboard / API. */
export function getLearnerStatus(): LearnerStatus {
  const { counts } = loadFeedbackDataset();
  const art = readPersistedArtifact();
  const toolRescueRate = counts.distinctTurns > 0
    ? Math.round((counts.rescueTurns / counts.distinctTurns) * 10000) / 10000
    : 0;

  const activeTier: LearnerTier = art?.promoted ? art.tier : 0;
  const nextTierThreshold = counts.labeledCount < TIER1_MIN_SAMPLES
    ? TIER1_MIN_SAMPLES
    : (counts.labeledCount < TIER2_MIN_SAMPLES ? TIER2_MIN_SAMPLES : TIER2_MIN_SAMPLES);

  return {
    tier: activeTier,
    activeModel: art?.promoted ? art.activeModel : 'baseline',
    alpha: art?.promoted ? Math.round(art.alpha * 1000) / 1000 : 0,
    gateThreshold: art?.promoted ? art.gateThreshold : 0.35,
    labeledCount: counts.labeledCount,
    posCount: counts.posCount,
    negCount: counts.negCount,
    outdatedCount: counts.outdatedCount,
    toolRescueCount: counts.toolRescueCount,
    totalExposures: counts.totalExposures,
    toolRescueRate,
    lastTrainedAt: art?.lastTrainedAt || 0,
    promoted: !!art?.promoted,
    rejectReason: art?.rejectReason || undefined,
    baselineMetrics: art?.baselineMetrics || null,
    learnedMetrics: art?.learnedMetrics || null,
    nextTierThreshold,
  };
}

export interface LearnerScoreResult {
  score: number;
  baseScore: number;
  calibrated: boolean;
  ucbBonus: number;
  activeModel: 'baseline' | 'linear_bayes' | 'residual_mlp';
  gateThreshold: number;
  passedGate: boolean;
}

/**
 * Hot-path (<0.05ms) candidate scoring combining v2 baseline + Layer 0/1/2 residual adapter.
 *   - Cold start / Tier 0: preserves v2 score with gentle bounded Layer 0 MemRL & prototype adjustment;
 *   - Tier 1 (`linear_bayes`): `sigmoid(logit(s_v2) + alpha * theta^T x)` + exact UCB `gamma * sqrt(x^T H^-1 x)`;
 *   - Tier 2 (`residual_mlp`): `sigmoid(logit(s_v2) + alpha * MLP(x))` + linear posterior UCB bonus.
 */
export function scoreCandidateWithLearner(baseScore: number, features: readonly number[]): LearnerScoreResult {
  const clampedBase = Math.max(0, Math.min(1, Number.isFinite(baseScore) ? baseScore : 0.5));
  const art = readPersistedArtifact();

  if (!art || !art.promoted || art.activeModel === 'baseline') {
    const utilityQ = features[14] || 0;
    const protoContrast = features[15] || 0;
    const layer0Nudge = 0.08 * utilityQ + 0.12 * protoContrast;
    const adjusted = Math.max(0.01, Math.min(0.99, clampedBase + layer0Nudge));
    return {
      score: adjusted,
      baseScore: clampedBase,
      calibrated: Math.abs(layer0Nudge) > 0.005,
      ucbBonus: 0,
      activeModel: 'baseline',
      gateThreshold: 0,
      passedGate: true,
    };
  }

  const z0 = logitClipped(clampedBase);
  let rawDelta = 0;
  if (art.activeModel === 'residual_mlp' && art.mlpWeights) {
    rawDelta = forwardMlpDelta(features, art.mlpWeights).delta;
  } else {
    for (let i = 0; i < FEATURE_DIM; i += 1) {
      rawDelta += (art.linearWeights[i] || 0) * (features[i] || 0);
    }
  }
  const z = z0 + art.alpha * rawDelta;
  const prob = sigmoid(z);
  const variance = art.hessianInv?.length === FEATURE_DIM * FEATURE_DIM
    ? quadForm(features, art.hessianInv, FEATURE_DIM)
    : 0;
  const ucbBonus = Math.min(0.25, UCB_GAMMA * Math.sqrt(variance));

  return {
    score: prob,
    baseScore: clampedBase,
    calibrated: true,
    ucbBonus,
    activeModel: art.activeModel,
    gateThreshold: art.gateThreshold,
    passedGate: prob >= art.gateThreshold,
  };
}

/** Schedule debounced background retraining every RETRAIN_DEBOUNCE_LABELS new labels. */
export function scheduleAutoRetrainIfDue(delta = 1): void {
  pendingLabelsSinceTrain += Math.max(0, delta);
  if (pendingLabelsSinceTrain < RETRAIN_DEBOUNCE_LABELS) return;
  if (autoTrainTimer) return;
  autoTrainTimer = setTimeout(() => {
    autoTrainTimer = null;
    try {
      trainMemoryLearner();
    } catch (err) {
      console.warn('[neural-ranker] 自动重训跳过：', errorMessage(err));
    }
  }, 400);
  autoTrainTimer.unref?.();
}

export function cancelAutoRetrain(): void {
  if (autoTrainTimer) {
    clearTimeout(autoTrainTimer);
    autoTrainTimer = null;
  }
}

// Wire Layer 0 feedback writes to debounced background retraining
setFeedbackLabeledListener((delta) => {
  if (delta > 0) scheduleAutoRetrainIfDue(delta);
});
