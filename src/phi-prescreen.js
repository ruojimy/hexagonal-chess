import {
  LINEAR_LEAF_FEATURE_COUNT,
  linearLeafWeightVector
} from "./linearLeafFeatures.js?v=20260828-evolution-v24";

export const PHI_PRESCREEN_MIN_ROWS = 2048;
export const PHI_PRESCREEN_MAX_ROWS = 16384;
export const PHI_PRESCREEN_POOL_SIZE = 64;
export const PHI_PRESCREEN_SCORE_SCALE = 1200;

export function buildPhiReplayMatrix(samples = [], options = {}) {
  const maxRows = clampInteger(options.maxRows, 1, PHI_PRESCREEN_MAX_ROWS, PHI_PRESCREEN_MAX_ROWS);
  const valid = samples.filter(isValidReplaySample);
  const selected = selectEvenly(valid, maxRows);
  const phi = new Float32Array(selected.length * LINEAR_LEAF_FEATURE_COUNT);
  const targets = new Float32Array(selected.length);
  const perspectives = new Int8Array(selected.length);

  selected.forEach((sample, row) => {
    phi.set(sample.features, row * LINEAR_LEAF_FEATURE_COUNT);
    targets[row] = clampNumber(Number(sample.target), -1, 1, 0);
    perspectives[row] = sample.perspective === "green" ? -1 : 1;
  });

  return {
    phi,
    targets,
    perspectives,
    rows: selected.length,
    features: LINEAR_LEAF_FEATURE_COUNT
  };
}

export function buildCandidateWeightMatrix(candidates = [], championWeights = null) {
  const includeChampion = Boolean(championWeights);
  const total = candidates.length + (includeChampion ? 1 : 0);
  const matrix = new Float32Array(total * LINEAR_LEAF_FEATURE_COUNT);
  candidates.forEach((candidate, index) => {
    matrix.set(linearLeafWeightVector(candidate.weights ?? candidate), index * LINEAR_LEAF_FEATURE_COUNT);
  });
  if (includeChampion) {
    matrix.set(linearLeafWeightVector(championWeights), candidates.length * LINEAR_LEAF_FEATURE_COUNT);
  }
  return {
    weights: matrix,
    candidates: total,
    championIndex: includeChampion ? candidates.length : null,
    features: LINEAR_LEAF_FEATURE_COUNT
  };
}

export function rankPhiWtCandidates(scores, replay, candidateCount, options = {}) {
  if (!(scores instanceof Float32Array) || scores.length !== replay.rows * candidateCount) {
    throw new Error("Phi-WT score matrix dimensions do not match replay rows and candidates");
  }
  const scale = Math.max(1, Number(options.scoreScale) || PHI_PRESCREEN_SCORE_SCALE);
  const championIndex = Number.isInteger(options.championIndex) ? options.championIndex : null;
  const metrics = Array.from({ length: candidateCount }, (_, candidateIndex) =>
    scoreCandidate(scores, replay, candidateCount, candidateIndex, scale)
  );
  const baselineLoss = championIndex === null ? null : metrics[championIndex]?.loss ?? null;
  const ranked = metrics
    .filter((metric) => metric.candidateIndex !== championIndex)
    .map((metric) => ({
      ...metric,
      improvementVsChampion: baselineLoss === null ? null : baselineLoss - metric.loss
    }))
    .sort((left, right) => left.loss - right.loss || right.outcomeAccuracy - left.outcomeAccuracy || left.candidateIndex - right.candidateIndex)
    .map((metric, rank) => ({ ...metric, rank: rank + 1 }));
  return {
    ranked,
    baseline: championIndex === null ? null : metrics[championIndex],
    scoreScale: scale,
    rows: replay.rows,
    candidates: candidateCount
  };
}

function scoreCandidate(scores, replay, candidateCount, candidateIndex, scale) {
  let totalLoss = 0;
  let redLoss = 0;
  let greenLoss = 0;
  let evenLoss = 0;
  let oddLoss = 0;
  let redRows = 0;
  let greenRows = 0;
  let evenRows = 0;
  let oddRows = 0;
  let decisive = 0;
  let correct = 0;
  let predictionSum = 0;

  for (let row = 0; row < replay.rows; row += 1) {
    const raw = scores[row * candidateCount + candidateIndex];
    const prediction = Math.tanh(raw / scale);
    const target = replay.targets[row];
    const error = prediction - target;
    const squared = error * error;
    totalLoss += squared;
    predictionSum += prediction;
    if (replay.perspectives[row] > 0) {
      redLoss += squared;
      redRows += 1;
    } else {
      greenLoss += squared;
      greenRows += 1;
    }
    if (row % 2 === 0) {
      evenLoss += squared;
      evenRows += 1;
    } else {
      oddLoss += squared;
      oddRows += 1;
    }
    if (Math.abs(target) > 0.5) {
      decisive += 1;
      if (Math.sign(prediction) === Math.sign(target)) correct += 1;
    }
  }

  const meanLoss = divide(totalLoss, replay.rows);
  const redMse = divide(redLoss, redRows, meanLoss);
  const greenMse = divide(greenLoss, greenRows, meanLoss);
  const evenMse = divide(evenLoss, evenRows, meanLoss);
  const oddMse = divide(oddLoss, oddRows, meanLoss);
  return {
    candidateIndex,
    loss: meanLoss * 0.5 + Math.max(redMse, greenMse) * 0.25 + Math.max(evenMse, oddMse) * 0.25,
    meanLoss,
    redMse,
    greenMse,
    foldWorstMse: Math.max(evenMse, oddMse),
    outcomeAccuracy: divide(correct, decisive),
    predictionMean: divide(predictionSum, replay.rows)
  };
}

function isValidReplaySample(sample) {
  return Boolean(
    sample &&
    (sample.perspective === "red" || sample.perspective === "green") &&
    Number.isFinite(Number(sample.target)) &&
    Array.isArray(sample.features) &&
    sample.features.length === LINEAR_LEAF_FEATURE_COUNT &&
    sample.features.every((value) => Number.isFinite(Number(value)))
  );
}

function selectEvenly(values, limit) {
  if (values.length <= limit) return values;
  const selected = [];
  const stride = values.length / limit;
  for (let index = 0; index < limit; index += 1) {
    selected.push(values[Math.min(values.length - 1, Math.floor((index + 0.5) * stride))]);
  }
  return selected;
}

function divide(value, count, fallback = 0) {
  return count ? value / count : fallback;
}

function clampNumber(value, min, max, fallback) {
  if (!Number.isFinite(value)) return fallback;
  return Math.max(min, Math.min(max, value));
}

function clampInteger(value, min, max, fallback) {
  const numeric = Math.trunc(Number(value));
  return Math.max(min, Math.min(max, Number.isFinite(numeric) ? numeric : fallback));
}
