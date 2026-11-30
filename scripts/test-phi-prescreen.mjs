import assert from "node:assert/strict";
import {
  createEvolutionModel,
  createTuningWeightCandidate
} from "../src/ai.js?v=20260828-evolution-v24";
import { createInitialState } from "../src/game.js?v=20260828-evolution-v24";
import { scorePhiWtCpu } from "../src/gpu-phi-client.js";
import {
  buildCandidateWeightMatrix,
  buildPhiReplayMatrix,
  rankPhiWtCandidates
} from "../src/phi-prescreen.js";
import { chooseTableEngineMove } from "../src/tableEngine.js?v=20260828-evolution-v24";

const state = createInitialState();
const before = JSON.stringify(state);
const samples = [];
const move = chooseTableEngineMove(state, {
  maxDepth: 2,
  nodeBudget: 2500,
  timeMs: 5000,
  qDepth: 0,
  qBranchLimit: 4,
  rootSearchLimit: 8,
  searchBranchLimit: 6,
  leafSampleStride: 4,
  leafSampleLimit: 4,
  leafSampleSink: (sample) => samples.push(sample),
  transpositionNamespace: null
});

assert.ok(move, "table engine should return a move while sampling leaves");
assert.equal(JSON.stringify(state), before, "leaf sampling must not mutate the root state");
assert.ok(samples.length > 0, "real table search should emit sampled evaluated leaves");
assert.equal(samples.length, move.engine.leafSamplesStored);
assert.ok(samples.every((sample) => sample.features.length === 32));
assert.ok(samples.every((sample) => sample.perspective === "red" || sample.perspective === "green"));

const replaySamples = Array.from({ length: 128 }, (_, index) => {
  const sample = samples[index % samples.length];
  return {
    features: Array.from(sample.features),
    target: index % 3 === 0 ? -1 : index % 3 === 1 ? 0 : 1,
    perspective: index % 2 === 0 ? "red" : "green"
  };
});
const replay = buildPhiReplayMatrix(replaySamples, { maxRows: 96 });
assert.equal(replay.rows, 96);
assert.equal(replay.phi.length, 96 * 32);

const model = createEvolutionModel();
const pool = Array.from({ length: 8 }, (_, index) => createTuningWeightCandidate(model.weights, {
  generation: 0,
  random: seededRandom(index + 1)
}));
const matrix = buildCandidateWeightMatrix(pool, model.weights);
assert.equal(matrix.candidates, 9);
assert.equal(matrix.championIndex, 8);
const scores = scorePhiWtCpu(replay.phi, matrix.weights, replay.rows, replay.features, matrix.candidates);
const ranking = rankPhiWtCandidates(scores, replay, matrix.candidates, {
  championIndex: matrix.championIndex
});
assert.equal(ranking.ranked.length, pool.length);
assert.ok(Number.isFinite(ranking.baseline.loss));
assert.deepEqual(
  [...ranking.ranked].sort((a, b) => a.rank - b.rank).map((item) => item.rank),
  Array.from({ length: pool.length }, (_, index) => index + 1)
);
assert.ok(ranking.ranked.every((item) => Number.isFinite(item.loss)));

console.log(JSON.stringify({
  ok: true,
  sampledLeaves: samples.length,
  replayRows: replay.rows,
  candidates: matrix.candidates,
  bestLoss: ranking.ranked[0].loss,
  baselineLoss: ranking.baseline.loss
}, null, 2));

function seededRandom(seed) {
  let value = seed >>> 0;
  return () => {
    value = (value + 0x6d2b79f5) >>> 0;
    let result = value;
    result = Math.imul(result ^ (result >>> 15), result | 1);
    result ^= result + Math.imul(result ^ (result >>> 7), result | 61);
    return ((result ^ (result >>> 14)) >>> 0) / 0x100000000;
  };
}
