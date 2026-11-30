import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import {
  applyMoveToState,
  cloneState,
  createInitialState,
  getLegalMoves,
  promotePawn
} from "../src/game.js?v=20260828-evolution-v24";
import {
  LINEAR_LEAF_FEATURE_COUNT,
  extractLinearLeafFeatures,
  linearLeafWeightVector,
  scoreLinearLeafCpu
} from "../src/linearLeafFeatures.js?v=20260828-evolution-v24";
import {
  PhiWtClient,
  maxAbsoluteDifference,
  scorePhiWtCpu
} from "../src/gpu-phi-client.js";

const root = fileURLToPath(new URL("..", import.meta.url));
const states = collectStates(64);
for (const state of states.slice(0, 16)) {
  const red = extractLinearLeafFeatures(state, "red");
  const green = extractLinearLeafFeatures(state, "green");
  for (let index = 0; index < red.length; index += 1) {
    assert.ok(Math.abs(red[index] + green[index]) <= 1e-6, `feature ${index} is not perspective antisymmetric`);
  }
  const referenceWeights = linearLeafWeightVector({});
  assert.ok(
    Math.abs(scoreLinearLeafCpu(red, referenceWeights) + scoreLinearLeafCpu(green, referenceWeights)) <= 1e-4,
    "linear leaf score is not perspective antisymmetric"
  );
}

const rows = Math.max(1024, Math.min(65536, Number.parseInt(process.env.PHI_WT_ROWS ?? "8192", 10) || 8192));
const features = LINEAR_LEAF_FEATURE_COUNT;
const candidates = Math.max(2, Math.min(128, Number.parseInt(process.env.PHI_WT_CANDIDATES ?? "24", 10) || 24));
const phi = new Float32Array(rows * features);
for (let row = 0; row < rows; row += 1) {
  const vector = extractLinearLeafFeatures(states[row % states.length], row % 2 === 0 ? "red" : "green");
  phi.set(vector, row * features);
}
const base = linearLeafWeightVector({});
const weights = new Float32Array(candidates * features);
for (let candidate = 0; candidate < candidates; candidate += 1) {
  for (let feature = 0; feature < features; feature += 1) {
    const variation = 1 + Math.sin((candidate + 1) * (feature + 3) * 0.173) * 0.08;
    weights[candidate * features + feature] = base[feature] * variation;
  }
}

const cpuStarted = performance.now();
const cpu = scorePhiWtCpu(phi, weights, rows, features, candidates);
const cpuMs = performance.now() - cpuStarted;
const client = new PhiWtClient({ root, device: "cuda" });
try {
  const hello = await client.start();
  assert.equal(hello.cuda, true, "Phi-WT service did not start on CUDA");
  await client.score(phi.subarray(0, Math.min(rows, 256) * features), weights, Math.min(rows, 256), features, candidates);
  const result = await client.score(phi, weights, rows, features, candidates);
  const maxAbsError = maxAbsoluteDifference(cpu, result.scores);
  const maxMagnitude = cpu.reduce((maximum, value) => Math.max(maximum, Math.abs(value)), 0);
  const tolerance = Math.max(0.002, maxMagnitude * 2e-6);
  assert.ok(maxAbsError <= tolerance, `CUDA score error ${maxAbsError} > ${tolerance}`);
  console.log(JSON.stringify({
    ok: true,
    device: hello.deviceName,
    torch: hello.torch,
    shape: { rows, features, candidates },
    maxAbsError,
    tolerance,
    cpuMs: Number(cpuMs.toFixed(3)),
    kernelMs: Number(result.kernelMs.toFixed(3)),
    serviceMs: Number(result.serviceMs.toFixed(3)),
    roundTripMs: Number(result.roundTripMs.toFixed(3)),
    scoresPerSecond: Math.round(rows * candidates * 1000 / result.roundTripMs)
  }, null, 2));
} finally {
  await client.close();
}

function collectStates(limit) {
  const result = [];
  let state = createInitialState();
  for (let ply = 0; ply < limit; ply += 1) {
    result.push(cloneState(state));
    const candidates = state.pieces
      .filter((piece) => piece.side === state.turn)
      .flatMap((piece) => getLegalMoves(piece, state).map((move) => ({ piece, move })));
    if (!candidates.length) break;
    const candidate = candidates[(ply * 17 + 5) % candidates.length];
    state = applyMoveToState(state, candidate.piece, candidate.move, { search: true, skipStatus: true });
    if (state.pendingPromotion) {
      state = promotePawn(state, { side: candidate.piece.side, type: "queen" }, { search: true, skipStatus: true });
    }
    if (state.winner) break;
  }
  return result;
}
