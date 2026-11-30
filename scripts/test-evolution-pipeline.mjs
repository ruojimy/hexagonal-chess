import assert from "node:assert/strict";
import {
  applyTuningTournamentResults,
  calibrateTuningArenaResult,
  chooseTuningArenaSearchMove,
  createEvolutionModel,
  createTuningArenaSchedule,
  createTuningArenaStartState,
  createTuningCandidateModel,
  createTuningWeightCandidate,
  getEvolutionTrainingConfig,
  isTuningRematchEligible,
  mergeTuningArenaResults,
  normalizeEvolutionModel
} from "../src/ai.js";
import { VARIANTS } from "../src/game.js";

const config = getEvolutionTrainingConfig();
assert.equal(config.arenaGames, 64);
assert.equal(config.minimumArenaGames, 64);
assert.equal(config.maximumArenaGames, 100);
assert.equal(config.pairedOpenings, true);
assert.equal(config.deterministicArena, true);
assert.equal(config.arenaEngine, "table-alpha-beta");

const schedule = createTuningArenaSchedule({ games: 65, openingSeedBase: 12345 });
assert.equal(schedule.length, 66);
for (let index = 0; index < schedule.length; index += 2) {
  assert.equal(schedule[index].openingSeed, schedule[index + 1].openingSeed);
  assert.equal(schedule[index].challengerSide, "red");
  assert.equal(schedule[index + 1].challengerSide, "green");
}
assert.equal(new Set(schedule.filter((_, index) => index % 2 === 0).map((item) => item.openingSeed)).size, 33);

const classicSignature = (seed) => {
  const state = createTuningArenaStartState(seed, VARIANTS.classic);
  return JSON.stringify({ turn: state.turn, pieces: state.pieces, moveLog: state.moveLog });
};
assert.equal(classicSignature(777), classicSignature(777));
assert.ok(new Set(Array.from({ length: 16 }, (_, index) => classicSignature(index + 1))).size > 1);

const darkSignature = (seed) => {
  const state = createTuningArenaStartState(seed, VARIANTS.darkReveal);
  return JSON.stringify(state.pieces.map((piece) => [piece.id, piece.type, piece.hidden, piece.royalRole]));
};
assert.equal(darkSignature(991), darkSignature(991));
assert.ok(new Set(Array.from({ length: 8 }, (_, index) => darkSignature(index + 1))).size > 1);

const base = createEvolutionModel();
const [changedKey] = Object.keys(base.weights);
const candidateWeights = {
  ...base.weights,
  [changedKey]: base.weights[changedKey] * 1.05
};
const privateCandidate = createTuningCandidateModel(candidateWeights);
assert.equal(privateCandidate.weights[changedKey], privateCandidate.champion.weights[changedKey]);
assert.notEqual(privateCandidate.champion.weights[changedKey], base.champion.weights[changedKey]);

const calibrated = calibrateTuningArenaResult(
  fakeArenaResult({ score: 0.70, redScore: 0.73, greenScore: 0.67 }),
  fakeArenaResult({ score: 0.60, redScore: 0.65, greenScore: 0.55 })
);
assert.equal(calibrated.accepted, true);
assert.ok(Math.abs(calibrated.calibration.relativeScore - 0.6) < 1e-12);
assert.ok(Math.abs(calibrated.calibration.relativeRedScore - 0.58) < 1e-12);
assert.ok(Math.abs(calibrated.calibration.relativeGreenScore - 0.62) < 1e-12);

const exploratoryCandidate = createTuningWeightCandidate(base.weights, {
  generation: 99999,
  mutationProfile: {
    phase: "explore",
    campaignRound: 1,
    stepScale: 0.60,
    minimumKeys: 7,
    maximumKeys: 10
  },
  random: () => 0.91
});
assert.equal(exploratoryCandidate.changed.length, 10);

const migratedInput = structuredClone(base);
migratedInput.version = 21;
migratedInput.tuning.version = 16;
migratedInput.tuning.games = 10;
migratedInput.tuning.redWins = 3;
migratedInput.tuning.greenWins = 4;
delete migratedInput.tuning.draws;
delete migratedInput.tuning.adjudicatedGames;
delete migratedInput.tuning.totalPlies;
delete migratedInput.tuning.totalSearchNodes;
const migrated = normalizeEvolutionModel(migratedInput);
assert.equal(migrated.version, 24);
assert.equal(migrated.tuning.version, 19);
assert.equal(migrated.weights.linearLeafBlend, 0);
assert.equal(migrated.champion.weights.linearLeafBlend, 0);
assert.equal(migrated.tuning.games, 10);
assert.equal(migrated.tuning.draws, 3);

const strongerWeights = {
  ...base.weights,
  [changedKey]: base.weights[changedKey] * 1.08
};
const alternateWeights = {
  ...base.weights,
  [changedKey]: base.weights[changedKey] * 0.95
};
const applied = applyTuningTournamentResults(base, [
  fakeArenaResult({
    candidateId: 0,
    candidateWeights: strongerWeights,
    score: 0.65,
    redScore: 0.7,
    greenScore: 0.6,
    redWins: 34,
    greenWins: 26
  }),
  fakeArenaResult({
    candidateId: 1,
    candidateWeights: alternateWeights,
    score: 0.66,
    redScore: 0.73,
    greenScore: 0.59,
    redWins: 35,
    greenWins: 25
  })
], { expected: 2 });
assert.equal(applied.result.candidateId, 0);
assert.equal(applied.result.accepted, true);
assert.equal(applied.model.champion.generation, 1);
assert.equal(applied.model.tuning.accepted, 1);
assert.equal(applied.model.tuning.rejected, 1);
assert.equal(applied.model.tuning.rounds, 2);
assert.equal(applied.model.tuning.games, 128);
assert.equal(applied.model.weights[changedKey], applied.model.champion.weights[changedKey]);

const undersized = applyTuningTournamentResults(createEvolutionModel(), [
  fakeArenaResult({
    games: 8,
    redGames: 4,
    greenGames: 4,
    score: 1,
    redScore: 1,
    greenScore: 1,
    candidateWeights: strongerWeights
  })
]);
assert.equal(undersized.result.accepted, false);
assert.equal(undersized.model.champion.generation, 0);

const arenaState = createTuningArenaStartState(42, VARIANTS.classic);
const arenaMove = chooseTuningArenaSearchMove(arenaState, createTuningCandidateModel(base.weights));
assert.ok(arenaMove);
assert.equal(arenaMove.engine?.type, "table-alpha-beta");

// v28 borderline rematch: merge a 64-game arena with a 32-game rematch.
const merged = mergeTuningArenaResults(
  fakeArenaResult(),
  fakeArenaResult({
    games: 32,
    points: 17,
    redGames: 16,
    greenGames: 16,
    redPoints: 9,
    greenPoints: 8,
    score: 17 / 32,
    redScore: 9 / 16,
    greenScore: 8 / 16,
    openingSeedBase: 999
  })
);
assert.equal(merged.games, 96);
assert.equal(merged.points, 57);
assert.ok(Math.abs(merged.score - 57 / 96) < 1e-12);
assert.equal(merged.redGames, 48);
assert.equal(merged.greenGames, 48);
assert.ok(Math.abs(merged.redScore - 29 / 48) < 1e-12);
assert.ok(Math.abs(merged.greenScore - 28 / 48) < 1e-12);
assert.equal(merged.rematch.games, 32);
assert.equal(merged.rematch.openingSeedBase, 999);
assert.ok(merged.games <= config.maximumArenaGames);

// A merged 96-game result stays fully promotion-capable once calibrated.
const mergedCalibrated = calibrateTuningArenaResult(
  merged,
  fakeArenaResult({ games: 96, redGames: 48, greenGames: 48, score: 0.5, redScore: 0.5, greenScore: 0.5 })
);
assert.equal(mergedCalibrated.accepted, true);
const promotedAfterRematch = applyTuningTournamentResults(createEvolutionModel(), [mergedCalibrated], { expected: 1 });
assert.equal(promotedAfterRematch.result.accepted, true);
assert.equal(promotedAfterRematch.model.champion.generation, 1);

// v28 rematch eligibility: only calibrated near-misses qualify.
const nearMiss = calibrateTuningArenaResult(
  fakeArenaResult({ score: 0.64, redScore: 0.66, greenScore: 0.62 }),
  fakeArenaResult({ score: 0.56, redScore: 0.58, greenScore: 0.56 })
);
assert.equal(nearMiss.accepted, false);
assert.ok(Math.abs(nearMiss.calibration.relativeGreenScore - 0.56) < 1e-12);
assert.equal(isTuningRematchEligible(nearMiss), true);

const clearMiss = calibrateTuningArenaResult(
  fakeArenaResult({ score: 0.6, redScore: 0.62, greenScore: 0.58 }),
  fakeArenaResult({ score: 0.56, redScore: 0.58, greenScore: 0.56 })
);
assert.equal(isTuningRematchEligible(clearMiss), false);
assert.equal(isTuningRematchEligible(calibrated), false);
assert.equal(isTuningRematchEligible(fakeArenaResult()), false);

console.log("evolution pipeline invariants: ok");

function fakeArenaResult(overrides = {}) {
  return {
    games: 64,
    points: 40,
    wins: 38,
    draws: 4,
    losses: 22,
    score: 0.625,
    redScore: 0.625,
    greenScore: 0.625,
    redPoints: 20,
    greenPoints: 20,
    redGames: 32,
    greenGames: 32,
    redWins: 32,
    greenWins: 28,
    pairedOpenings: true,
    deterministicArena: true,
    arenaEngine: "table-alpha-beta",
    adjudicatedGames: 3,
    totalPlies: 3200,
    averagePlies: 50,
    searchNodes: 64000,
    searchMoves: 3000,
    averageSearchDepth: 2,
    maximumSearchDepth: 2,
    elapsedMs: 1000,
    nodesPerSecond: 64000,
    scoreInterval: { low: 0.5, high: 0.73 },
    accepted: true,
    baseGeneration: 0,
    changed: [changedKey],
    candidateWeights,
    ...overrides
  };
}
