import { parentPort, threadId } from "node:worker_threads";
import { fileURLToPath } from "node:url";
import {
  createEvolutionTrainer,
  runEvolutionTrainingChunk,
  runParameterTuningChunk
} from "./ai.js?v=20260828-evolution-v24";
import { loadNnueLeafModel } from "./nnueLeafNet.js";

loadNnueLeafModel(fileURLToPath(new URL("..", import.meta.url))).catch((error) =>
  console.warn(`[nnue-leaf] model not loaded in job worker ${threadId}: ${error.message}`)
);

let trainer = null;

parentPort.on("message", (message) => {
  if (message?.cmd === "ping") {
    parentPort.postMessage({ type: "pong", id: message.id ?? null, threadId });
    return;
  }
  if (message?.cmd !== "run" && message?.cmd !== "baseline") return;

  const startedAt = Date.now();
  try {
    const random = createSeededRandom(message.seed);
    if (!trainer || trainer.variant !== message.variant) {
      trainer = createEvolutionTrainer(null, { variant: message.variant, random });
    }
    const before = snapshotModel(message.model);
    const training = message.cmd === "baseline"
      ? { model: message.model, trainer }
      : runEvolutionTrainingChunk(message.model, trainer, {
        steps: message.steps,
        variant: message.variant,
        random
      });
    trainer = training.trainer;
    const tuning = runParameterTuningChunk(training.model, {
      games: message.tuningGames,
      minimumArenaGames: message.minimumArenaGames,
      warmupSteps: message.tuningWarmupSteps,
      maxPlies: message.tuningMaxPlies,
      variant: message.variant,
      tournamentId: message.tournamentId,
      candidateId: message.candidateId,
      seed: message.seed,
      openingSeedBase: message.openingSeedBase,
      candidateWeights: message.candidateWeights,
      candidateChanged: message.candidateChanged,
      mutationProfile: message.mutationProfile,
      searchStateMode: message.searchStateMode,
      collectLeafReplay: message.collectLeafReplay !== false,
      onProgress(progress) {
        parentPort.postMessage({
          type: "progress",
          id: message.id,
          candidateId: message.candidateId,
          progress
        });
      }
    });
    parentPort.postMessage({
      type: "result",
      id: message.id,
      ok: true,
      threadId,
      candidateId: message.candidateId,
      baseline: message.cmd === "baseline",
      delta: diffModel(before, training.model),
      tuning: tuning.result,
      elapsedMs: Date.now() - startedAt
    });
  } catch (error) {
    parentPort.postMessage({
      type: "result",
      id: message.id,
      ok: false,
      threadId,
      candidateId: message.candidateId,
      error: error?.stack ?? error?.message ?? String(error),
      elapsedMs: Date.now() - startedAt
    });
  }
});

function snapshotModel(model) {
  return {
    games: Number(model?.games) || 0,
    plies: Number(model?.plies) || 0,
    trainingStats: snapshotTrainingStats(model?.trainingStats),
    states: snapshotTable(model?.states),
    moves: snapshotTable(model?.moves)
  };
}

function snapshotTrainingStats(stats = {}) {
  return {
    samples: Number(stats?.samples) || 0,
    bootstrapSamples: Number(stats?.bootstrapSamples) || 0,
    terminalSamples: Number(stats?.terminalSamples) || 0,
    qualitySum: Number(stats?.qualitySum) || 0
  };
}

function snapshotTable(table = {}) {
  const snapshot = {};
  for (const [key, entry] of Object.entries(table)) {
    snapshot[key] = {
      n: Number(entry?.n) || 0,
      w: Number(entry?.w) || 0,
      q: Number(entry?.q) || 0,
      hiN: Number(entry?.hiN) || 0,
      hiW: Number(entry?.hiW) || 0
    };
  }
  return snapshot;
}

function diffModel(before, after) {
  return {
    games: (Number(after?.games) || 0) - before.games,
    plies: (Number(after?.plies) || 0) - before.plies,
    trainingStats: diffTrainingStats(before.trainingStats, after?.trainingStats),
    states: diffTable(before.states, after?.states),
    moves: diffTable(before.moves, after?.moves)
  };
}

function diffTrainingStats(before, after = {}) {
  return {
    samples: (Number(after?.samples) || 0) - before.samples,
    bootstrapSamples: (Number(after?.bootstrapSamples) || 0) - before.bootstrapSamples,
    terminalSamples: (Number(after?.terminalSamples) || 0) - before.terminalSamples,
    qualitySum: (Number(after?.qualitySum) || 0) - before.qualitySum
  };
}

function diffTable(before, after = {}) {
  const delta = {};
  for (const [key, entry] of Object.entries(after ?? {})) {
    const old = before[key] ?? { n: 0, w: 0, q: 0, hiN: 0, hiW: 0 };
    const n = (Number(entry?.n) || 0) - (Number(old.n) || 0);
    const w = (Number(entry?.w) || 0) - (Number(old.w) || 0);
    const q = (Number(entry?.q) || 0) - (Number(old.q) || 0);
    const hiN = (Number(entry?.hiN) || 0) - (Number(old.hiN) || 0);
    const hiW = (Number(entry?.hiW) || 0) - (Number(old.hiW) || 0);
    if (n || w || q || hiN || hiW) delta[key] = { n, w, q, hiN, hiW };
  }
  return delta;
}

function createSeededRandom(seed) {
  let state = (Number(seed) || 0) >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 0x100000000;
  };
}
