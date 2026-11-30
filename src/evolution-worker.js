import {
  createEvolutionTrainer,
  runParameterTuningChunk,
  runEvolutionTrainingChunk
} from "./ai.js?v=20260828-evolution-v24";

let trainer = null;

self.onmessage = (event) => {
  const message = event.data;
  if (message?.cmd === "reset") {
    trainer = createEvolutionTrainer();
    self.postMessage({ id: message.id, ok: true });
    return;
  }

  if (!["train", "tune", "train-tune"].includes(message?.cmd)) return;

  try {
    const random = createSeededRandom(message.seed);
    const before = snapshotModel(message.model);
    let model = message.model;
    let tuning = null;
    if (message.cmd === "train" || message.cmd === "train-tune") {
      if (!trainer || trainer.variant !== message.variant) {
        trainer = createEvolutionTrainer(null, { variant: message.variant, random });
      }
      const result = runEvolutionTrainingChunk(model, trainer, {
        steps: message.steps,
        variant: message.variant,
        random
      });
      trainer = result.trainer;
      model = result.model;
    }
    if (message.cmd === "tune" || message.cmd === "train-tune") {
      const result = runParameterTuningChunk(model, {
        games: message.tuningGames,
        warmupSteps: message.tuningWarmupSteps,
        maxPlies: message.tuningMaxPlies,
        variant: message.variant,
        tournamentId: message.tournamentId,
        candidateId: message.candidateId,
        seed: message.seed,
        onProgress(progress) {
          self.postMessage({
            type: "progress",
            id: message.id,
            candidateId: message.candidateId,
            progress
          });
        }
      });
      model = result.model;
      tuning = result.result;
    }
    self.postMessage({
      type: "result",
      id: message.id,
      ok: true,
      delta: diffModel(before, model),
      tuning
    });
  } catch (error) {
    self.postMessage({
      type: "result",
      id: message.id,
      ok: false,
      error: error?.message ?? String(error)
    });
  }
};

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
  for (const [key, entry] of Object.entries(after)) {
    const old = before[key] ?? { n: 0, w: 0, q: 0, hiN: 0, hiW: 0 };
    const nextN = (Number(entry?.n) || 0) - (Number(old.n) || 0);
    const nextW = (Number(entry?.w) || 0) - (Number(old.w) || 0);
    const nextQ = (Number(entry?.q) || 0) - (Number(old.q) || 0);
    const nextHiN = (Number(entry?.hiN) || 0) - (Number(old.hiN) || 0);
    const nextHiW = (Number(entry?.hiW) || 0) - (Number(old.hiW) || 0);
    if (nextN || nextW || nextQ || nextHiN || nextHiW) {
      delta[key] = { n: nextN, w: nextW, q: nextQ, hiN: nextHiN, hiW: nextHiW };
    }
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

