import { appendFile, mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { Worker, parentPort, workerData } from "node:worker_threads";
import {
  applyTuningTournamentResults,
  calibrateTuningArenaResult,
  createTuningArenaStartState,
  createTuningWeightCandidate,
  createEvolutionModel,
  getEvolutionSummary,
  getEvolutionTrainingConfig,
  isTuningRematchEligible,
  mergeTuningArenaResults,
  normalizeEvolutionModel
} from "./ai.js?v=20260828-evolution-v24";
import { VARIANTS } from "./game.js?v=20260828-evolution-v24";
import { LINEAR_LEAF_FEATURE_COUNT } from "./linearLeafFeatures.js?v=20260828-evolution-v24";
import { PhiWtClient, maxAbsoluteDifference, scorePhiWtCpu } from "./gpu-phi-client.js";
import {
  PHI_PRESCREEN_MAX_ROWS,
  PHI_PRESCREEN_MIN_ROWS,
  PHI_PRESCREEN_POOL_SIZE,
  buildCandidateWeightMatrix,
  buildPhiReplayMatrix,
  rankPhiWtCandidates
} from "./phi-prescreen.js";
import { chooseTableEngineMove } from "./tableEngine.js?v=20260828-evolution-v24";
import { loadNnueLeafModel } from "./nnueLeafNet.js";

const root = workerData?.root ?? process.cwd();
const liveModelPath = join(root, "alphazero", "live_evolution_model.json");
const darkRevealLiveModelPath = join(root, "alphazero", "live_evolution_model_dark_reveal.json");
const trainingConfig = getEvolutionTrainingConfig();
const leafReplay = [];
const MAX_LEAF_REPLAY_CAPACITY = PHI_PRESCREEN_MAX_ROWS;
const leafReplayDumpPath = join(root, "alphazero", "leaf_replay_dump.jsonl");
let leafReplayDumpChain = Promise.resolve();
let phiTrainingClient = null;
let modelLoadPromise = null;

loadNnueLeafModel(root).catch((error) =>
  console.warn(`[nnue-leaf] model not loaded in evolution worker: ${error.message}`)
);

const runtime = {
  training: false,
  active: false,
  timer: null,
  model: createEvolutionModel(),
  modelLoaded: false,
  dirty: false,
  workers: [],
  baselineSlot: null,
  desiredWorkerCount: 1,
  variant: VARIANTS.classic,
  steps: 3,
  tuningGames: trainingConfig.arenaGames,
  tuningWarmupSteps: 8,
  tuningMaxPlies: 72,
  rematchGames: 32,
  mutationCampaign: null,
  batches: 0,
  completedJobs: 0,
  failedJobs: 0,
  errors: 0,
  lastError: "",
  lastRound: null,
  roundProgress: null,
  pendingStart: null,
  cancelRequested: false,
  nextJobId: 1,
  lastProgressPostAt: 0,
  updatedAt: null,
  computeBackend: {
    requested: "auto",
    state: "not-probed",
    trainingRoute: "cpu-alpha-beta",
    searchState: {
      default: "clone",
      makeUnmakeAvailable: true,
      makeUnmakeEnabled: false,
      gate: "shadow-equivalent-throughput-rejected"
    },
    gpuLeafBatch: {
      available: false,
      verified: false,
      eligible: false,
      active: false,
      integration: "outcome-replay-prescreen",
      reason: "backend-not-probed"
    }
  },
  computeProbePromise: null,
  lastPrescreen: null
};

parentPort.on("message", (message) => {
  if (message?.cmd === "start") {
    void start(message).then(() => {
      parentPort.postMessage({ type: "status", requestId: message.id ?? null, status: status(Boolean(message.includeModel)) });
    }, (error) => publishCommandFailure(message, error));
    return;
  }
  if (message?.cmd === "stop") {
    stop();
    parentPort.postMessage({ type: "status", requestId: message.id ?? null, status: status(Boolean(message.includeModel)) });
    return;
  }
  if (message?.cmd === "status") {
    void ensureModelLoaded().then(() => {
      parentPort.postMessage({ type: "status", requestId: message.id ?? null, status: status(Boolean(message.includeModel)) });
    }, (error) => publishCommandFailure(message, error));
    return;
  }
  if (message?.cmd === "probe") {
    void probeComputeBackend().then(() => {
      parentPort.postMessage({ type: "status", requestId: message.id ?? null, status: status(Boolean(message.includeModel)) });
    });
  }
});

async function start(message = {}) {
  await ensureModelLoaded();
  if (runtime.active) {
    runtime.pendingStart = {
      ...message,
      model: message.variant === runtime.variant ? undefined : message.model
    };
    runtime.training = true;
    runtime.updatedAt = new Date().toISOString();
    return;
  }
  applyStartConfiguration(message);
}

function publishCommandFailure(message, error) {
  runtime.errors += 1;
  runtime.lastError = error?.message ?? String(error);
  runtime.updatedAt = new Date().toISOString();
  parentPort.postMessage({ type: "status", requestId: message?.id ?? null, status: status(Boolean(message?.includeModel)) });
}

async function ensureModelLoaded() {
  if (runtime.modelLoaded) return runtime.model;
  if (modelLoadPromise) return modelLoadPromise;
  const target = runtime.variant === VARIANTS.darkReveal ? darkRevealLiveModelPath : liveModelPath;
  modelLoadPromise = (async () => {
    try {
      runtime.model = normalizeEvolutionModel(JSON.parse(await readFile(target, "utf8")));
    } catch (error) {
      if (error?.code !== "ENOENT") throw error;
      runtime.model = createEvolutionModel();
    } finally {
      runtime.modelLoaded = true;
      modelLoadPromise = null;
    }
    return runtime.model;
  })();
  return modelLoadPromise;
}

function applyStartConfiguration(message = {}) {
  const previousVariant = runtime.variant;
  runtime.desiredWorkerCount = clampInteger(message.parallelGames, 1, 24, 1);
  runtime.variant = message.variant === VARIANTS.darkReveal ? VARIANTS.darkReveal : VARIANTS.classic;
  runtime.steps = clampInteger(message.steps, 1, 12, 3);
  runtime.tuningGames = normalizeArenaGames(message.tuningGames);
  runtime.tuningWarmupSteps = clampInteger(message.tuningWarmupSteps, 0, 36, 8);
  runtime.tuningMaxPlies = clampInteger(message.tuningMaxPlies, 24, 180, 72);
  runtime.rematchGames = normalizeRematchGames(message.rematchGames);
  runtime.mutationCampaign = normalizeMutationCampaign(message.mutationCampaign);
  runtime.computeBackend.requested = message.computeBackend === "cpu" ? "cpu" : "auto";
  if (!runtime.active && message.model && typeof message.model === "object") {
    const incoming = normalizeEvolutionModel(message.model);
    if (!runtime.modelLoaded || previousVariant !== runtime.variant || isModelAtLeastAsNew(incoming, runtime.model)) {
      runtime.model = incoming;
    }
  } else if (!runtime.active && previousVariant !== runtime.variant) {
    runtime.model = createEvolutionModel();
  }
  runtime.modelLoaded = true;
  if (!runtime.active) resizeWorkerPool(runtime.desiredWorkerCount);
  runtime.training = true;
  runtime.cancelRequested = false;
  runtime.lastError = "";
  runtime.updatedAt = new Date().toISOString();
  if (runtime.computeBackend.requested === "auto" && runtime.computeBackend.state === "not-probed") {
    void probeComputeBackend().finally(() => {
      if (runtime.training) schedule(100);
    });
  } else {
    schedule(100);
  }
}

function stop() {
  runtime.training = false;
  runtime.pendingStart = null;
  if (runtime.timer) {
    clearTimeout(runtime.timer);
    runtime.timer = null;
  }
  if (runtime.active) {
    runtime.cancelRequested = true;
    terminateBusyWorkers();
  }
  runtime.updatedAt = new Date().toISOString();
  void closePhiTrainingClient();
  if (!runtime.active && runtime.dirty && runtime.modelLoaded) void persistModelSafely();
}

function schedule(delay = 100) {
  if (!runtime.training || runtime.timer || runtime.active) return;
  runtime.timer = setTimeout(() => {
    runtime.timer = null;
    void tick();
  }, delay);
}

async function tick() {
  if (!runtime.training || runtime.active) return;
  runtime.active = true;
  resizeWorkerPool(runtime.desiredWorkerCount);
  const roundStartedAt = Date.now();
  const tournamentId = runtime.batches + 1;
  const generation = Number(runtime.model?.champion?.generation) || 0;
  const openingSeedBase = jobSeed(tournamentId, 0x43414c49, generation);
  const mutationProfile = mutationProfileForRound(runtime.mutationCampaign, tournamentId);
  runtime.roundProgress = {
    tournamentId,
    candidates: runtime.workers.length,
    completedCandidates: 0,
    failedCandidates: 0,
    arenaGamesCompleted: 0,
    arenaGamesPlanned: runtime.workers.length * runtime.tuningGames,
    startedAt: new Date(roundStartedAt).toISOString(),
    mutationProfile
  };
  publishProgress(true);

  try {
    const assignments = await prepareCandidateAssignments(tournamentId, generation, mutationProfile);
    if (!runtime.training) return;
    const championWeights = runtime.model?.champion?.weights ?? runtime.model?.weights;
    runtime.baselineSlot = createWorkerSlot("baseline");
    const baselineJob = runWorkerJob(runtime.baselineSlot, {
      cmd: "baseline",
      model: runtime.model,
      variant: runtime.variant,
      steps: 0,
      tuningGames: runtime.tuningGames,
      tuningWarmupSteps: runtime.tuningWarmupSteps,
      tuningMaxPlies: runtime.tuningMaxPlies,
      tournamentId,
      candidateId: "champion-baseline",
      seed: openingSeedBase,
      openingSeedBase,
      candidateWeights: championWeights,
      candidateChanged: [],
      searchStateMode: runtime.computeBackend.searchState.makeUnmakeEnabled ? "make-unmake" : "clone",
      collectLeafReplay: false
    });
    const jobs = runtime.workers.map((slot, slotIndex) => {
      const assignment = assignments[slotIndex];
      return runWorkerJob(slot, {
      cmd: "run",
      model: runtime.model,
      variant: runtime.variant,
      steps: runtime.steps,
      tuningGames: runtime.tuningGames,
      tuningWarmupSteps: runtime.tuningWarmupSteps,
      tuningMaxPlies: runtime.tuningMaxPlies,
      tournamentId,
      candidateId: assignment.candidateId,
      seed: assignment.seed,
      openingSeedBase,
      candidateWeights: assignment.weights,
      candidateChanged: assignment.changed,
      mutationProfile,
      searchStateMode: runtime.computeBackend.searchState.makeUnmakeEnabled ? "make-unmake" : "clone",
      // Leaf samples are pure CPU products (features + outcome labels); collect
      // them regardless of GPU prescreen eligibility so the replay pool and the
      // leaf_replay_dump.jsonl keep growing even while the GPU gate is closed.
      collectLeafReplay: true
      });
    });
    const [settled, baselineSettled] = await Promise.all([
      Promise.allSettled(jobs),
      baselineJob.then((value) => ({ status: "fulfilled", value }), (reason) => ({ status: "rejected", reason }))
    ]);
    const baseline = baselineSettled.status === "fulfilled" ? baselineSettled.value.tuning : null;
    releaseBaselineSlot();
    if (runtime.cancelRequested || !runtime.training) {
      markRoundCanceled(tournamentId, roundStartedAt);
      return;
    }
    const tuningResults = [];
    let roundFailures = 0;

    for (const item of settled) {
      if (item.status === "fulfilled") {
        mergeEvolutionDelta(runtime.model, item.value.delta);
        if (item.value.tuning) {
          appendLeafReplay(item.value.tuning.leafReplay);
          const tuning = { ...item.value.tuning };
          delete tuning.leafReplay;
          tuningResults.push(tuning);
        }
        runtime.completedJobs += 1;
      } else {
        roundFailures += 1;
        runtime.failedJobs += 1;
        runtime.errors += 1;
        runtime.lastError = item.reason?.message ?? String(item.reason);
      }
    }

    if (!baseline) {
      roundFailures += 1;
      runtime.errors += 1;
      runtime.lastError = baselineSettled.reason?.message ?? "champion calibration arena failed";
    }
    const calibratedResults = baseline
      ? tuningResults.map((result) => calibrateTuningArenaResult(result, baseline))
      : tuningResults.map((result) => ({
        ...result,
        accepted: false,
        calibration: { valid: false, method: "same-opening-colour-champion-baseline" }
      }));
    const rematch = await runBorderlineRematches({
      tournamentId,
      generation,
      openingSeedBase,
      championWeights,
      results: calibratedResults,
      baseline
    });
    if (runtime.cancelRequested || !runtime.training) {
      markRoundCanceled(tournamentId, roundStartedAt);
      return;
    }
    const promotion = applyTuningTournamentResults(runtime.model, calibratedResults, {
      expected: runtime.workers.length
    });
    runtime.model = promotion.model;
    runtime.dirty = true;
    runtime.batches += 1;
    runtime.lastRound = summarizeRound({
      tournamentId,
      results: calibratedResults,
      failedCandidates: roundFailures,
      elapsedMs: Date.now() - roundStartedAt,
      promotion: promotion.result,
      prescreen: runtime.lastPrescreen,
      mutationProfile,
      baseline,
      rematch
    });
    if (!roundFailures) runtime.lastError = "";
    runtime.updatedAt = new Date().toISOString();

    // A full arena round is expensive. Persist every completed round so a later
    // process exit cannot discard hours of valid self-play and arena evidence.
    await persistModel();
    runtime.dirty = false;
  } catch (error) {
    runtime.errors += 1;
    runtime.lastError = error?.message ?? String(error);
    runtime.updatedAt = new Date().toISOString();
  } finally {
    runtime.active = false;
    runtime.cancelRequested = false;
    runtime.roundProgress = null;
    publishProgress(true);
    if (runtime.training && runtime.pendingStart) {
      const pending = runtime.pendingStart;
      runtime.pendingStart = null;
      applyStartConfiguration(pending);
    } else if (runtime.training) {
      schedule(runtime.errors ? 500 : 100);
    }
  }
}

function markRoundCanceled(tournamentId, roundStartedAt) {
  runtime.lastRound = {
    tournamentId,
    canceled: true,
    candidates: runtime.workers.length,
    elapsedMs: Date.now() - roundStartedAt,
    reason: "hard-stop-before-complete-round"
  };
  runtime.updatedAt = new Date().toISOString();
}

// v28: candidates that missed promotion narrowly (every relative score at or
// above the 0.55 floor) replay a short arena on fresh opening seeds while the
// champion baseline replays the same seeds; the merged 64+32 results are
// recalibrated in place before the promotion decision. Thresholds never move.
async function runBorderlineRematches({ tournamentId, openingSeedBase, championWeights, results, baseline }) {
  const info = { games: runtime.rematchGames, skipped: null, candidates: [] };
  if (!runtime.rematchGames) {
    info.skipped = "rematch-disabled";
    return info;
  }
  if (!baseline || !results.length) {
    info.skipped = "baseline-missing";
    return info;
  }
  if (results.some((result) => result.accepted && result.calibration?.valid === true)) {
    info.skipped = "promotion-already-earned";
    return info;
  }
  const eligible = results
    .filter((result) => isTuningRematchEligible(result))
    .sort((a, b) => (Number(b.calibration?.relativeScore) || 0) - (Number(a.calibration?.relativeScore) || 0))
    .slice(0, Math.min(2, runtime.workers.length));
  if (!eligible.length) {
    info.skipped = "no-borderline-candidate";
    return info;
  }

  const rematchSeedBase = mixSeed(openingSeedBase, 0x5eed5a1d);
  const searchStateMode = runtime.computeBackend.searchState.makeUnmakeEnabled ? "make-unmake" : "clone";
  if (runtime.roundProgress) {
    runtime.roundProgress.phase = "rematch";
    runtime.roundProgress.rematchCandidates = eligible.map((result) => result.candidateId);
    runtime.roundProgress.arenaGamesPlanned += runtime.rematchGames * (eligible.length + 1);
  }
  publishProgress(true);

  runtime.baselineSlot = createWorkerSlot("baseline");
  const baselineJob = runWorkerJob(runtime.baselineSlot, {
    cmd: "baseline",
    model: runtime.model,
    variant: runtime.variant,
    steps: 0,
    tuningGames: runtime.rematchGames,
    minimumArenaGames: 2,
    tuningWarmupSteps: runtime.tuningWarmupSteps,
    tuningMaxPlies: runtime.tuningMaxPlies,
    tournamentId,
    candidateId: "champion-baseline-rematch",
    seed: rematchSeedBase,
    openingSeedBase: rematchSeedBase,
    candidateWeights: championWeights,
    candidateChanged: [],
    searchStateMode,
    collectLeafReplay: false
  });
  const rematchJobs = eligible.map((result, index) => runWorkerJob(runtime.workers[index], {
    cmd: "run",
    model: runtime.model,
    variant: runtime.variant,
    steps: 0,
    tuningGames: runtime.rematchGames,
    minimumArenaGames: 2,
    tuningWarmupSteps: runtime.tuningWarmupSteps,
    tuningMaxPlies: runtime.tuningMaxPlies,
    tournamentId,
    candidateId: result.candidateId,
    seed: mixSeed(result.seed, 0x5eed5a1d),
    openingSeedBase: rematchSeedBase,
    candidateWeights: result.candidateWeights,
    candidateChanged: Array.isArray(result.changed) ? result.changed : [],
    mutationProfile: null,
    searchStateMode,
    collectLeafReplay: false
  }));

  const [rematchSettled, rematchBaselineSettled] = await Promise.all([
    Promise.allSettled(rematchJobs),
    baselineJob.then((value) => ({ status: "fulfilled", value }), (reason) => ({ status: "rejected", reason }))
  ]);
  const rematchBaseline = rematchBaselineSettled.status === "fulfilled" ? rematchBaselineSettled.value.tuning : null;
  releaseBaselineSlot();
  if (runtime.cancelRequested || !runtime.training) return info;

  let mergedBaseline = null;
  if (rematchBaseline) {
    const extra = { ...rematchBaseline };
    delete extra.leafReplay;
    mergedBaseline = mergeTuningArenaResults(baseline, extra);
  } else {
    runtime.errors += 1;
    runtime.lastError = rematchBaselineSettled.reason?.message ?? "champion rematch baseline arena failed";
  }

  eligible.forEach((result, index) => {
    const entry = {
      candidateId: result.candidateId,
      before: {
        relativeScore: Number(result.calibration?.relativeScore) || 0,
        relativeRedScore: Number(result.calibration?.relativeRedScore) || 0,
        relativeGreenScore: Number(result.calibration?.relativeGreenScore) || 0
      },
      after: null,
      status: "pending"
    };
    info.candidates.push(entry);
    const item = rematchSettled[index];
    if (item.status !== "fulfilled" || !item.value.tuning) {
      entry.status = "rematch-failed";
      runtime.failedJobs += 1;
      runtime.errors += 1;
      runtime.lastError = item.reason?.message ?? "candidate rematch worker failed";
      return;
    }
    runtime.completedJobs += 1;
    if (!mergedBaseline) {
      entry.status = "rematch-baseline-failed";
      return;
    }
    const extra = { ...item.value.tuning };
    delete extra.leafReplay;
    const raw = { ...result };
    delete raw.accepted;
    delete raw.calibration;
    const merged = mergeTuningArenaResults(raw, extra);
    const recalibrated = calibrateTuningArenaResult(merged, mergedBaseline);
    const resultIndex = results.findIndex((candidate) => candidate === result);
    if (resultIndex >= 0) results[resultIndex] = recalibrated;
    entry.after = {
      relativeScore: Number(recalibrated.calibration?.relativeScore) || 0,
      relativeRedScore: Number(recalibrated.calibration?.relativeRedScore) || 0,
      relativeGreenScore: Number(recalibrated.calibration?.relativeGreenScore) || 0
    };
    entry.status = recalibrated.accepted ? "promoted-after-rematch" : "rejected-after-rematch";
  });
  runtime.updatedAt = new Date().toISOString();
  return info;
}

function terminateBusyWorkers() {
  for (const slot of runtime.workers) {
    if (!slot.busy || !slot.alive) continue;
    slot.alive = false;
    void slot.worker.terminate();
  }
  if (runtime.baselineSlot?.busy && runtime.baselineSlot.alive) {
    runtime.baselineSlot.alive = false;
    void runtime.baselineSlot.worker.terminate();
  }
}

function releaseBaselineSlot() {
  const slot = runtime.baselineSlot;
  runtime.baselineSlot = null;
  if (!slot) return;
  slot.alive = false;
  void slot.worker.terminate();
}

function runWorkerJob(slot, message) {
  const id = runtime.nextJobId++;
  slot.busy = true;
  slot.progress = null;
  slot.completedArenaGames = 0;
  slot.failed = false;
  slot.jobId = id;

  return new Promise((resolve, reject) => {
    const cleanup = () => {
      slot.worker.off("message", onMessage);
      slot.worker.off("error", onError);
      slot.worker.off("exit", onExit);
      slot.busy = false;
      slot.progress = null;
      slot.jobId = null;
    };
    const onMessage = (response) => {
      if (response?.id !== id) return;
      if (response.type === "progress") {
        slot.progress = response.progress ?? null;
        updateRoundProgress();
        publishProgress(false);
        return;
      }
      if (response.type !== "result") return;
      slot.completedArenaGames = Number(response.tuning?.games) || 0;
      cleanup();
      updateRoundProgress();
      publishProgress(false);
      if (response.ok) resolve(response);
      else reject(new Error(response.error || `candidate worker ${slot.index} failed`));
    };
    const onError = (error) => {
      slot.failed = true;
      cleanup();
      updateRoundProgress();
      reject(error);
    };
    const onExit = (code) => {
      slot.failed = true;
      cleanup();
      updateRoundProgress();
      reject(new Error(`candidate worker ${slot.index} exited ${code}`));
    };

    slot.worker.on("message", onMessage);
    slot.worker.on("error", onError);
    slot.worker.on("exit", onExit);
    slot.worker.postMessage({ ...message, id });
  });
}

function resizeWorkerPool(size) {
  if (runtime.active && runtime.workers.some((slot) => slot.busy)) return;
  runtime.workers = runtime.workers.filter((slot) => slot.alive);
  while (runtime.workers.length > size) {
    const slot = runtime.workers.pop();
    slot.alive = false;
    void slot.worker.terminate();
  }
  while (runtime.workers.length < size) {
    runtime.workers.push(createWorkerSlot(runtime.workers.length));
  }
  runtime.workers.forEach((slot, index) => {
    slot.index = index;
  });
}

function createWorkerSlot(index) {
  const worker = new Worker(new URL("./server-evolution-job-worker.js", import.meta.url));
  const slot = {
    index,
    worker,
    alive: true,
    busy: false,
    jobId: null,
    progress: null,
    completedArenaGames: 0,
    failed: false
  };
  worker.on("error", (error) => {
    runtime.lastError = error?.message ?? String(error);
    runtime.updatedAt = new Date().toISOString();
  });
  worker.on("exit", () => {
    slot.alive = false;
    slot.busy = false;
    runtime.updatedAt = new Date().toISOString();
  });
  return slot;
}

function updateRoundProgress() {
  if (!runtime.roundProgress) return;
  runtime.roundProgress.completedCandidates = runtime.workers.filter((slot) => !slot.busy).length;
  runtime.roundProgress.failedCandidates = runtime.workers.filter((slot) => slot.failed).length;
  runtime.roundProgress.arenaGamesCompleted = runtime.workers.reduce(
    (sum, slot) => sum + Math.max(Number(slot.completedArenaGames) || 0, Number(slot.progress?.played) || 0),
    0
  );
}

function publishProgress(force = false) {
  const now = Date.now();
  if (!force && now - runtime.lastProgressPostAt < 1000) return;
  runtime.lastProgressPostAt = now;
  parentPort.postMessage({ type: "progress", status: status(false) });
}

function summarizeRound({ tournamentId, results, failedCandidates, elapsedMs, promotion, prescreen, mutationProfile, baseline, rematch }) {
  const totals = results.reduce((summary, result) => {
    const searchMoves = Number(result.searchMoves) || 0;
    summary.games += Number(result.games) || 0;
    summary.searchNodes += Number(result.searchNodes) || 0;
    summary.searchMoves += searchMoves;
    summary.searchDepthSum += (Number(result.averageSearchDepth) || 0) * searchMoves;
    summary.totalPlies += Number(result.totalPlies) || 0;
    return summary;
  }, { games: 0, searchNodes: 0, searchMoves: 0, searchDepthSum: 0, totalPlies: 0 });
  return {
    tournamentId,
    candidates: results.length,
    failedCandidates,
    games: totals.games,
    averagePlies: totals.games ? totals.totalPlies / totals.games : 0,
    searchNodes: totals.searchNodes,
    averageSearchDepth: totals.searchMoves ? totals.searchDepthSum / totals.searchMoves : 0,
    elapsedMs,
    nodesPerSecond: elapsedMs ? totals.searchNodes * 1000 / elapsedMs : 0,
    accepted: Boolean(promotion?.accepted),
    winningCandidateId: promotion?.candidateId ?? null,
    score: Number(promotion?.score) || 0,
    redScore: Number(promotion?.redScore) || 0,
    greenScore: Number(promotion?.greenScore) || 0,
    relativeScore: Number(promotion?.calibration?.relativeScore) || 0,
    relativeRedScore: Number(promotion?.calibration?.relativeRedScore) || 0,
    relativeGreenScore: Number(promotion?.calibration?.relativeGreenScore) || 0,
    calibration: baseline ? {
      score: Number(baseline.score) || 0,
      redScore: Number(baseline.redScore) || 0,
      greenScore: Number(baseline.greenScore) || 0,
      openingSeedBase: baseline.openingSeedBase ?? null
    } : null,
    mutationProfile,
    rematch: rematch && (rematch.candidates.length || rematch.skipped) ? {
      games: rematch.games,
      skipped: rematch.skipped,
      candidates: rematch.candidates
    } : null,
    prescreen: prescreen ? {
      active: Boolean(prescreen.active),
      replayRows: Number(prescreen.replayRows) || 0,
      poolSize: Number(prescreen.poolSize) || 0,
      selectedCandidates: Array.isArray(prescreen.selectedCandidates) ? prescreen.selectedCandidates : [],
      roundTripMs: Number(prescreen.roundTripMs) || 0
    } : null
  };
}

function mergeEvolutionDelta(model, delta = {}) {
  model.games = (Number(model.games) || 0) + (Number(delta.games) || 0);
  model.plies = (Number(model.plies) || 0) + (Number(delta.plies) || 0);
  mergeTrainingStatsDelta(model, delta.trainingStats);
  mergeEvolutionTableDelta(model.states, delta.states);
  mergeEvolutionTableDelta(model.moves, delta.moves);
  model.updatedAt = new Date().toISOString();
}

function mergeTrainingStatsDelta(model, delta = {}) {
  const stats = model.trainingStats ?? {
    version: 1,
    samples: 0,
    bootstrapSamples: 0,
    terminalSamples: 0,
    qualitySum: 0,
    updatedAt: new Date().toISOString()
  };
  stats.samples += Number(delta.samples) || 0;
  stats.bootstrapSamples += Number(delta.bootstrapSamples) || 0;
  stats.terminalSamples += Number(delta.terminalSamples) || 0;
  stats.qualitySum += Number(delta.qualitySum) || 0;
  stats.updatedAt = new Date().toISOString();
  model.trainingStats = stats;
}

function mergeEvolutionTableDelta(table, delta = {}) {
  for (const [key, entry] of Object.entries(delta)) {
    const target = table[key] ?? { n: 0, w: 0, q: 0, hiN: 0, hiW: 0 };
    target.n += Number(entry?.n) || 0;
    target.w += Number(entry?.w) || 0;
    target.q += Number(entry?.q) || 0;
    target.hiN = (Number(target.hiN) || 0) + (Number(entry?.hiN) || 0);
    target.hiW = (Number(target.hiW) || 0) + (Number(entry?.hiW) || 0);
    table[key] = target;
  }
}

async function persistModel() {
  if (!runtime.modelLoaded) return;
  await mkdir(join(root, "alphazero"), { recursive: true });
  const target = runtime.variant === VARIANTS.darkReveal ? darkRevealLiveModelPath : liveModelPath;
  const tmp = `${target}.tmp`;
  await writeFile(tmp, JSON.stringify(runtime.model), "utf8");
  await rename(tmp, target);
}

async function persistModelSafely() {
  try {
    await persistModel();
    runtime.updatedAt = new Date().toISOString();
    publishProgress(true);
  } catch (error) {
    runtime.errors += 1;
    runtime.lastError = error?.message ?? String(error);
    runtime.updatedAt = new Date().toISOString();
    publishProgress(true);
  }
}

function status(includeModel = false) {
  return {
    ok: true,
    training: runtime.training,
    active: runtime.active,
    stopping: runtime.cancelRequested,
    queued: Boolean(runtime.timer),
    parallelGames: runtime.workers.length,
    workerCount: runtime.workers.length,
    activeWorkers: runtime.workers.filter((slot) => slot.busy).length,
    variant: runtime.variant,
    batches: runtime.batches,
    completedJobs: runtime.completedJobs,
    failedJobs: runtime.failedJobs,
    errors: runtime.errors,
    lastError: runtime.lastError,
    roundProgress: runtime.roundProgress,
    lastRound: runtime.lastRound,
    trainingConfig: {
      arenaGames: runtime.tuningGames,
      rematchGames: runtime.rematchGames,
      minimumArenaGames: trainingConfig.minimumArenaGames,
      maximumArenaGames: trainingConfig.maximumArenaGames,
      pairedOpenings: true,
      arenaEngine: trainingConfig.arenaEngine,
      singleWriter: true
    },
    mutationCampaign: runtime.mutationCampaign,
    leafReplay: summarizeLeafReplay(),
    computeBackend: runtime.computeBackend,
    updatedAt: runtime.updatedAt,
    summary: getEvolutionSummary(runtime.model),
    model: includeModel ? runtime.model : undefined
  };
}

async function probeComputeBackend() {
  if (runtime.computeProbePromise) return runtime.computeProbePromise;
  runtime.computeBackend = {
    ...runtime.computeBackend,
    state: "probing",
    gpuLeafBatch: {
      ...runtime.computeBackend.gpuLeafBatch,
      active: false,
      error: ""
    }
  };
  runtime.updatedAt = new Date().toISOString();
  publishProgress(true);
  runtime.computeProbePromise = (async () => {
    const searchState = probeSearchStateBackend();
    const rows = 65536;
    const features = LINEAR_LEAF_FEATURE_COUNT;
    const candidates = 64;
    const phi = new Float32Array(rows * features);
    const weights = new Float32Array(candidates * features);
    for (let index = 0; index < phi.length; index += 1) {
      phi[index] = Math.sin((index + 1) * 0.013) * 0.75 + Math.cos((index + 3) * 0.007) * 0.25;
    }
    for (let index = 0; index < weights.length; index += 1) {
      weights[index] = Math.sin((index + 5) * 0.031) * 1.4;
    }
    scorePhiWtCpu(phi.subarray(0, 4096 * features), weights, 4096, features, candidates);
    let cpuScores = null;
    let cpuMs = Infinity;
    for (let sample = 0; sample < 2; sample += 1) {
      const cpuStarted = performance.now();
      const scores = scorePhiWtCpu(phi, weights, rows, features, candidates);
      const elapsed = performance.now() - cpuStarted;
      if (elapsed < cpuMs) {
        cpuMs = elapsed;
        cpuScores = scores;
      }
    }
    const client = new PhiWtClient({ root, device: "cuda" });
    try {
      const hello = await client.start();
      await client.score(phi.subarray(0, 256 * features), weights, 256, features, candidates);
      const gpuSamples = [
        await client.score(phi, weights, rows, features, candidates),
        await client.score(phi, weights, rows, features, candidates)
      ];
      const result = gpuSamples.sort((left, right) => left.roundTripMs - right.roundTripMs)[0];
      const maxAbsError = maxAbsoluteDifference(cpuScores, result.scores);
      const tolerance = 0.002;
      const speedup = cpuMs / Math.max(0.001, result.roundTripMs);
      const verified = maxAbsError <= tolerance;
      runtime.computeBackend = {
        ...runtime.computeBackend,
        state: verified ? "verified" : "rejected",
        trainingRoute: "cpu-alpha-beta",
        searchState,
        gpuLeafBatch: {
          available: true,
          verified,
          eligible: verified && speedup >= 1.05,
          active: false,
          integration: "outcome-replay-prescreen",
          reason: verified && speedup >= 1.05 ? "warming-leaf-replay" : "throughput-gate-rejected",
          device: hello.device,
          deviceName: hello.deviceName,
          torch: hello.torch,
          rows,
          features,
          candidates,
          maxAbsError,
          tolerance,
          cpuMs,
          kernelMs: result.kernelMs,
          serviceMs: result.serviceMs,
          roundTripMs: result.roundTripMs,
          speedup
        }
      };
    } catch (error) {
      runtime.computeBackend = {
        ...runtime.computeBackend,
        state: "unavailable",
        trainingRoute: "cpu-alpha-beta",
        searchState,
        gpuLeafBatch: {
          available: false,
          verified: false,
          eligible: false,
          active: false,
          integration: "outcome-replay-prescreen",
          reason: "cuda-unavailable",
          error: error?.message ?? String(error)
        }
      };
    } finally {
      await client.close().catch(() => {});
      runtime.computeProbePromise = null;
      runtime.updatedAt = new Date().toISOString();
      publishProgress(true);
    }
    return runtime.computeBackend;
  })();
  return runtime.computeProbePromise;
}

async function prepareCandidateAssignments(tournamentId, generation, mutationProfile) {
  const fallback = runtime.workers.map((slot) => ({
    candidateId: slot.index,
    seed: jobSeed(tournamentId, slot.index, generation),
    weights: undefined,
    changed: undefined
  }));
  const backend = runtime.computeBackend.gpuLeafBatch;
  const replay = buildPhiReplayMatrix(leafReplay, { maxRows: PHI_PRESCREEN_MAX_ROWS });
  runtime.lastPrescreen = {
    active: false,
    replayRows: replay.rows,
    minimumRows: PHI_PRESCREEN_MIN_ROWS,
    poolSize: PHI_PRESCREEN_POOL_SIZE,
    selectedCandidates: [],
    reason: runtime.computeBackend.requested === "cpu"
      ? "cpu-requested"
      : !backend.eligible
        ? "gpu-gate-not-passed"
        : replay.rows < PHI_PRESCREEN_MIN_ROWS
          ? "warming-leaf-replay"
          : "not-run"
  };
  if (
    runtime.computeBackend.requested !== "auto" ||
    !backend.verified ||
    !backend.eligible ||
    replay.rows < PHI_PRESCREEN_MIN_ROWS
  ) {
    backend.active = false;
    backend.reason = runtime.lastPrescreen.reason;
    runtime.computeBackend.trainingRoute = "cpu-alpha-beta";
    return fallback;
  }

  const championWeights = runtime.model?.champion?.weights ?? runtime.model?.weights;
  const pool = Array.from({ length: PHI_PRESCREEN_POOL_SIZE }, (_, candidateId) => {
    const seed = jobSeed(tournamentId, candidateId, generation);
    const mutation = createTuningWeightCandidate(championWeights, {
      generation,
      mutationProfile,
      random: createSeededRandom(mixSeed(seed, 0x6d2b79f5))
    });
    return { candidateId, seed, weights: mutation.weights, changed: mutation.changed };
  });
  const matrix = buildCandidateWeightMatrix(pool, championWeights);

  try {
    if (!phiTrainingClient) phiTrainingClient = new PhiWtClient({ root, device: "cuda" });
    const hello = await phiTrainingClient.start();
    const result = await phiTrainingClient.score(
      replay.phi,
      matrix.weights,
      replay.rows,
      matrix.features,
      matrix.candidates
    );
    const ranking = rankPhiWtCandidates(result.scores, replay, matrix.candidates, {
      championIndex: matrix.championIndex
    });
    const selected = ranking.ranked.slice(0, runtime.workers.length).map((metric) => ({
      ...pool[metric.candidateIndex],
      proxy: metric
    }));
    if (selected.length !== runtime.workers.length) throw new Error("Phi-WT prescreen returned too few candidates");
    runtime.lastPrescreen = {
      active: true,
      replayRows: replay.rows,
      minimumRows: PHI_PRESCREEN_MIN_ROWS,
      poolSize: pool.length,
      selectedCandidates: selected.map((candidate) => candidate.candidateId),
      baselineLoss: ranking.baseline?.loss ?? null,
      bestLoss: ranking.ranked[0]?.loss ?? null,
      bestAccuracy: ranking.ranked[0]?.outcomeAccuracy ?? null,
      device: hello.deviceName,
      kernelMs: result.kernelMs,
      serviceMs: result.serviceMs,
      roundTripMs: result.roundTripMs,
      reason: "gpu-prescreen-complete"
    };
    runtime.computeBackend.trainingRoute = "gpu-prescreen+cpu-alpha-beta";
    runtime.computeBackend.gpuLeafBatch = {
      ...backend,
      active: true,
      reason: "gpu-prescreen-active",
      replayRows: replay.rows,
      poolSize: pool.length,
      selectedCount: selected.length,
      lastPrescreen: runtime.lastPrescreen,
      service: phiTrainingClient.status()
    };
    return selected;
  } catch (error) {
    runtime.lastPrescreen = {
      ...runtime.lastPrescreen,
      active: false,
      reason: "gpu-prescreen-failed",
      error: error?.message ?? String(error)
    };
    runtime.computeBackend.trainingRoute = "cpu-alpha-beta";
    runtime.computeBackend.gpuLeafBatch = {
      ...backend,
      active: false,
      reason: "gpu-prescreen-failed",
      error: error?.message ?? String(error)
    };
    await closePhiTrainingClient();
    return fallback;
  }
}

function appendLeafReplay(samples) {
  if (!Array.isArray(samples)) return;
  const accepted = [];
  for (const sample of samples) {
    if (!isValidLeafReplaySample(sample)) continue;
    const normalized = normalizeLeafReplaySample(sample);
    leafReplay.push(normalized);
    accepted.push(normalized);
  }
  const capacity = MAX_LEAF_REPLAY_CAPACITY;
  if (leafReplay.length > capacity) leafReplay.splice(0, leafReplay.length - capacity);
  if (accepted.length) queueLeafReplayDump(accepted);
}

function isValidLeafReplaySample(sample) {
  return Boolean(
    sample &&
    Array.isArray(sample.features) &&
    sample.features.length === LINEAR_LEAF_FEATURE_COUNT &&
    sample.features.every((value) => Number.isFinite(Number(value))) &&
    Number.isFinite(Number(sample.target)) &&
    ["red", "green"].includes(sample.perspective)
  );
}

function normalizeLeafReplaySample(sample) {
  return {
    features: sample.features.map((value) => Number(value)),
    target: Math.max(-1, Math.min(1, Number(sample.target))),
    perspective: sample.perspective,
    teacherScore: Number(sample.teacherScore) || 0,
    ply: Number(sample.ply) || 0
  };
}

function queueLeafReplayDump(samples) {
  const record = samples
    .map((sample) => JSON.stringify({
      ...sample,
      variant: runtime.variant,
      dumpedAt: new Date().toISOString()
    }))
    .join("\n");
  leafReplayDumpChain = leafReplayDumpChain
    .then(() => appendFile(leafReplayDumpPath, `${record}\n`, "utf8"))
    .catch((error) => {
      console.warn(`[evolution-worker] leaf replay dump failed: ${error?.message ?? error}`);
    });
}

async function hydrateLeafReplayDump() {
  try {
    const raw = await readFile(leafReplayDumpPath, "utf8");
    const lines = raw.split("\n").filter((line) => line.trim().length > 0);
    const valid = [];
    for (const line of lines) {
      try {
        const parsed = JSON.parse(line);
        if (isValidLeafReplaySample(parsed)) valid.push(normalizeLeafReplaySample(parsed));
      } catch {
        // Skip torn or corrupted lines; JSONL is append-only so partial writes
        // can only affect the last line after a crash.
      }
    }
    if (!valid.length) return;
    const hydrated = valid.slice(-MAX_LEAF_REPLAY_CAPACITY);
    leafReplay.push(...hydrated);
    if (leafReplay.length > MAX_LEAF_REPLAY_CAPACITY) {
      leafReplay.splice(0, leafReplay.length - MAX_LEAF_REPLAY_CAPACITY);
    }
    console.log(`[evolution-worker] hydrated ${hydrated.length} leaf replay samples from ${leafReplayDumpPath}`);
  } catch (error) {
    if (error?.code !== "ENOENT") {
      console.warn(`[evolution-worker] leaf replay hydrate failed: ${error?.message ?? error}`);
    }
  }
}

hydrateLeafReplayDump();

function summarizeLeafReplay() {
  let red = 0;
  let green = 0;
  let decisive = 0;
  for (const sample of leafReplay) {
    if (sample.perspective === "red") red += 1;
    else green += 1;
    if (Math.abs(sample.target) > 0.5) decisive += 1;
  }
  return {
    samples: leafReplay.length,
    capacity: MAX_LEAF_REPLAY_CAPACITY,
    minimumForGpu: PHI_PRESCREEN_MIN_ROWS,
    red,
    green,
    decisive,
    ready: leafReplay.length >= PHI_PRESCREEN_MIN_ROWS
  };
}

function probeSearchStateBackend() {
  const weights = runtime.model?.champion?.weights ?? runtime.model?.weights;
  const options = {
    maxDepth: 2,
    nodeBudget: 2500,
    timeMs: 5000,
    qDepth: 0,
    qBranchLimit: 4,
    rootSearchLimit: 8,
    searchBranchLimit: 6,
    rootStaticLimit: 8,
    rootStaticTimeMs: 500,
    transpositionNamespace: null,
    weights
  };
  const run = (mode) => {
    const state = createTuningArenaStartState(0x4d554e4d, runtime.variant);
    const started = performance.now();
    const move = chooseTableEngineMove(state, { ...options, searchStateMode: mode });
    const elapsedMs = Math.max(0.001, performance.now() - started);
    return {
      mode,
      move: searchMoveKey(move),
      score: Number(move?.searchScore),
      nodes: Number(move?.engine?.nodes) || 0,
      elapsedMs,
      nodesPerSecond: (Number(move?.engine?.nodes) || 0) * 1000 / elapsedMs,
      madeMoves: Number(move?.engine?.madeMoves) || 0,
      unmadeMoves: Number(move?.engine?.unmadeMoves) || 0
    };
  };
  try {
    // Warm both code paths before timing, then reverse the order in the second
    // pair so JIT and cache warmth cannot make the second path look faster.
    run("clone");
    run("make-unmake");
    const measured = [
      run("clone"), run("make-unmake"), run("make-unmake"), run("clone"),
      run("make-unmake"), run("clone"), run("clone"), run("make-unmake")
    ];
    const summarize = (mode) => {
      const samples = measured.filter((sample) => sample.mode === mode);
      const nodes = samples.reduce((sum, sample) => sum + sample.nodes, 0);
      const elapsedMs = samples.reduce((sum, sample) => sum + sample.elapsedMs, 0);
      return {
        mode,
        move: samples[0]?.move ?? "",
        score: samples[0]?.score ?? null,
        nodes,
        elapsedMs,
        nodesPerSecond: nodes * 1000 / Math.max(0.001, elapsedMs),
        madeMoves: samples.reduce((sum, sample) => sum + sample.madeMoves, 0),
        unmadeMoves: samples.reduce((sum, sample) => sum + sample.unmadeMoves, 0),
        samples: samples.length
      };
    };
    const clone = summarize("clone");
    const makeUnmake = summarize("make-unmake");
    const equivalent = Boolean(
      clone.move &&
      clone.move === makeUnmake.move &&
      clone.score === makeUnmake.score &&
      measured.every((sample) => sample.move === clone.move && sample.score === clone.score) &&
      makeUnmake.madeMoves === makeUnmake.unmadeMoves
    );
    const speedup = makeUnmake.nodesPerSecond / Math.max(0.001, clone.nodesPerSecond);
    const enabled = equivalent && speedup >= 1.08;
    return {
      default: enabled ? "make-unmake" : "clone",
      makeUnmakeAvailable: true,
      makeUnmakeEnabled: enabled,
      gate: enabled ? "equivalent-throughput-passed" : equivalent ? "equivalent-throughput-rejected" : "equivalence-rejected",
      equivalent,
      speedup,
      clone,
      makeUnmake
    };
  } catch (error) {
    return {
      default: "clone",
      makeUnmakeAvailable: true,
      makeUnmakeEnabled: false,
      gate: "probe-error",
      error: error?.message ?? String(error)
    };
  }
}

function searchMoveKey(candidate) {
  if (!candidate) return "";
  return [
    candidate.piece?.id,
    candidate.move?.to?.c,
    candidate.move?.to?.r,
    candidate.move?.castle?.rookId ?? "",
    candidate.move?.enPassantCaptureId ?? ""
  ].join(":");
}

async function closePhiTrainingClient() {
  const client = phiTrainingClient;
  phiTrainingClient = null;
  if (client) await client.close().catch(() => {});
}

function normalizeArenaGames(value) {
  const requested = clampInteger(
    value,
    trainingConfig.minimumArenaGames,
    trainingConfig.maximumArenaGames,
    trainingConfig.arenaGames
  );
  return requested % 2 === 0 ? requested : Math.min(trainingConfig.maximumArenaGames, requested + 1);
}

// v28: 0 disables borderline rematches; merged arena must stay within the
// 100-game cap, so a 64-game first arena allows at most 32 rematch games.
function normalizeRematchGames(value) {
  const requested = clampInteger(value, 0, 32, 32);
  return requested % 2 === 0 ? requested : Math.max(0, requested - 1);
}

function normalizeMutationCampaign(value) {
  if (!value || typeof value !== "object") return null;
  return {
    name: typeof value.name === "string" && value.name.trim() ? value.name.trim().slice(0, 80) : "explore-anneal",
    exploreRounds: clampInteger(value.exploreRounds, 1, 8, 1),
    exploreStepScale: clampNumber(value.exploreStepScale, 0.20, 1.2, 0.60),
    exploreMinimumKeys: clampInteger(value.exploreMinimumKeys, 4, 12, 7),
    exploreMaximumKeys: clampInteger(value.exploreMaximumKeys, 4, 16, 10),
    annealStartStepScale: clampNumber(value.annealStartStepScale, 0.08, 0.8, 0.30),
    annealDecay: clampNumber(value.annealDecay, 0.50, 0.98, 0.86),
    annealFloorStepScale: clampNumber(value.annealFloorStepScale, 0.04, 0.30, 0.08),
    annealMinimumKeys: clampInteger(value.annealMinimumKeys, 2, 10, 4),
    annealMaximumKeys: clampInteger(value.annealMaximumKeys, 2, 12, 6)
  };
}

function mutationProfileForRound(campaign, tournamentId) {
  if (!campaign) return null;
  const campaignRound = Math.max(1, Number(tournamentId) || 1);
  if (campaignRound <= campaign.exploreRounds) {
    return {
      phase: "explore",
      campaignRound,
      stepScale: campaign.exploreStepScale,
      minimumKeys: Math.min(campaign.exploreMinimumKeys, campaign.exploreMaximumKeys),
      maximumKeys: Math.max(campaign.exploreMinimumKeys, campaign.exploreMaximumKeys)
    };
  }
  const annealRound = campaignRound - campaign.exploreRounds - 1;
  return {
    phase: "anneal",
    campaignRound,
    stepScale: Math.max(
      campaign.annealFloorStepScale,
      campaign.annealStartStepScale * Math.pow(campaign.annealDecay, annealRound)
    ),
    minimumKeys: Math.min(campaign.annealMinimumKeys, campaign.annealMaximumKeys),
    maximumKeys: Math.max(campaign.annealMinimumKeys, campaign.annealMaximumKeys)
  };
}

function clampNumber(value, min, max, fallback) {
  const numeric = Number(value);
  return Math.max(min, Math.min(max, Number.isFinite(numeric) ? numeric : fallback));
}

function clampInteger(value, min, max, fallback) {
  const numeric = Math.trunc(Number(value));
  return Math.max(min, Math.min(max, Number.isFinite(numeric) ? numeric : fallback));
}

function isModelAtLeastAsNew(candidate, current) {
  const candidateGeneration = Number(candidate?.champion?.generation) || 0;
  const currentGeneration = Number(current?.champion?.generation) || 0;
  if (candidateGeneration !== currentGeneration) return candidateGeneration > currentGeneration;
  return (Number(candidate?.plies) || 0) >= (Number(current?.plies) || 0);
}

function jobSeed(tournamentId, candidateId, generation) {
  let seed = (Number(tournamentId) ^ Math.imul(Number(candidateId) + 1, 0x9e3779b1) ^ Math.imul(Number(generation) + 1, 0x85ebca6b)) >>> 0;
  seed = Math.imul(seed ^ (seed >>> 16), 0x7feb352d);
  seed = Math.imul(seed ^ (seed >>> 15), 0x846ca68b);
  return (seed ^ (seed >>> 16)) >>> 0;
}

function mixSeed(seed, salt) {
  let value = ((Number(seed) || 0) ^ (Number(salt) || 0)) >>> 0;
  value = Math.imul(value ^ (value >>> 16), 0x7feb352d);
  value = Math.imul(value ^ (value >>> 15), 0x846ca68b);
  return (value ^ (value >>> 16)) >>> 0;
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
