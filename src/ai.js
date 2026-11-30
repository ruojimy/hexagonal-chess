import {
  BOARD_SIZE,
  SIDES,
  VARIANTS,
  applyMoveToState,
  createDarkRevealState,
  createInitialState,
  effectivePieceType,
  getLegalMoves,
  getPieceAt,
  getPseudoMoves,
  hexDistance,
  isKingInCheck,
  neighbors,
  opponent,
  promotePawn
} from "./game.js?v=20260828-evolution-v24";
import {
  analyzeTableEngineMoves,
  chooseTableEngineMove,
  evaluateTablePosition,
  evaluateTableSearchPosition,
  teUpdatePawnAdvanceScale
} from "./tableEngine.js?v=20260828-evolution-v24";

const PIECE_VALUES = {
  king: 20000,
  queen: 900,
  rook: 600,
  bishop: 300,
  knight: 300,
  advisor: 300,
  pawn: 100
};

const PIECE_TYPES = ["king", "queen", "rook", "bishop", "knight", "advisor", "pawn"];

const DARK_REVEAL_HIDDEN_PREMIUM = Object.freeze({
  king: 2400,
  queen: 260,
  rook: 170,
  bishop: 90,
  knight: 90,
  advisor: 90,
  pawn: 30
});
const DARK_REVEAL_ACTUAL_VALUE_WEIGHT = 0.7;
const DARK_REVEAL_MOVE_VALUE_WEIGHT = 0.3;
const DARK_REVEAL_ROYAL_TARGET_VALUE = 20000;

const DEFAULT_POSITIONAL_WEIGHTS = Object.freeze({
  control: 2.2,
  exclusiveControl: 3.6,
  lowPieceControl: 2.8,
  threat: 0.08,
  hanging: 0.28,
  badTrade: 1.35,
  safeThreat: 0.18,
  defended: 0.04,
  valueMap: 0.055,
  derivedMove: 0.42,
  preparation: 0.24,
  protectLoosePiece: 0.32,
  kingDanger: 20,
  kingShelter: 5,
  tableLearnedMove: 520,
  tableLearnedState: 90,
  minorPawnDrag: 260,
  developmentTempo: 1,
  pawnTempo: 1,
  openingBalance: 1,
  kingWalkPenalty: 1,
  castlingReadiness: 1,
  checkSafety: 1,
  minorPawnPenalty: 1,
  majorOpeningDiscipline: 1,
  exposurePenalty: 1,
  repetitionVariety: 1,
  kingAttackMaterialThreshold: 0.48,
  kingChaseMaterialThreshold: 0.18,
  kingChasePressure: 1,
  batteryThreat: 1.08,
  pinPressure: 0.72,
  skewerEscape: 1,
  discoveredAttack: 1.18,
  lineBlockade: 0.86,
  highDefenderAttack: 1,
  activePin: 0.56,
  pinBackfireRisk: 1,
  dualPin: 0.58,
  lineEscapeUrgency: 1.12,
  rearProtectorDuty: 1,
  pinnedFrontGuard: 1,
  pinnedPieceDiscipline: 1.15,
  lineTacticStability: 1,
  pinHoldStability: 1,
  discoveryHoldStability: 1,
  localCyclePenalty: 1,
  pawnAdvanceValue: 1.0,
  openingPawnLeap: 1.0,
  discoveryTrigger: 1.0,
  discoverySacrificeTolerance: 1.0,
  isolatedPawnPenalty: 1.0,
  connectedPawnBonus: 1.0,
  passedPawnValue: 1.0,
  passedPawnTargetValue: 1.0,
  tacticalOutpostSupport: 1.0,
  denyTacticalOutpost: 1.0,
  singularExtension: 1.0,
  nullMovePruning: 1.0,
  lesserThreatMoveOrdering: 1.0,
  fullThreatMap: 1.0,
  forcingCheckExtension: 1.0,
  parallelDiscoveryTrigger: 1.0,
  pawnFileMajorShufflePenalty: 1.0,
  nnueFeatureBlend: 1.0,
  leafStaticSafety: 1.0,
  nextMoveThreatSafety: 1.0,
  linearLeafBlend: 0,
  nnueLeafBlend: 0
});

const TUNABLE_WEIGHT_RANGES = Object.freeze({
  // Only evaluation weights are tuned here. Piece material values and rules stay
  // fixed, so this helper AI cannot "learn" a distorted version of the game.
  control: [0.8, 5.5],
  exclusiveControl: [1.0, 7.5],
  lowPieceControl: [0.8, 6.5],
  threat: [0.02, 0.22],
  hanging: [0.08, 0.75],
  badTrade: [0.45, 2.7],
  safeThreat: [0.05, 0.45],
  defended: [0.01, 0.12],
  valueMap: [0.015, 0.14],
  derivedMove: [0.12, 0.95],
  preparation: [0.05, 0.65],
  protectLoosePiece: [0.08, 0.9],
  kingDanger: [8, 42],
  kingShelter: [1.5, 14],
  tableLearnedMove: [120, 900],
  tableLearnedState: [20, 220],
  minorPawnDrag: [80, 520],
  developmentTempo: [0.45, 1.55],
  pawnTempo: [0.45, 1.45],
  openingBalance: [0.35, 1.9],
  kingWalkPenalty: [0.45, 2.2],
  castlingReadiness: [0.45, 1.8],
  checkSafety: [0.45, 2.3],
  minorPawnPenalty: [0.45, 2.4],
  majorOpeningDiscipline: [0.35, 2.2],
  exposurePenalty: [0.55, 2.2],
  repetitionVariety: [0, 2.5],
  kingAttackMaterialThreshold: [0.18, 0.78],
  kingChaseMaterialThreshold: [0.2, 0.45],
  kingChasePressure: [0.2, 2.6],
  batteryThreat: [0.25, 2.6],
  pinPressure: [0.25, 2.8],
  skewerEscape: [0.2, 2.4],
  discoveredAttack: [0.25, 2.8],
  lineBlockade: [0.2, 2.2],
  highDefenderAttack: [0.2, 2.5],
  activePin: [0.2, 2.8],
  pinBackfireRisk: [0.2, 2.5],
  dualPin: [0.2, 2.6],
  lineEscapeUrgency: [0.25, 2.8],
  rearProtectorDuty: [0.35, 2.6],
  pinnedFrontGuard: [0.25, 2.8],
  pinnedPieceDiscipline: [0.35, 3.0],
  lineTacticStability: [0.25, 2.8],
  pinHoldStability: [0.2, 3.0],
  discoveryHoldStability: [0.2, 3.0],
  localCyclePenalty: [0.5, 3.0],
  pawnAdvanceValue: [0.4, 3.0],
  openingPawnLeap: [0, 3.0],
  discoveryTrigger: [0.2, 3.0],
  discoverySacrificeTolerance: [0.15, 2.8],
  isolatedPawnPenalty: [0.2, 3.0],
  connectedPawnBonus: [0.2, 3.0],
  passedPawnValue: [0.2, 3.0],
  passedPawnTargetValue: [0.2, 3.0],
  tacticalOutpostSupport: [0.2, 3.0],
  denyTacticalOutpost: [0.2, 3.0],
  singularExtension: [0, 2.4],
  nullMovePruning: [0, 2.2],
  lesserThreatMoveOrdering: [0.2, 3.0],
  fullThreatMap: [0.2, 3.0],
  forcingCheckExtension: [0, 2.4],
  parallelDiscoveryTrigger: [0.2, 3.0],
  pawnFileMajorShufflePenalty: [0.2, 3.0],
  nnueFeatureBlend: [0, 2.4],
  leafStaticSafety: [0.35, 2.8],
  nextMoveThreatSafety: [0.5, 3.0],
  linearLeafBlend: [0, 0.35],
  nnueLeafBlend: [0, 0.35]
});

const TUNABLE_WEIGHT_GROUPS = Object.freeze([
  ["control", "exclusiveControl", "lowPieceControl", "threat", "hanging", "badTrade", "safeThreat", "defended"],
  ["valueMap", "derivedMove", "preparation", "protectLoosePiece", "kingDanger", "kingShelter"],
  ["tableLearnedMove", "tableLearnedState"],
  ["developmentTempo", "pawnTempo", "openingBalance", "castlingReadiness", "pawnAdvanceValue", "openingPawnLeap", "isolatedPawnPenalty", "connectedPawnBonus", "passedPawnValue", "passedPawnTargetValue", "tacticalOutpostSupport", "denyTacticalOutpost"],
  [
    "kingWalkPenalty",
    "checkSafety",
    "minorPawnPenalty",
    "majorOpeningDiscipline",
    "exposurePenalty",
    "minorPawnDrag",
    "repetitionVariety",
    "kingAttackMaterialThreshold",
    "kingChaseMaterialThreshold",
    "kingChasePressure",
    "batteryThreat",
    "pinPressure",
    "skewerEscape",
    "discoveredAttack",
    "lineBlockade",
    "highDefenderAttack",
    "activePin",
    "pinBackfireRisk",
    "dualPin",
    "lineEscapeUrgency",
    "rearProtectorDuty",
    "pinnedFrontGuard",
    "pinnedPieceDiscipline",
    "lineTacticStability",
    "pinHoldStability",
    "discoveryHoldStability",
    "localCyclePenalty",
    "discoveryTrigger",
    "discoverySacrificeTolerance",
    "singularExtension",
    "nullMovePruning",
    "lesserThreatMoveOrdering",
    "fullThreatMap",
    "forcingCheckExtension",
    "parallelDiscoveryTrigger",
    "pawnFileMajorShufflePenalty",
    "nnueFeatureBlend",
    "leafStaticSafety",
    "nextMoveThreatSafety",
    "linearLeafBlend",
    "nnueLeafBlend"
  ]
]);

// Parameters added in v8 that didn't exist during early annealing.
// They get a boosted mutation step to compensate for late arrival.
const NEW_PARAMS_SINCE_V8 = new Set([
  "batteryThreat", "pinPressure", "skewerEscape", "discoveredAttack",
  "lineBlockade", "highDefenderAttack", "activePin", "pinBackfireRisk",
  "dualPin", "lineEscapeUrgency", "rearProtectorDuty", "pinnedFrontGuard",
  "pinnedPieceDiscipline", "lineTacticStability", "pinHoldStability",
  "discoveryHoldStability", "localCyclePenalty",
  "pawnAdvanceValue", "openingPawnLeap", "discoveryTrigger", "discoverySacrificeTolerance",
  "isolatedPawnPenalty", "connectedPawnBonus", "passedPawnValue", "passedPawnTargetValue", "tacticalOutpostSupport", "denyTacticalOutpost", "singularExtension",
  "nullMovePruning", "lesserThreatMoveOrdering", "fullThreatMap",
  "forcingCheckExtension", "parallelDiscoveryTrigger", "pawnFileMajorShufflePenalty",
  "nnueFeatureBlend", "leafStaticSafety", "nextMoveThreatSafety", "linearLeafBlend", "nnueLeafBlend"
]);

const NON_ANNEALED_SEARCH_PARAMS = new Set(["singularExtension", "nullMovePruning"]);

const CORE_MUTATION_KEYS = Object.freeze([
  "badTrade", "hanging", "developmentTempo", "pawnTempo", "openingBalance",
  "kingShelter", "checkSafety", "exposurePenalty", "derivedMove", "valueMap"
]);

const THEMED_MUTATION_GROUPS = Object.freeze([
  ["developmentTempo", "pawnTempo", "openingBalance", "openingPawnLeap", "majorOpeningDiscipline", "castlingReadiness"],
  ["pawnAdvanceValue", "isolatedPawnPenalty", "connectedPawnBonus", "passedPawnValue", "passedPawnTargetValue", "pawnFileMajorShufflePenalty"],
  ["batteryThreat", "pinPressure", "skewerEscape", "discoveredAttack", "activePin", "dualPin", "parallelDiscoveryTrigger"],
  ["lineBlockade", "lineEscapeUrgency", "rearProtectorDuty", "pinnedFrontGuard", "pinnedPieceDiscipline", "lineTacticStability", "pinHoldStability", "discoveryHoldStability"],
  ["threat", "safeThreat", "fullThreatMap", "lesserThreatMoveOrdering", "highDefenderAttack", "tacticalOutpostSupport", "denyTacticalOutpost"],
  ["repetitionVariety", "localCyclePenalty", "singularExtension", "nullMovePruning", "forcingCheckExtension", "nnueFeatureBlend", "leafStaticSafety", "nextMoveThreatSafety", "linearLeafBlend", "nnueLeafBlend"]
]);

const COLD_MUTATION_KEYS = Object.freeze([
  ...NEW_PARAMS_SINCE_V8,
  "repetitionVariety",
  "kingAttackMaterialThreshold",
  "kingChaseMaterialThreshold",
  "kingChasePressure"
]);

const PARAM_EXPLORATION_BOOSTS = Object.freeze({
  developmentTempo: 1.25,
  pawnTempo: 1.25,
  openingBalance: 1.25,
  castlingReadiness: 1.2,
  minorPawnDrag: 1.2,
  batteryThreat: 1.5,
  pinPressure: 1.5,
  skewerEscape: 1.5,
  discoveredAttack: 1.55,
  lineBlockade: 1.45,
  highDefenderAttack: 1.4,
  activePin: 1.55,
  pinBackfireRisk: 1.45,
  dualPin: 1.5,
  lineEscapeUrgency: 1.45,
  rearProtectorDuty: 1.4,
  pinnedFrontGuard: 1.4,
  pinnedPieceDiscipline: 1.4,
  lineTacticStability: 1.35,
  pinHoldStability: 1.55,
  discoveryHoldStability: 1.55,
  localCyclePenalty: 1.35,
  pawnAdvanceValue: 1.8,
  openingPawnLeap: 1.85,
  discoveryTrigger: 1.75,
  discoverySacrificeTolerance: 1.65,
  isolatedPawnPenalty: 1.55,
  connectedPawnBonus: 1.55,
  passedPawnValue: 1.65,
  passedPawnTargetValue: 1.7,
  tacticalOutpostSupport: 1.7,
  denyTacticalOutpost: 1.7,
  singularExtension: 1.65,
  nullMovePruning: 1.45,
  lesserThreatMoveOrdering: 1.55,
  fullThreatMap: 1.6,
  forcingCheckExtension: 1.55,
  parallelDiscoveryTrigger: 1.7,
  pawnFileMajorShufflePenalty: 1.65,
  nnueFeatureBlend: 1.7,
  leafStaticSafety: 1.65,
  nextMoveThreatSafety: 1.7,
  linearLeafBlend: 1.8
});

// Temporary global mutation boost ??new parameters have shifted the
// evaluation landscape, so old parameters need room to re-equilibrate.
// Active until generation reaches TUNING_BOOST_UNTIL_GEN.
const TUNING_BOOST_UNTIL_GEN = 9300;
const TUNING_BOOST_MULTIPLIER = 2.5;

const TUNING_LEVEL = Object.freeze({
  depth: 2,
  branchLimit: 18,
  noise: 0,
  nodeBudget: 6000,
  qDepth: 0,
  qBranchLimit: 4
});

const LEVELS = {
  random: {
    depth: 0,
    branchLimit: 0,
    noise: 0
  },
  fast: {
    depth: 1,
    branchLimit: 18,
    searchBranchLimit: 10,
    noise: 18,
    nodeBudget: 2500,
    qDepth: 0,
    qBranchLimit: 4
  },
  strong: {
    depth: 3,
    branchLimit: 28,
    searchBranchLimit: 18,
    noise: 4,
    nodeBudget: 12000,
    qDepth: 3,
    qBranchLimit: 14
  },
  evolve: {
    depth: 2,
    branchLimit: 6,
    searchBranchLimit: 4,
    noise: 4,
    nodeBudget: 120000,
    qDepth: 0,
    qBranchLimit: 4,
    mctsIterations: 48,
    rolloutDepth: 8
  }
};

const CHECKMATE_SCORE = 100000;
const TRANSPOSITION_EXACT = "exact";
const TRANSPOSITION_LOWER = "lower";
const TRANSPOSITION_UPPER = "upper";
const MAX_TRANSPOSITION_ENTRIES = 24000;
const LEGACY_EVOLUTION_STORAGE_KEYS = ["hexChessEvolutionModelV1"];
const EVOLUTION_STORAGE_KEY = "hexChessEvolutionModelV2";
const EVOLUTION_VERSION = 24;
const MAX_MODEL_STATES = 50000;
const MAX_MODEL_MOVES = 100000;
const MAX_SELF_PLAY_PLIES = 160;
const TUNING_VERSION = 19;
const TUNING_ACCEPT_SCORE = 0.58;
const MIN_TUNING_ARENA_GAMES = 64;
const MAX_TUNING_ARENA_GAMES = 100;
const DEFAULT_TUNING_ARENA_GAMES = 64;
const TUNING_REMATCH_FLOOR = 0.55;
const DEFAULT_TUNING_WARMUP_STEPS = 8;
const TUNING_ARENA_TIME_MS = 8000;
const TUNING_LEAF_SAMPLE_STRIDE = 16;
const TUNING_LEAF_SAMPLES_PER_SEARCH = 2;
const TUNING_LEAF_SAMPLE_PLY_INTERVAL = 2;
// Each arena worker returns its replay through a structured-clone message.
// Keeping this bounded avoids multiplying long numeric arrays across six workers.
// Six workers still produce 2,304 samples per completed round, enough to arm the
// 2,048-row GPU Phi-WT prescreen on the following round.
const MAX_TUNING_LEAF_REPLAY_RETURN = 384;

const TUNING_ARENA_LEVEL = Object.freeze({
  ...LEVELS.evolve,
  noise: 0
});

let activePositionalWeights = DEFAULT_POSITIONAL_WEIGHTS;

function currentWeights() {
  return activePositionalWeights;
}

function withEvaluationWeights(weights, callback) {
  const previous = activePositionalWeights;
  activePositionalWeights = normalizeEvaluationWeights(weights);
  teUpdatePawnAdvanceScale(activePositionalWeights.pawnAdvanceValue ?? 1.0);
  try {
    return callback();
  } finally {
    activePositionalWeights = previous;
    teUpdatePawnAdvanceScale(previous.pawnAdvanceValue ?? 1.0);
  }
}

export function chooseAiMove(state, options = {}) {
  const level = LEVELS[options.level] ? options.level : "fast";
  const config = LEVELS[level];
  const side = state.turn;
  const candidates = getLegalCandidates(state, side);
  const model = normalizeModel(options.model);
  const weights = normalizeEvaluationWeights(options.weights ?? model.weights);

  if (candidates.length === 0) return null;
  if (level === "random") return randomItem(candidates);
  const immediateRoyalCapture = chooseImmediateDarkRevealRoyalCapture(state, candidates);
  if (immediateRoyalCapture) return immediateRoyalCapture;
  const immediateMajorEscape = chooseImmediateDarkRevealMajorEscape(state, candidates);
  if (immediateMajorEscape) return immediateMajorEscape;
  const immediateHiddenTacticalCapture = chooseImmediateDarkRevealHiddenTacticalCapture(state, candidates);
  if (immediateHiddenTacticalCapture) return immediateHiddenTacticalCapture;
  return withEvaluationWeights(weights, () => {
    if (level === "evolve") {
      return chooseEvolutionTableMove(state, candidates, model, config, {
        training: false
      }) ?? chooseMctsMove(state, candidates, model, config, {
        training: false
      });
    }

    return chooseTableEngineMove(state, {
      maxDepth: config.depth,
      nodeBudget: config.nodeBudget,
      timeMs: level === "strong" ? 1600 : 420,
      qDepth: config.qDepth,
      qBranchLimit: config.qBranchLimit,
      rootSearchLimit: config.branchLimit,
      searchBranchLimit: config.searchBranchLimit,
      weights
    }) ?? chooseAlphaBetaMove(state, candidates, config) ?? randomItem(candidates);
  });
}

function chooseImmediateDarkRevealRoyalCapture(state, candidates) {
  if (state.variant !== VARIANTS.darkReveal) return null;
  let best = null;
  let bestScore = -Infinity;
  for (const candidate of candidates) {
    const victim = capturedPiece(candidate, state);
    if (!victim) continue;
    const isDarkKingTarget = victim.royalRole === "darkKing";
    const isTrueKingTarget = victim.type === "king";
    if (!isDarkKingTarget && !isTrueKingTarget) continue;
    const next = simulateCandidate(state, candidate);
    let score = next.winner === candidate.piece.side ? 100000000 : 0;
    if (isDarkKingTarget) score += 50000000;
    if (isTrueKingTarget) score += 45000000;
    score += exchangePieceValue(victim);
    score -= exchangePieceValue(candidate.piece) * 0.01;
    if (score > bestScore) {
      bestScore = score;
      best = candidate;
    }
  }
  return best;
}

function chooseImmediateDarkRevealMajorEscape(state, candidates) {
  if (state.variant !== VARIANTS.darkReveal) return null;
  let best = null;
  let bestScore = -Infinity;
  for (const piece of state.pieces.filter((item) => item.side === state.turn)) {
    if (piece.royalRole === "darkKing" && piece.hidden && piece.type !== "king") continue;
    const pieceValue = exchangePieceValue(piece);
    if (pieceValue < PIECE_VALUES.rook) continue;
    if (!isPieceCapturableBySide(state, piece, opponent(piece.side))) continue;
    const escapeCandidates = candidates.filter((candidate) => candidate.piece.id === piece.id);
    for (const candidate of escapeCandidates) {
      const next = simulateCandidate(state, candidate);
      const moved = next.pieces.find((item) => item.id === piece.id);
      if (!moved) continue;
      if (isPieceCapturableBySide(next, moved, opponent(piece.side))) continue;
      const victim = capturedPiece(candidate, state);
      const victimValue = victim ? exchangePieceValue(victim) : 0;
      const postMoveValue = exchangePieceValue(moved);
      const score = pieceValue * 3 + postMoveValue * 0.35 + victimValue * 1.2;
      if (score > bestScore) {
        bestScore = score;
        best = candidate;
      }
    }
  }
  return best;
}

function isPieceCapturableBySide(state, target, bySide) {
  const turnState = { ...state, turn: bySide };
  return getLegalCandidates(turnState, bySide).some((candidate) => {
    const victim = capturedPiece(candidate, turnState);
    return victim?.id === target.id;
  });
}

function chooseImmediateDarkRevealHiddenTacticalCapture(state, candidates) {
  if (state.variant !== VARIANTS.darkReveal) return null;
  let best = null;
  let bestScore = -Infinity;
  for (const candidate of candidates) {
    if (!candidate.piece.hidden) continue;
    const victim = capturedPiece(candidate, state);
    if (!victim || victim.royalRole === "darkKing" || victim.type === "king") continue;
    const victimValue = exchangePieceValue(victim);
    if (victimValue < PIECE_VALUES.bishop) continue;
    const next = simulateCandidate(state, candidate);
    const moved = next.pieces.find((piece) => piece.id === candidate.piece.id);
    const postMoveValue = moved ? exchangePieceValue(moved) : exchangePieceValue(candidate.piece);
    const inheritedValue = hiddenMoveTypeValue(candidate.piece);
    const score = victimValue * 3.2 +
      Math.max(0, inheritedValue - postMoveValue) * 0.35 -
      postMoveValue * 0.30;
    if (score > bestScore) {
      bestScore = score;
      best = candidate;
    }
  }
  return best;
}

export function analyzeAiMoves(state, options = {}) {
  const level = LEVELS[options.level] ? options.level : "evolve";
  const config = LEVELS[level];
  const model = normalizeModel(options.model);
  const weights = normalizeEvaluationWeights(options.weights ?? model.champion?.weights ?? model.weights);
  const limit = Math.max(1, Math.min(40, Math.trunc(options.limit ?? 12)));

  if (state.pendingPromotion || state.winner) return [];
  return withEvaluationWeights(weights, () => {
    const analysis = analyzeTableEngineMoves(state, {
      maxDepth: options.maxDepth ?? (level === "strong" ? 2 : Math.max(1, Math.min(config.depth, 2))),
      nodeBudget: options.nodeBudget ?? (level === "evolve" ? 120000 : Math.min(config.nodeBudget ?? 5000, 7000)),
      timeMs: options.timeMs ?? (level === "strong" ? 900 : level === "evolve" ? 8000 : 650),
      qDepth: options.qDepth ?? config.qDepth ?? 2,
      qBranchLimit: options.qBranchLimit ?? config.qBranchLimit ?? 12,
      rootSearchLimit: options.rootSearchLimit ?? Math.min(config.branchLimit ?? 24, 18),
      searchBranchLimit: options.searchBranchLimit ?? config.searchBranchLimit ?? 14,
      weights,
      moveBias: level === "evolve" ? createEvolutionMoveBias(model, weights) : null
    });
    const rootSearchStatic = evaluateTableSearchPosition(state, state.turn, weights);
    return analysis.slice(0, limit).map((candidate) => ({
      ...candidate,
      rootSearchStatic,
      learnedScore: learnedMoveValue(model, stateSignature(state), candidate, state.turn)
    }));
  });
}

export function getAiLegalCandidates(state, side = state.turn) {
  return getLegalCandidates(state, side);
}

export function createEvolutionModel() {
  const now = new Date().toISOString();
  return {
    version: EVOLUTION_VERSION,
    weights: { ...DEFAULT_POSITIONAL_WEIGHTS },
    champion: createChampionStats({ weights: DEFAULT_POSITIONAL_WEIGHTS, updatedAt: now }),
    tuning: createTuningStats(),
    trainingStats: createTrainingStats(),
    games: 0,
    plies: 0,
    states: {},
    moves: {},
    updatedAt: now
  };
}

export function loadEvolutionModel(storage = getLocalStorage(), variant = VARIANTS.classic) {
  if (!storage) return createEvolutionModel();
  clearLegacyEvolutionModels(storage);
  try {
    return normalizeModel(JSON.parse(storage.getItem(evolutionStorageKey(variant))));
  } catch {
    return createEvolutionModel();
  }
}

export function saveEvolutionModel(model, storage = getLocalStorage(), variant = VARIANTS.classic) {
  const normalized = normalizeModel(model);
  normalized.updatedAt = new Date().toISOString();
  trimModel(normalized);
  if (storage) {
    const key = evolutionStorageKey(variant);
    const fallbackScales = [1, 0.5, 0.25, 0.125, 0.0625];
    for (const scale of fallbackScales) {
      try {
        if (scale < 1) {
          trimModel(
            normalized,
            Math.max(1000, Math.floor(MAX_MODEL_STATES * scale)),
            Math.max(2000, Math.floor(MAX_MODEL_MOVES * scale))
          );
        }
        storage.setItem(key, JSON.stringify(normalized));
        break;
      } catch {
        // Try the next smaller table size if this browser's storage quota is lower.
      }
    }
  }
  return normalized;
}

export function clearEvolutionModel(storage = getLocalStorage(), variant = VARIANTS.classic) {
  if (storage) {
    storage.removeItem(evolutionStorageKey(variant));
    clearLegacyEvolutionModels(storage);
  }
  return createEvolutionModel();
}

function evolutionStorageKey(variant = VARIANTS.classic) {
  return variant === VARIANTS.darkReveal ? `${EVOLUTION_STORAGE_KEY}:dark-reveal` : EVOLUTION_STORAGE_KEY;
}

function clearLegacyEvolutionModels(storage) {
  for (const key of LEGACY_EVOLUTION_STORAGE_KEYS) {
    try {
      storage.removeItem(key);
    } catch {
      // Ignore storage access errors; a fresh model is still safe to use.
    }
  }
}

export function createEvolutionTrainer(startState = null, options = {}) {
  const variant = options.variant ?? startState?.variant ?? VARIANTS.classic;
  const random = typeof options.random === "function" ? options.random : Math.random;
  return {
    variant,
    state: startState ?? createTrainingInitialState(variant, random),
    history: [],
    ply: 0
  };
}

export function runEvolutionTrainingChunk(model, trainer, options = {}) {
  const normalized = normalizeModel(model);
  return withEvaluationWeights(normalized.weights, () => runEvolutionTrainingChunkWithWeights(normalized, trainer, options));
}

export function runParameterTuningChunk(model, options = {}) {
  const normalized = normalizeModel(model);
  const variant = options.variant ?? VARIANTS.classic;
  const champion = normalizeChampionStats(normalized.champion, normalized.weights);
  const baseGeneration = champion.generation;
  const seed = normalizeSeed(options.seed ?? Math.floor(Math.random() * 0x100000000));
  const suppliedWeights = options.candidateWeights && typeof options.candidateWeights === "object"
    ? normalizeEvaluationWeights(options.candidateWeights)
    : null;
  const challenger = suppliedWeights
    ? {
      weights: suppliedWeights,
      changed: Array.isArray(options.candidateChanged)
        ? options.candidateChanged.slice(0, 6)
        : changedWeightKeys(champion.weights, suppliedWeights)
    }
    : mutateEvaluationWeights(champion.weights, {
      generation: baseGeneration,
      mutationProfile: options.mutationProfile,
      random: createSeededRandom(mixSeed(seed, 0x6d2b79f5))
    });
  const openingSeedBase = normalizeSeed(options.openingSeedBase ?? mixSeed(seed, 0x85ebca6b));
  const warmupSteps = Math.max(0, Math.trunc(options.warmupSteps ?? DEFAULT_TUNING_WARMUP_STEPS));
  let baseArenaModel = createPrivateTuningModel(champion.weights);
  let challengerArenaModel = createPrivateTuningModel(challenger.weights);
  // The candidate, champion and later champion-vs-champion calibration must
  // share private warmup data as well as the public opening suite.
  const warmupSeed = mixSeed(openingSeedBase, 0x9e3779b9);
  baseArenaModel = warmupPrivateTuningModel(
    baseArenaModel,
    warmupSteps,
    variant,
    createSeededRandom(warmupSeed)
  );
  challengerArenaModel = warmupPrivateTuningModel(
    challengerArenaModel,
    warmupSteps,
    variant,
    createSeededRandom(warmupSeed)
  );

  const result = evaluateWeightCandidate(baseArenaModel, challengerArenaModel, {
    games: options.games ?? DEFAULT_TUNING_ARENA_GAMES,
    minimumArenaGames: options.minimumArenaGames,
    maxPlies: options.maxPlies ?? 72,
    variant,
    openingSeedBase,
    searchStateMode: options.searchStateMode,
    collectLeafReplay: options.collectLeafReplay === true,
    onProgress: options.onProgress
  });
  const accepted =
    result.games >= MIN_TUNING_ARENA_GAMES &&
    result.score >= TUNING_ACCEPT_SCORE &&
    result.redScore >= TUNING_ACCEPT_SCORE &&
    result.greenScore >= TUNING_ACCEPT_SCORE;

  normalized.tuning.rounds += 1;
  normalized.tuning.games += result.games;
  normalized.tuning.redWins += result.redWins;
  normalized.tuning.greenWins += result.greenWins;
  normalized.tuning.draws += result.draws;
  normalized.tuning.adjudicatedGames += result.adjudicatedGames;
  normalized.tuning.totalPlies += result.totalPlies;
  normalized.tuning.totalSearchNodes += result.searchNodes;
  normalized.tuning.lastScore = result.score;
  normalized.tuning.lastRedScore = result.redScore;
  normalized.tuning.lastGreenScore = result.greenScore;
  normalized.tuning.lastDraws = result.draws;
  normalized.tuning.lastAveragePlies = result.averagePlies;
  normalized.tuning.lastAverageDepth = result.averageSearchDepth;
  normalized.tuning.lastNodesPerSecond = result.nodesPerSecond;
  normalized.tuning.lastScoreInterval = result.scoreInterval;
  normalized.tuning.lastAccepted = accepted;
  normalized.tuning.lastChanged = challenger.changed;
  normalized.tuning.updatedAt = new Date().toISOString();

  if (accepted) {
    normalized.weights = challenger.weights;
    normalized.champion = createChampionStats({
      generation: champion.generation + 1,
      weights: challenger.weights,
      acceptedScore: result.score,
      games: result.games,
      changed: challenger.changed
    });
    normalized.tuning.generation += 1;
    normalized.tuning.accepted += 1;
  } else {
    normalized.champion = champion;
    normalized.tuning.rejected += 1;
  }
  normalized.updatedAt = new Date().toISOString();

  return {
    model: normalized,
    result: {
      ...result,
      accepted,
      tournamentId: options.tournamentId ?? null,
      candidateId: options.candidateId ?? null,
      baseGeneration,
      changed: challenger.changed,
      acceptThreshold: TUNING_ACCEPT_SCORE,
      sideAcceptThreshold: TUNING_ACCEPT_SCORE,
      minimumArenaGames: MIN_TUNING_ARENA_GAMES,
      championGeneration: champion.generation,
      warmupSteps,
      mutationProfile: normalizeMutationProfile(options.mutationProfile),
      seed,
      openingSeedBase,
      dataPolicy: "private-warmup-discarded",
      candidateSource: suppliedWeights ? "server-prescreen" : "worker-mutation",
      candidateWeights: challenger.weights,
      championWeights: champion.weights,
      weights: normalized.weights,
      champion: normalized.champion,
      tuning: normalized.tuning
    }
  };
}

// Translate a candidate result into a same-opening, same-colour advantage over
// the frozen champion.  A relative score of 0.50 means no improvement; 0.58
// keeps the existing eight-point promotion margin without treating Red's
// pre-applied opening move as a candidate advantage.
export function calibrateTuningArenaResult(result, baseline) {
  const rawScore = Number(result?.score);
  const rawRedScore = Number(result?.redScore);
  const rawGreenScore = Number(result?.greenScore);
  const baselineScore = Number(baseline?.score);
  const baselineRedScore = Number(baseline?.redScore);
  const baselineGreenScore = Number(baseline?.greenScore);
  const valid = [rawScore, rawRedScore, rawGreenScore, baselineScore, baselineRedScore, baselineGreenScore]
    .every(Number.isFinite);
  if (!valid) {
    return {
      ...result,
      accepted: false,
      calibration: { valid: false, method: "same-opening-colour-champion-baseline" }
    };
  }
  const relativeScore = 0.5 + rawScore - baselineScore;
  const relativeRedScore = 0.5 + rawRedScore - baselineRedScore;
  const relativeGreenScore = 0.5 + rawGreenScore - baselineGreenScore;
  const accepted = Boolean(
    Number(result?.games) >= MIN_TUNING_ARENA_GAMES &&
    relativeScore >= TUNING_ACCEPT_SCORE &&
    relativeRedScore >= TUNING_ACCEPT_SCORE &&
    relativeGreenScore >= TUNING_ACCEPT_SCORE
  );
  return {
    ...result,
    accepted,
    calibration: {
      valid: true,
      method: "same-opening-colour-champion-baseline",
      baselineScore,
      baselineRedScore,
      baselineGreenScore,
      relativeScore,
      relativeRedScore,
      relativeGreenScore,
      improvement: relativeScore - 0.5,
      redImprovement: relativeRedScore - 0.5,
      greenImprovement: relativeGreenScore - 0.5
    }
  };
}

// v28: combine a candidate's first arena with its borderline rematch (fresh
// opening seeds) into one 64+32 result; the champion baseline is merged the
// same way so the relative score keeps its meaning at 96 games.
export function mergeTuningArenaResults(first, second) {
  if (!first) return second ?? null;
  if (!second) return first;
  const sum = (a, b) => (Number(a) || 0) + (Number(b) || 0);
  const games = sum(first.games, second.games);
  const points = sum(first.points, second.points);
  const redGames = sum(first.redGames, second.redGames);
  const greenGames = sum(first.greenGames, second.greenGames);
  const redPoints = sum(first.redPoints, second.redPoints);
  const greenPoints = sum(first.greenPoints, second.greenPoints);
  const searchMoves = sum(first.searchMoves, second.searchMoves);
  const searchNodes = sum(first.searchNodes, second.searchNodes);
  const elapsedMs = Math.max(1, sum(first.elapsedMs, second.elapsedMs));
  const totalPlies = sum(first.totalPlies, second.totalPlies);
  const score = games ? points / games : 0;
  const redScore = redGames ? redPoints / redGames : 0;
  const greenScore = greenGames ? greenPoints / greenGames : 0;
  const searchDepthSum =
    (Number(first.averageSearchDepth) || 0) * (Number(first.searchMoves) || 0) +
    (Number(second.averageSearchDepth) || 0) * (Number(second.searchMoves) || 0);
  return {
    ...first,
    games,
    points,
    wins: sum(first.wins, second.wins),
    draws: sum(first.draws, second.draws),
    losses: sum(first.losses, second.losses),
    score,
    redPoints,
    greenPoints,
    redGames,
    greenGames,
    redScore,
    greenScore,
    redWins: sum(first.redWins, second.redWins),
    greenWins: sum(first.greenWins, second.greenWins),
    openingPairs: sum(first.openingPairs, second.openingPairs),
    openingSeeds: [...(first.openingSeeds ?? []), ...(second.openingSeeds ?? [])],
    adjudicatedGames: sum(first.adjudicatedGames, second.adjudicatedGames),
    totalPlies,
    averagePlies: games ? totalPlies / games : 0,
    searchNodes,
    searchMoves,
    averageSearchDepth: searchMoves ? searchDepthSum / searchMoves : 0,
    maximumSearchDepth: Math.max(Number(first.maximumSearchDepth) || 0, Number(second.maximumSearchDepth) || 0),
    elapsedMs,
    nodesPerSecond: searchNodes * 1000 / elapsedMs,
    scoreInterval: scoreConfidenceInterval(score, games),
    redScoreInterval: scoreConfidenceInterval(redScore, redGames),
    greenScoreInterval: scoreConfidenceInterval(greenScore, greenGames),
    colorScoreGap: Math.abs(redScore - greenScore),
    leafReplay: [],
    leafReplaySamples: 0,
    accepted: Boolean(
      games >= MIN_TUNING_ARENA_GAMES &&
      score >= TUNING_ACCEPT_SCORE &&
      redScore >= TUNING_ACCEPT_SCORE &&
      greenScore >= TUNING_ACCEPT_SCORE
    ),
    rematch: {
      games: Number(second.games) || 0,
      openingSeedBase: second.openingSeedBase ?? null
    }
  };
}

// v28: a calibrated candidate earns a rematch only when it missed promotion
// narrowly — every relative score within the 0.55 floor of the 0.58 line — so
// extra games settle statistical near-misses instead of lowering the bar for
// clearly weaker candidates.
export function isTuningRematchEligible(result) {
  const calibration = result?.calibration;
  if (!calibration || calibration.valid !== true || result?.accepted) return false;
  const scores = [
    Number(calibration.relativeScore),
    Number(calibration.relativeRedScore),
    Number(calibration.relativeGreenScore)
  ];
  return scores.every((score) => Number.isFinite(score) && score >= TUNING_REMATCH_FLOOR);
}

export function applyTuningTournamentResults(model, results = [], options = {}) {
  const normalized = normalizeModel(model);
  const valid = results.filter((result) => result && Number(result.games) > 0);
  if (!valid.length) {
    return { model: normalized, result: null };
  }

  const best = [...valid].sort(compareTuningResults)[0];
  const aggregate = valid.reduce((total, result) => {
    total.games += Number(result.games) || 0;
    total.redWins += Number(result.redWins) || 0;
    total.greenWins += Number(result.greenWins) || 0;
    total.draws += Number(result.draws) || 0;
    total.adjudicatedGames += Number(result.adjudicatedGames) || 0;
    total.totalPlies += Number(result.totalPlies) || 0;
    total.searchNodes += Number(result.searchNodes) || 0;
    total.searchMoves += Number(result.searchMoves) || 0;
    total.searchDepthSum += (Number(result.averageSearchDepth) || 0) * (Number(result.searchMoves) || 0);
    total.maximumSearchDepth = Math.max(total.maximumSearchDepth, Number(result.maximumSearchDepth) || 0);
    total.candidateElapsedMs += Number(result.elapsedMs) || 0;
    return total;
  }, {
    games: 0,
    redWins: 0,
    greenWins: 0,
    draws: 0,
    adjudicatedGames: 0,
    totalPlies: 0,
    searchNodes: 0,
    searchMoves: 0,
    searchDepthSum: 0,
    maximumSearchDepth: 0,
    candidateElapsedMs: 0
  });

  const tuning = normalized.tuning;
  tuning.rounds += valid.length;
  tuning.games += aggregate.games;
  tuning.redWins += aggregate.redWins;
  tuning.greenWins += aggregate.greenWins;
  tuning.draws += aggregate.draws;
  tuning.adjudicatedGames += aggregate.adjudicatedGames;
  tuning.totalPlies += aggregate.totalPlies;
  tuning.totalSearchNodes += aggregate.searchNodes;
  tuning.lastScore = Number(best.score) || 0;
  tuning.lastRedScore = Number(best.redScore) || 0;
  tuning.lastGreenScore = Number(best.greenScore) || 0;
  tuning.lastDraws = Number(best.draws) || 0;
  tuning.lastAveragePlies = Number(best.averagePlies) || 0;
  tuning.lastAverageDepth = Number(best.averageSearchDepth) || 0;
  tuning.lastNodesPerSecond = Number(best.nodesPerSecond) || 0;
  tuning.lastScoreInterval = best.scoreInterval ?? { low: 0, high: 1 };
  tuning.lastChanged = Array.isArray(best.changed) ? best.changed.slice(0, 6) : [];

  const currentGeneration = normalized.champion.generation;
  const sameGeneration = Number(best.baseGeneration) === currentGeneration;
  const accepted = Boolean(tuningResultPassesGates(best) && best.candidateWeights && sameGeneration);
  tuning.lastAccepted = accepted;
  if (accepted) {
    const nextGeneration = currentGeneration + 1;
    normalized.weights = normalizeEvaluationWeights(best.candidateWeights);
    normalized.champion = createChampionStats({
      generation: nextGeneration,
      weights: normalized.weights,
      acceptedScore: best.score,
      games: best.games,
      changed: best.changed
    });
    tuning.generation = nextGeneration;
    tuning.accepted += 1;
    tuning.rejected += Math.max(0, valid.length - 1);
  } else {
    tuning.rejected += valid.length;
  }
  tuning.updatedAt = new Date().toISOString();
  normalized.updatedAt = tuning.updatedAt;

  return {
    model: normalized,
    result: {
      ...best,
      accepted,
      tournamentSize: valid.length,
      tournamentExpected: Number(options.expected) || valid.length,
      totalGames: aggregate.games,
      aggregate,
      staleGeneration: !sameGeneration
    }
  };
}

function compareTuningResults(a, b) {
  const acceptedDifference = Number(tuningResultPassesGates(b)) - Number(tuningResultPassesGates(a));
  if (acceptedDifference) return acceptedDifference;
  const aRed = Number(a?.calibration?.relativeRedScore ?? a?.redScore) || 0;
  const aGreen = Number(a?.calibration?.relativeGreenScore ?? a?.greenScore) || 0;
  const bRed = Number(b?.calibration?.relativeRedScore ?? b?.redScore) || 0;
  const bGreen = Number(b?.calibration?.relativeGreenScore ?? b?.greenScore) || 0;
  const aFloor = Math.min(aRed, aGreen);
  const bFloor = Math.min(bRed, bGreen);
  if (aFloor !== bFloor) return bFloor - aFloor;
  return (Number(b?.calibration?.relativeScore ?? b?.score) || 0) - (Number(a?.calibration?.relativeScore ?? a?.score) || 0);
}

function tuningResultPassesGates(result) {
  const games = Number(result?.games) || 0;
  const redGames = Number(result?.redGames) || 0;
  const greenGames = Number(result?.greenGames) || 0;
  const calibration = result?.calibration;
  const score = Number(calibration?.relativeScore ?? result?.score) || 0;
  const redScore = Number(calibration?.relativeRedScore ?? result?.redScore) || 0;
  const greenScore = Number(calibration?.relativeGreenScore ?? result?.greenScore) || 0;
  return Boolean(
    result?.accepted &&
    games >= MIN_TUNING_ARENA_GAMES &&
    games <= MAX_TUNING_ARENA_GAMES &&
    games % 2 === 0 &&
    redGames === greenGames &&
    redGames + greenGames === games &&
    result?.pairedOpenings === true &&
    result?.deterministicArena === true &&
    result?.arenaEngine === "table-alpha-beta" &&
    (!calibration || calibration.valid === true) &&
    score >= TUNING_ACCEPT_SCORE &&
    redScore >= TUNING_ACCEPT_SCORE &&
    greenScore >= TUNING_ACCEPT_SCORE
  );
}

function runEvolutionTrainingChunkWithWeights(normalized, trainer, options = {}) {
  const variant = options.variant ?? trainer?.variant ?? VARIANTS.classic;
  const random = typeof options.random === "function" ? options.random : Math.random;
  const currentTrainer = trainer?.variant === variant ? trainer : createEvolutionTrainer(null, { variant, random });
  const steps = options.steps ?? 3;
  let completedGames = 0;

  for (let i = 0; i < steps; i += 1) {
    if (currentTrainer.state.winner || currentTrainer.ply >= MAX_SELF_PLAY_PLIES) {
      finishTrainingGame(normalized, currentTrainer);
      resetTrainer(currentTrainer, variant, random);
      completedGames += 1;
      continue;
    }

    const side = currentTrainer.state.turn;
    const candidates = getLegalCandidates(currentTrainer.state, side);
    if (candidates.length === 0) {
      finishTrainingGame(normalized, currentTrainer);
      resetTrainer(currentTrainer, variant, random);
      completedGames += 1;
      continue;
    }

    const key = stateSignature(currentTrainer.state);
    const candidate = chooseEvolutionTableMove(currentTrainer.state, candidates, normalized, LEVELS.evolve, {
      training: true,
      random
    }) ?? chooseMctsMove(currentTrainer.state, candidates, normalized, LEVELS.evolve, {
      training: true
    });
    const moveKey = moveSignature(candidate);
    const quality = sampleQuality(candidate);
    currentTrainer.state = simulateCandidate(currentTrainer.state, candidate);
    const bootstrapValue = bootstrapTrainingValue(candidate, currentTrainer.state, side);
    currentTrainer.history.push({
      key,
      move: moveKey,
      side,
      quality
    });
    updateLearnedEntry(normalized.states, key, bootstrapValue, quality);
    updateLearnedEntry(normalized.moves, `${key}>${moveKey}`, bootstrapValue, quality);
    updateTrainingStats(normalized.trainingStats, {
      bootstrapSamples: 1,
      quality
    });
    currentTrainer.ply += 1;
    normalized.plies += 1;
  }

  normalized.updatedAt = new Date().toISOString();
  return {
    model: normalized,
    trainer: currentTrainer,
    completedGames
  };
}

export function getEvolutionSummary(model) {
  const normalized = normalizeModel(model);
  const tuning = normalized.tuning;
  const arenaGames = Number(tuning.games) || 0;
  return {
    games: normalized.games,
    plies: normalized.plies,
    states: Object.keys(normalized.states).length,
    moves: Object.keys(normalized.moves).length,
    weights: normalized.weights,
    champion: normalized.champion,
    tuning,
    arena: {
      redWins: tuning.redWins || 0,
      greenWins: tuning.greenWins || 0,
      draws: tuning.draws || 0,
      adjudicatedGames: tuning.adjudicatedGames || 0,
      redWinRate: arenaGames ? ((tuning.redWins || 0) / arenaGames * 100) : 0,
      greenWinRate: arenaGames ? ((tuning.greenWins || 0) / arenaGames * 100) : 0,
      drawRate: arenaGames ? ((tuning.draws || 0) / arenaGames * 100) : 0,
      adjudicatedRate: arenaGames ? ((tuning.adjudicatedGames || 0) / arenaGames * 100) : 0,
      averagePlies: arenaGames ? (tuning.totalPlies || 0) / arenaGames : 0,
      totalSearchNodes: tuning.totalSearchNodes || 0,
      lastChallengerScore: tuning.lastScore || 0,
      lastScoreInterval: tuning.lastScoreInterval,
      lastAverageDepth: tuning.lastAverageDepth || 0,
      lastNodesPerSecond: tuning.lastNodesPerSecond || 0,
      lastAccepted: tuning.lastAccepted || false
    },
    trainingStats: normalized.trainingStats,
    updatedAt: normalized.updatedAt
  };
}

function mutateEvaluationWeights(baseWeights, options = {}) {
  const weights = normalizeEvaluationWeights(baseWeights);
  const keys = Object.keys(TUNABLE_WEIGHT_RANGES);
  const generation = Number(options.generation) || 0;
  const random = typeof options.random === "function" ? options.random : Math.random;
  const mutationProfile = normalizeMutationProfile(options.mutationProfile);
  const annealedStepScale = Math.max(0.08, 0.22 * Math.pow(0.992, generation));
  const baseStepScale = 0.22;
  const changed = selectLayeredMutationKeys(keys, weights, random, mutationProfile);

  for (const key of changed) {
    const [min, max] = TUNABLE_WEIGHT_RANGES[key];
    const dormantZero = min <= 0 && Number(weights[key]) <= 1e-9;
    const direction = dormantZero ? 1 : random() < 0.5 ? -1 : 1;
    const lateArrivalBoost = NEW_PARAMS_SINCE_V8.has(key) ? 1.55 : 1.0;
    const explorationBoost = PARAM_EXPLORATION_BOOSTS[key] ?? 1.0;
    const globalBoost = generation < TUNING_BOOST_UNTIL_GEN ? TUNING_BOOST_MULTIPLIER : 1.0;
    const defaultStepScale = NON_ANNEALED_SEARCH_PARAMS.has(key) ? baseStepScale : annealedStepScale;
    const stepScale = mutationProfile ? mutationProfile.stepScale : defaultStepScale;
    const effectiveStep = stepScale * lateArrivalBoost * explorationBoost * globalBoost;
    const factor = 1 + direction * (effectiveStep * (0.35 + random() * 0.9));
    const mutationBase = dormantZero ? dormantMutationBase(key, min, max) : weights[key];
    weights[key] = clampNumber(mutationBase * factor, min, max, DEFAULT_POSITIONAL_WEIGHTS[key]);
  }

  return {
    weights,
    changed
  };
}

export function createTuningWeightCandidate(baseWeights, options = {}) {
  return mutateEvaluationWeights(baseWeights, options);
}

function changedWeightKeys(before, after) {
  return Object.keys(TUNABLE_WEIGHT_RANGES)
    .filter((key) => Math.abs((Number(before?.[key]) || 0) - (Number(after?.[key]) || 0)) > 1e-12)
    .slice(0, 6);
}

function dormantMutationBase(key, min, max) {
  const fallback = DEFAULT_POSITIONAL_WEIGHTS[key] ?? (max - min) * 0.5;
  const revivalFloor = Math.max(0.05, fallback * 0.05, (max - min) * 0.02);
  return clampNumber(revivalFloor, min, max, fallback);
}
function normalizeMutationProfile(value) {
  if (!value || typeof value !== "object") return null;
  const phase = value.phase === "explore" ? "explore" : "anneal";
  const minimumKeys = clampMutationInteger(value.minimumKeys, 1, 12, phase === "explore" ? 7 : 4);
  const maximumKeys = clampMutationInteger(value.maximumKeys, minimumKeys, 16, phase === "explore" ? 10 : 6);
  return {
    phase,
    campaignRound: clampMutationInteger(value.campaignRound, 1, 1000000, 1),
    stepScale: clampNumber(value.stepScale, 0.04, 1.2, phase === "explore" ? 0.60 : 0.30),
    minimumKeys,
    maximumKeys
  };
}

function clampMutationInteger(value, min, max, fallback) {
  const numeric = Math.trunc(Number(value));
  return Math.max(min, Math.min(max, Number.isFinite(numeric) ? numeric : fallback));
}

function selectLayeredMutationKeys(keys, weights, random = Math.random, mutationProfile = null) {
  const minimumKeys = mutationProfile?.minimumKeys ?? 3;
  const maximumKeys = mutationProfile?.maximumKeys ?? 5;
  const targetCount = Math.min(
    keys.length,
    minimumKeys + Math.floor(random() * (maximumKeys - minimumKeys + 1))
  );
  const changed = [];
  const topic = randomItem(THEMED_MUTATION_GROUPS, random);
  addMutationKey(changed, CORE_MUTATION_KEYS, keys, random);
  addMutationKey(changed, topic, keys, random);
  addMutationKey(changed, coldMutationPool(keys, weights), keys, random);
  if (targetCount >= 4) addMutationKey(changed, topic, keys, random);

  while (changed.length < targetCount) {
    const pool = random() < 0.65 ? topic : keys;
    if (!addMutationKey(changed, pool, keys, random)) break;
  }
  while (changed.length < Math.min(3, keys.length)) {
    if (!addMutationKey(changed, keys, keys, random)) break;
  }
  return changed.slice(0, targetCount);
}

function coldMutationPool(keys, weights) {
  const nearEdgeKeys = keys.filter((key) => {
    const [min, max] = TUNABLE_WEIGHT_RANGES[key];
    const value = Number(weights[key]);
    if (!Number.isFinite(value)) return false;
    const width = Math.max(0.0001, max - min);
    return (value - min) / width < 0.12 || (max - value) / width < 0.12;
  });
  return [...new Set([...COLD_MUTATION_KEYS, ...nearEdgeKeys])];
}

function addMutationKey(changed, pool, keys, random = Math.random) {
  const choices = pool.filter((key) => keys.includes(key) && !changed.includes(key));
  if (!choices.length) return false;
  changed.push(randomItem(choices, random));
  return true;
}
export function createTuningCandidateModel(weights) {
  const model = createEvolutionModel();
  const normalizedWeights = normalizeEvaluationWeights(weights);
  model.weights = normalizedWeights;
  model.champion = createChampionStats({ weights: normalizedWeights });
  return model;
}

function createPrivateTuningModel(weights) {
  return createTuningCandidateModel(weights);
}

function warmupPrivateTuningModel(model, steps, variant = VARIANTS.classic, random = Math.random) {
  if (!steps) return model;
  const result = runEvolutionTrainingChunk(model, createEvolutionTrainer(null, { variant, random }), {
    steps,
    variant,
    random
  });
  return result.model;
}

export function getEvolutionTrainingConfig() {
  return {
    evolutionVersion: EVOLUTION_VERSION,
    tuningVersion: TUNING_VERSION,
    arenaGames: DEFAULT_TUNING_ARENA_GAMES,
    minimumArenaGames: MIN_TUNING_ARENA_GAMES,
    maximumArenaGames: MAX_TUNING_ARENA_GAMES,
    acceptScore: TUNING_ACCEPT_SCORE,
    sideAcceptScore: TUNING_ACCEPT_SCORE,
    pairedOpenings: true,
    deterministicArena: true,
    arenaEngine: "table-alpha-beta",
    arenaSearch: { ...TUNING_ARENA_LEVEL }
  };
}

export function createTuningArenaSchedule(options = {}) {
  const games = normalizeTuningArenaGames(options.games, options.minimumGames);
  const openingSeedBase = normalizeSeed(options.openingSeedBase ?? 0);
  return Array.from({ length: games }, (_, gameIndex) => {
    const pairIndex = Math.floor(gameIndex / 2);
    return {
      gameIndex,
      pairIndex,
      openingSeed: mixSeed(openingSeedBase, pairIndex + 1),
      challengerSide: gameIndex % 2 === 0 ? "red" : "green"
    };
  });
}

export function createTuningArenaStartState(seed, variant = VARIANTS.classic) {
  return createArenaStartState(seed, variant);
}

export function chooseTuningArenaSearchMove(state, model, options = {}) {
  return withEvaluationWeights(model?.weights, () => chooseTuningArenaMove(state, model, options));
}

function normalizeTuningArenaGames(value, minimumGames = MIN_TUNING_ARENA_GAMES) {
  const minimum = Math.max(2, Math.trunc(Number(minimumGames) || MIN_TUNING_ARENA_GAMES));
  const requested = Math.trunc(Number(value) || DEFAULT_TUNING_ARENA_GAMES);
  const clamped = Math.max(minimum, Math.min(MAX_TUNING_ARENA_GAMES, requested));
  return clamped % 2 === 0 ? clamped : Math.min(MAX_TUNING_ARENA_GAMES, clamped + 1);
}

function normalizeSeed(value) {
  const numeric = Number(value);
  return (Number.isFinite(numeric) ? Math.trunc(numeric) : 0) >>> 0;
}

function mixSeed(seed, salt) {
  let value = (normalizeSeed(seed) ^ normalizeSeed(salt)) >>> 0;
  value = Math.imul(value ^ (value >>> 16), 0x7feb352d);
  value = Math.imul(value ^ (value >>> 15), 0x846ca68b);
  return (value ^ (value >>> 16)) >>> 0;
}

function createSeededRandom(seed) {
  let state = normalizeSeed(seed);
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 0x100000000;
  };
}

function createTuningGameResult(winner, plies, adjudicated, search) {
  return {
    winner,
    plies,
    adjudicated,
    searchNodes: search.searchNodes,
    searchMoves: search.searchMoves,
    searchDepthSum: search.searchDepthSum,
    maximumSearchDepth: search.maximumSearchDepth,
    leafReplay: Array.isArray(search.leafReplay) ? search.leafReplay : []
  };
}

function scoreConfidenceInterval(score, games) {
  if (!games) return { low: 0, high: 1 };
  const z = 1.96;
  const denominator = 1 + (z * z) / games;
  const center = (score + (z * z) / (2 * games)) / denominator;
  const margin = z * Math.sqrt((score * (1 - score) + (z * z) / (4 * games)) / games) / denominator;
  return {
    low: Math.max(0, center - margin),
    high: Math.min(1, center + margin)
  };
}

function evaluateWeightCandidate(baseModel, challengerModel, options = {}) {
  const schedule = createTuningArenaSchedule({
    games: options.games,
    openingSeedBase: options.openingSeedBase,
    minimumGames: options.minimumArenaGames
  });
  const maxPlies = Math.max(30, Math.trunc(options.maxPlies ?? 72));
  const startedAt = Date.now();
  let challengerPoints = 0;
  let played = 0;
  let challengerRedPoints = 0;
  let challengerGreenPoints = 0;
  let challengerRedGames = 0;
  let challengerGreenGames = 0;
  let redWins = 0;
  let greenWins = 0;
  let draws = 0;
  let challengerWins = 0;
  let challengerLosses = 0;
  let adjudicatedGames = 0;
  let totalPlies = 0;
  let searchNodes = 0;
  let searchMoves = 0;
  let searchDepthSum = 0;
  let maximumSearchDepth = 0;
  const leafReplay = [];

  for (const match of schedule) {
    const challengerSide = match.challengerSide;
    const redModel = challengerSide === "red" ? challengerModel : baseModel;
    const greenModel = challengerSide === "green" ? challengerModel : baseModel;
    const game = playTuningGame(
      redModel,
      greenModel,
      maxPlies,
      match.openingSeed,
      options.variant ?? VARIANTS.classic,
      {
        searchStateMode: options.searchStateMode,
        collectLeafReplay: options.collectLeafReplay === true
      }
    );
    const winner = game.winner;
    if (winner === "red") redWins += 1;
    else if (winner === "green") greenWins += 1;
    else draws += 1;
    if (winner === challengerSide) challengerWins += 1;
    else if (winner !== "draw") challengerLosses += 1;
    const points = winner === "draw" ? 0.5 : winner === challengerSide ? 1 : 0;
    challengerPoints += points;
    if (challengerSide === "red") {
      challengerRedPoints += points;
      challengerRedGames += 1;
    } else {
      challengerGreenPoints += points;
      challengerGreenGames += 1;
    }
    adjudicatedGames += game.adjudicated ? 1 : 0;
    totalPlies += game.plies;
    searchNodes += game.searchNodes;
    searchMoves += game.searchMoves;
    searchDepthSum += game.searchDepthSum;
    maximumSearchDepth = Math.max(maximumSearchDepth, game.maximumSearchDepth);
    if (game.leafReplay.length && leafReplay.length < MAX_TUNING_LEAF_REPLAY_RETURN) {
      leafReplay.push(...game.leafReplay.slice(0, MAX_TUNING_LEAF_REPLAY_RETURN - leafReplay.length));
    }
    played += 1;
    if (typeof options.onProgress === "function" && (played % 2 === 0 || played === schedule.length)) {
      options.onProgress({
        played,
        games: schedule.length,
        pairsCompleted: Math.floor(played / 2),
        challengerPoints,
        redPoints: challengerRedPoints,
        greenPoints: challengerGreenPoints,
        elapsedMs: Date.now() - startedAt
      });
    }
  }

  const elapsedMs = Math.max(1, Date.now() - startedAt);
  const score = played ? challengerPoints / played : 0;
  const redScore = challengerRedGames ? challengerRedPoints / challengerRedGames : 0;
  const greenScore = challengerGreenGames ? challengerGreenPoints / challengerGreenGames : 0;
  return {
    games: played,
    points: challengerPoints,
    wins: challengerWins,
    draws,
    losses: challengerLosses,
    score,
    redPoints: challengerRedPoints,
    greenPoints: challengerGreenPoints,
    redGames: challengerRedGames,
    greenGames: challengerGreenGames,
    redScore,
    greenScore,
    redWins,
    greenWins,
    openingPairs: schedule.length / 2,
    openingSeeds: schedule.filter((match) => match.challengerSide === "red").map((match) => match.openingSeed),
    pairedOpenings: true,
    deterministicArena: true,
    arenaEngine: "table-alpha-beta",
    adjudicatedGames,
    totalPlies,
    averagePlies: played ? totalPlies / played : 0,
    searchNodes,
    searchMoves,
    averageSearchDepth: searchMoves ? searchDepthSum / searchMoves : 0,
    maximumSearchDepth,
    elapsedMs,
    nodesPerSecond: searchNodes * 1000 / elapsedMs,
    scoreInterval: scoreConfidenceInterval(score, played),
    redScoreInterval: scoreConfidenceInterval(redScore, challengerRedGames),
    greenScoreInterval: scoreConfidenceInterval(greenScore, challengerGreenGames),
    colorScoreGap: Math.abs(redScore - greenScore),
    leafReplay,
    leafReplaySamples: leafReplay.length,
    searchStateMode: options.searchStateMode === "make-unmake" ? "make-unmake" : "clone"
  };
}

function playTuningGame(redModel, greenModel, maxPlies, openingSeed = 0, variant = VARIANTS.classic, options = {}) {
  let current = createArenaStartState(openingSeed, variant);
  let searchNodes = 0;
  let searchMoves = 0;
  let searchDepthSum = 0;
  let maximumSearchDepth = 0;
  const pendingLeafSamples = [];
  for (let ply = 0; ply < maxPlies; ply += 1) {
    if (current.winner) {
      return createTuningGameResult(current.winner, ply, false, {
        searchNodes,
        searchMoves,
        searchDepthSum,
        maximumSearchDepth,
        leafReplay: labelTuningLeafSamples(pendingLeafSamples, current.winner)
      });
    }
    const side = current.turn;
    const model = side === "red" ? redModel : greenModel;
    const shouldSampleLeaf = Boolean(
      options.collectLeafReplay &&
      ply % TUNING_LEAF_SAMPLE_PLY_INTERVAL === openingSeed % TUNING_LEAF_SAMPLE_PLY_INTERVAL
    );
    const candidate = withEvaluationWeights(model.weights, () => {
      return chooseTuningArenaMove(current, model, {
        searchStateMode: options.searchStateMode,
        leafSampleSink: shouldSampleLeaf ? (sample) => pendingLeafSamples.push(sample) : null,
        leafSampleStride: TUNING_LEAF_SAMPLE_STRIDE,
        leafSampleLimit: TUNING_LEAF_SAMPLES_PER_SEARCH
      });
    });
    if (!candidate) {
      return createTuningGameResult(materialWinner(current), ply, true, {
        searchNodes,
        searchMoves,
        searchDepthSum,
        maximumSearchDepth,
        leafReplay: labelTuningLeafSamples(pendingLeafSamples, materialWinner(current))
      });
    }
    const engine = candidate.engine;
    if (engine?.type === "table-alpha-beta") {
      const depth = Math.max(0, Number(engine.depth) || 0);
      searchNodes += Math.max(0, Number(engine.nodes) || 0);
      searchMoves += 1;
      searchDepthSum += depth;
      maximumSearchDepth = Math.max(maximumSearchDepth, depth);
    }
    current = simulateCandidate(current, candidate);
  }
  return createTuningGameResult(materialWinner(current), maxPlies, true, {
    searchNodes,
    searchMoves,
    searchDepthSum,
    maximumSearchDepth,
    leafReplay: labelTuningLeafSamples(pendingLeafSamples, materialWinner(current))
  });
}

function labelTuningLeafSamples(samples, winner) {
  return samples.map((sample) => ({
    features: Array.from(sample.features ?? []),
    target: winner === "draw" ? 0 : winner === sample.perspective ? 1 : -1,
    perspective: sample.perspective,
    teacherScore: Number(sample.score) || 0,
    ply: Number(sample.ply) || 0
  }));
}

// Shared initial state for all training modes (self-play, tuning arena).
// Red's first move is randomised among centre pawn advances, knight moves,
// and advisor moves to ensure broad opening variety.
function createTrainingInitialState(variant = VARIANTS.classic, random = Math.random) {
  const state = variant === VARIANTS.darkReveal ? createDarkRevealState({ random }) : createInitialState();
  if (state.variant === VARIANTS.darkReveal) return state;
  const centerCols = new Set([4, 5, 6, 7]);
  const candidates = getLegalCandidates(state, "red")
    .filter((candidate) => !capturedPiece(candidate, state) && ["pawn", "knight", "advisor"].includes(candidate.piece.type))
    .filter((candidate) => {
      if (candidate.piece.type === "pawn") {
        return centerCols.has(candidate.piece.c) && centerCols.has(candidate.move.to.c);
      }
      return true;
    });
  if (!candidates.length) return state;
  return simulateCandidate(state, candidates[Math.floor(random() * candidates.length)]);
}

function createArenaStartState(seed, variant = VARIANTS.classic) {
  return createTrainingInitialState(variant, createSeededRandom(seed));
}

function chooseTuningArenaMove(state, model, options = {}) {
  const candidates = getLegalCandidates(state, state.turn);
  if (!candidates.length) return null;
  return chooseEvolutionTableMove(state, candidates, model, TUNING_ARENA_LEVEL, {
    training: false,
    timeMs: options.timeMs ?? TUNING_ARENA_TIME_MS,
    searchStateMode: options.searchStateMode,
    leafSampleSink: options.leafSampleSink,
    leafSampleStride: options.leafSampleStride,
    leafSampleLimit: options.leafSampleLimit
  });
}

function materialWinner(state) {
  const red = materialScore(state, "red");
  const green = materialScore(state, "green");
  if (Math.abs(red - green) <= PIECE_VALUES.pawn * 1.5) return "draw";
  return red > green ? "red" : "green";
}

function materialScore(state, side) {
  return state.pieces
    .filter((piece) => piece.side === side && piece.type !== "king")
    .reduce((sum, piece) => sum + exchangePieceValue(piece), 0);
}

export function getLegalCandidates(state, side) {
  const turnState = { ...state, turn: side };
  return turnState.pieces
    .filter((piece) => piece.side === side)
    .flatMap((piece) =>
      getLegalMoves(piece, turnState).map((move) => ({
        piece,
        move
      }))
    )
    .filter((candidate) => !isAiForbiddenDarkKingMove(candidate, turnState));
}

function isAiForbiddenDarkKingMove(candidate, state) {
  return Boolean(
    state.variant === VARIANTS.darkReveal &&
    candidate?.piece?.hidden &&
    candidate.piece.royalRole === "darkKing" &&
    candidate.piece.type !== "king"
  );
}

function chooseEvolutionTableMove(state, candidates, model, config, options = {}) {
  const training = Boolean(options.training);
  const random = typeof options.random === "function" ? options.random : Math.random;
  const weights = normalizeEvaluationWeights(model?.champion?.weights ?? model?.weights ?? currentWeights());
  if (training && random() < 0.08) {
    return randomItem(orderCandidates(candidates, state).slice(0, Math.min(6, candidates.length)), random);
  }

  const selected = chooseTableEngineMove(state, {
    maxDepth: config.depth,
    nodeBudget: training ? Math.min(config.nodeBudget ?? 120000, 120000) : config.nodeBudget,
    timeMs: Math.max(80, Number(options.timeMs) || 8000),
    qDepth: config.qDepth,
    qBranchLimit: training ? Math.min(config.qBranchLimit ?? 12, 8) : config.qBranchLimit,
    rootSearchLimit: config.branchLimit,
    searchBranchLimit: config.searchBranchLimit,
    weights,
    moveBias: createEvolutionMoveBias(model, weights),
    transpositionNamespace: options.transpositionNamespace === null
      ? null
      : options.transpositionNamespace ?? evolutionTranspositionNamespace(model, weights),
    searchStateMode: options.searchStateMode,
    leafSampleSink: options.leafSampleSink,
    leafSampleStride: options.leafSampleStride,
    leafSampleLimit: options.leafSampleLimit
  });

  if (!selected) return null;
  return {
    ...selected,
    learnedScore: learnedMoveValue(model, stateSignature(state), selected, state.turn)
  };
}

function evolutionTranspositionNamespace(model, weights) {
  const weightKey = Object.keys(weights)
    .sort()
    .map((key) => `${key}:${Number(weights[key]).toPrecision(8)}`)
    .join(",");
  return `evolution:${model?.updatedAt ?? "new"}:${Number(model?.plies) || 0}:${weightKey}`;
}

function createEvolutionMoveBias(model, weights) {
  return (candidate, currentState) => {
    const key = stateSignature(currentState);
    const victim = capturedPiece(candidate, currentState);
    const learnedMove = learnedMoveValue(model, key, candidate, currentState.turn);
    const learnedState = learnedStateValue(model, key);
    const minorPawnDrag =
      isMinorPawnCapture(candidate, victim) && (currentState.moveLog?.length ?? 0) < 42 ? weights.minorPawnDrag : 0;
    const learnedScale = minorPawnDrag ? 0.25 : 1;
    return learnedMove * weights.tableLearnedMove * learnedScale + learnedState * weights.tableLearnedState - minorPawnDrag;
  };
}

function chooseAlphaBetaMove(state, candidates, config) {
  const context = createSearchContext(config);
  let best = orderCandidates(candidates, state, context)[0] ?? null;
  let bestScore = -Infinity;

  for (let depth = 1; depth <= Math.max(1, config.depth); depth += 1) {
    const ordered = orderCandidates(candidates, state, context, best ? moveSignature(best) : null).slice(0, config.branchLimit);
    let depthBest = best;
    let depthBestScore = -Infinity;
    let alpha = -CHECKMATE_SCORE;
    const beta = CHECKMATE_SCORE;

    for (const candidate of ordered) {
      const score =
        -negamaxSearch(simulateCandidate(state, candidate), depth - 1, -beta, -alpha, config, context) +
        estimateMove(candidate, state) * 0.01 +
        Math.random() * config.noise;
      if (context.stopped) break;
      if (!depthBest || score > depthBestScore) {
        depthBest = candidate;
        depthBestScore = score;
      }
      alpha = Math.max(alpha, score);
    }

    if (context.stopped) break;
    best = depthBest;
    bestScore = depthBestScore;
    context.previousBest = best ? moveSignature(best) : null;
  }

  if (!best) return null;
  return {
    ...best,
    searchScore: bestScore + Math.random() * config.noise
  };
}

function createSearchContext(config) {
  return {
    nodes: 0,
    nodeBudget: config.nodeBudget ?? 6000,
    stopped: false,
    transpositions: new Map(),
    history: new Map(),
    previousBest: null
  };
}

function negamaxSearch(state, depth, alpha, beta, config, context) {
  context.nodes += 1;
  if (context.nodes > context.nodeBudget) {
    context.stopped = true;
    return evaluateState(state, state.turn);
  }
  if (state.winner) return evaluateState(state, state.turn);
  if (depth <= 0) return quiescenceSearch(state, alpha, beta, config, context, config.qDepth ?? 2);

  const originalAlpha = alpha;
  const key = stateSignature(state);
  const ttEntry = context.transpositions.get(key);
  if (ttEntry && ttEntry.depth >= depth) {
    if (ttEntry.flag === TRANSPOSITION_EXACT) return ttEntry.score;
    if (ttEntry.flag === TRANSPOSITION_LOWER) alpha = Math.max(alpha, ttEntry.score);
    if (ttEntry.flag === TRANSPOSITION_UPPER) beta = Math.min(beta, ttEntry.score);
    if (alpha >= beta) return ttEntry.score;
  }

  const candidates = orderCandidates(
    getLegalCandidates(state, state.turn),
    state,
    context,
    ttEntry?.bestMove ?? null
  ).slice(0, config.branchLimit);
  if (candidates.length === 0) return evaluateState(state, state.turn);

  let bestScore = -CHECKMATE_SCORE;
  let bestMove = null;
  for (const candidate of candidates) {
    const score = -negamaxSearch(simulateCandidate(state, candidate), depth - 1, -beta, -alpha, config, context);
    if (context.stopped) return score;
    if (score > bestScore) {
      bestScore = score;
      bestMove = candidate;
    }
    alpha = Math.max(alpha, score);
    if (alpha >= beta) {
      rememberHistory(context, candidate, depth);
      break;
    }
  }

  const flag =
    bestScore <= originalAlpha
      ? TRANSPOSITION_UPPER
      : bestScore >= beta
        ? TRANSPOSITION_LOWER
        : TRANSPOSITION_EXACT;
  storeTransposition(context, key, {
    depth,
    score: bestScore,
    flag,
    bestMove: bestMove ? moveSignature(bestMove) : null
  });
  return bestScore;
}

function quiescenceSearch(state, alpha, beta, config, context, depth) {
  context.nodes += 1;
  if (context.nodes > context.nodeBudget) {
    context.stopped = true;
    return evaluateState(state, state.turn);
  }
  const standPat = evaluateState(state, state.turn);
  if (standPat >= beta) return beta;
  alpha = Math.max(alpha, standPat);
  if (depth <= 0 || state.winner) return alpha;

  const noisyMoves = orderCandidates(
    getLegalCandidates(state, state.turn).filter((candidate) => isNoisyMove(candidate, state)),
    state,
    context
  ).slice(0, config.qBranchLimit ?? 12);

  for (const candidate of noisyMoves) {
    const score = -quiescenceSearch(simulateCandidate(state, candidate), -beta, -alpha, config, context, depth - 1);
    if (context.stopped) return score;
    if (score >= beta) {
      rememberHistory(context, candidate, 1);
      return beta;
    }
    alpha = Math.max(alpha, score);
  }
  return alpha;
}

function storeTransposition(context, key, entry) {
  if (context.transpositions.size > MAX_TRANSPOSITION_ENTRIES) {
    context.transpositions.delete(context.transpositions.keys().next().value);
  }
  context.transpositions.set(key, entry);
}

function rememberHistory(context, candidate, depth) {
  const key = moveSignature(candidate);
  context.history.set(key, (context.history.get(key) ?? 0) + depth * depth);
}

function simulateCandidate(state, candidate) {
  let next = applyMoveToState(state, candidate.piece, candidate.move);
  if (next.pendingPromotion) {
    next = promotePawn(next, {
      side: candidate.piece.side,
      type: "queen"
    });
  }
  return next;
}

function chooseMctsMove(state, candidates, model, config, options = {}) {
  const rootKey = stateSignature(state);
  const side = state.turn;
  const stats = new Map();
  const iterations = options.training ? 8 : config.mctsIterations;
  const ordered = orderCandidates(candidates, state).slice(0, config.branchLimit);

  for (const candidate of ordered) {
    stats.set(moveSignature(candidate), {
      candidate,
      visits: 0,
      value: 0,
      prior: learnedMoveValue(model, rootKey, candidate, side) * 0.45 + estimateMove(candidate, state) / 1500
    });
  }

  for (let i = 0; i < iterations; i += 1) {
    const selected = selectMctsCandidate([...stats.values()], i + 1);
    const next = simulateCandidate(state, selected.candidate);
    const value = rolloutValue(next, side, model, config.rolloutDepth);
    selected.visits += 1;
    selected.value += value;
  }

  return [...stats.values()].sort((a, b) => {
    const aScore = a.visits ? a.value / a.visits : -Infinity;
    const bScore = b.visits ? b.value / b.visits : -Infinity;
    if (bScore !== aScore) return bScore - aScore;
    return b.visits - a.visits;
  })[0]?.candidate ?? randomItem(candidates);
}

function selectMctsCandidate(nodes, totalVisits) {
  let best = nodes[0];
  let bestScore = -Infinity;
  for (const node of nodes) {
    const exploitation = node.visits ? node.value / node.visits : 0;
    const exploration = 1.25 * Math.sqrt(Math.log(totalVisits + 1) / (node.visits + 1));
    const score = exploitation + exploration + node.prior + Math.random() * 0.015;
    if (score > bestScore) {
      best = node;
      bestScore = score;
    }
  }
  return best;
}

function rolloutValue(state, perspective, model, depth) {
  let current = state;
  for (let ply = 0; ply < depth; ply += 1) {
    if (current.winner) return terminalValue(current, perspective);
    const candidates = getLegalCandidates(current, current.turn);
    if (candidates.length === 0) return evaluateState(current, perspective) / 5000;
    current = simulateCandidate(current, selectRolloutCandidate(current, candidates, model));
  }
  const context = createSearchContext({
    nodeBudget: 900,
    qDepth: 2,
    qBranchLimit: 10
  });
  const sideToMoveScore = quiescenceSearch(current, -CHECKMATE_SCORE, CHECKMATE_SCORE, LEVELS.evolve, context, 2);
  const perspectiveScore = current.turn === perspective ? sideToMoveScore : -sideToMoveScore;
  return clampValue(perspectiveScore / 5000 + learnedStateValue(model, stateSignature(current), perspective));
}

function selectRolloutCandidate(state, candidates, model) {
  const key = stateSignature(state);
  const ordered = orderCandidates(candidates, state).slice(0, 12);
  let best = ordered[0] ?? candidates[0];
  let bestScore = -Infinity;
  for (const candidate of ordered) {
    const score =
      estimateMove(candidate, state) / 900 +
      learnedMoveValue(model, key, candidate, state.turn) * 0.35 +
      Math.random() * 0.45;
    if (score > bestScore) {
      best = candidate;
      bestScore = score;
    }
  }
  return best;
}

function terminalValue(state, perspective) {
  if (state.winner === "draw") return 0;
  return state.winner === perspective ? 1 : -1;
}

function finishTrainingGame(model, trainer) {
  const winner = trainer.state.winner ?? "draw";
  for (const item of trainer.history) {
    const value = winner === "draw" ? 0 : winner === item.side ? 1 : -1;
    const weight = (winner === "draw" ? 0.75 : 1.35) * (Number(item.quality) || 1);
    updateLearnedEntry(model.states, item.key, value, weight);
    updateLearnedEntry(model.moves, `${item.key}>${item.move}`, value, weight);
    updateTrainingStats(model.trainingStats, {
      terminalSamples: 1,
      quality: weight
    });
  }
  model.games += 1;
}

function resetTrainer(trainer, variant = trainer?.variant ?? VARIANTS.classic, random = Math.random) {
  trainer.variant = variant;
  trainer.state = createTrainingInitialState(variant, random);
  trainer.history = [];
  trainer.ply = 0;
}

// --- 对局质量筛选（quality gate）---
// 背景：学习表 states/moves 是跨版本累积的，旧浅层纯参数网络时期的对局
// 会和新样本平权平均，稀释甚至污染当前走子指导。
// 写入侧：quality < 阈值的样本整体降权，只保留微弱投票权。
// 读取侧：以高质量子桶（hiN/hiW）为主导，全量均值做平滑先验；
//          没有高质量记录的条目（存量旧数据或纯低质量样本）按未验证来源打折。
const LEARNED_QUALITY_THRESHOLD = 1.0;
const LEARNED_LOW_QUALITY_SCALE = 0.35;
const LEARNED_HIGH_BLEND = 0.7;
const LEARNED_UNVERIFIED_SCALE = 0.6;

function updateLearnedEntry(table, key, value, weight = 1) {
  const entry = table[key] ?? { n: 0, w: 0, q: 0, hiN: 0, hiW: 0 };
  const rawWeight = clampNumber(Number(weight), 0.15, 3.0, 1);
  const sampleWeight = clampNumber(
    rawWeight < LEARNED_QUALITY_THRESHOLD ? rawWeight * LEARNED_LOW_QUALITY_SCALE : rawWeight,
    0.05,
    3.0,
    1
  );
  const clampedValue = clampValue(value);
  entry.n += sampleWeight;
  entry.w += clampedValue * sampleWeight;
  entry.q = (Number(entry.q) || 0) + sampleWeight;
  if (rawWeight >= LEARNED_QUALITY_THRESHOLD) {
    entry.hiN = (Number(entry.hiN) || 0) + sampleWeight;
    entry.hiW = (Number(entry.hiW) || 0) + clampedValue * sampleWeight;
  }
  table[key] = entry;
}

function learnedEntryValue(entry) {
  if (!entry || !(Number(entry.n) > 0)) return 0;
  const allValue = entry.w / entry.n;
  const hiN = Number(entry.hiN) || 0;
  if (hiN <= 0) {
    return clampValue(allValue * LEARNED_UNVERIFIED_SCALE);
  }
  const hiValue = (Number(entry.hiW) || 0) / hiN;
  return clampValue(LEARNED_HIGH_BLEND * hiValue + (1 - LEARNED_HIGH_BLEND) * allValue);
}

function sampleQuality(candidate) {
  const depth = Number(candidate?.engine?.depth) || 0;
  const nodes = Number(candidate?.engine?.nodes) || 0;
  const depthQuality = depth <= 0 ? 0.55 : depth === 1 ? 0.9 : 1.15;
  const nodeQuality = Math.min(0.25, Math.log10(Math.max(1, nodes)) * 0.04);
  const score = Number(candidate?.searchScore);
  const scoreQuality = Number.isFinite(score) ? 0.1 : 0;
  return clampNumber(depthQuality + nodeQuality + scoreQuality, 0.35, 1.5, 0.8);
}

function bootstrapTrainingValue(candidate, nextState, side) {
  const searchScore = Number(candidate?.searchScore);
  const searchValue = Number.isFinite(searchScore) ? clampValue(searchScore / 5000) : 0;
  const leafValue = clampValue(evaluateTablePosition(nextState, side, currentWeights()) / 5000);
  if (!Number.isFinite(searchScore)) return leafValue;
  return clampValue(searchValue * 0.62 + leafValue * 0.38);
}

function updateTrainingStats(stats, delta) {
  if (!stats) return;
  stats.samples += Number(delta.bootstrapSamples || delta.terminalSamples || 0);
  stats.bootstrapSamples += Number(delta.bootstrapSamples) || 0;
  stats.terminalSamples += Number(delta.terminalSamples) || 0;
  stats.qualitySum += Number(delta.quality) || 0;
  stats.updatedAt = new Date().toISOString();
}

function learnedStateValue(model, key) {
  return learnedEntryValue(model.states[key]);
}

function learnedMoveValue(model, rootKey, candidate, side) {
  const entry = model.moves[`${rootKey}>${moveSignature(candidate)}`];
  if (!entry || !(Number(entry.n) > 0)) return 0;
  return learnedEntryValue(entry) * (side === candidate.piece.side ? 1 : -1);
}

function evaluateState(state, perspective) {
  if (state.winner === "draw") return 0;
  if (state.winner === perspective) return CHECKMATE_SCORE;
  if (state.winner === opponent(perspective)) return -CHECKMATE_SCORE;

  const tables = buildControlTables(state);
  let score = 0;
  for (const piece of state.pieces) {
    const sign = piece.side === perspective ? 1 : -1;
    score += sign * exchangePieceValue(piece);
    score += sign * positionalBonus(piece, state, tables);
  }

  score += controlTableScore(state, perspective, tables);
  score += kingSafetyScore(state, perspective, tables);
  score += threatScore(state, perspective, tables);
  score += exchangeSafetyScore(state, perspective, tables);
  const perspectiveMap = buildValueMaps(state, perspective, tables);
  const enemyMap = buildValueMaps(state, opponent(perspective), tables);
  score += valueMapStaticScore(perspectiveMap) - valueMapStaticScore(enemyMap);
  if (isKingInCheck(opponent(perspective), state)) score += checkingPositionScore(state, perspective, tables);
  if (isKingInCheck(perspective, state)) score -= 65;
  score += openingBalanceScore(state, perspective);
  score += repetitionPenalty(state, perspective);
  return score;
}

function positionalBonus(piece, state, tables) {
  const centerDistance = Math.abs(piece.c - 5.5) + Math.abs(piece.r - 5.5);
  const centerBonus = Math.max(0, 10 - centerDistance) * 2;
  const mobility = attackCells(piece, state).length;
  const controlBalance = controlAt(tables, piece.side, piece.c, piece.r) - controlAt(tables, opponent(piece.side), piece.c, piece.r);

  if (piece.type === "pawn") {
    const progress = piece.side === "red" ? piece.r - SIDES[piece.side].pawnRow : SIDES[piece.side].pawnRow - piece.r;
    const enemyHalfBonus = isInEnemyHalf(piece) ? 28 : 0;
    const promotionRow = SIDES[piece.side].homeRow + SIDES[piece.side].dir * 9;
    const promotionDistance = Math.abs(promotionRow - piece.r);
    const earlyScale = (state.moveLog?.length ?? 0) < 14 ? 0.55 : 1;
    const capped = Math.min(progress, 3);
    const extra = Math.max(0, progress - 3);
    const initialLeap = initialPawnLeapProgress(piece, state);
    const leapBonus = initialLeap >= 2 && (state.moveLog?.length ?? 0) < 18
      ? ((initialLeap - 1) * 22 + Math.max(0, initialLeap - 2) * 16) * earlyScale * currentWeights().openingPawnLeap
      : 0;
    return (capped * 7 + extra * 12) * earlyScale + leapBonus + enemyHalfBonus + centerBonus * 0.75 + Math.max(0, 9 - promotionDistance) * 4 + controlBalance * 1.6;
  }

  if (piece.type === "king") {
    return centerBonus * 0.25 - Math.max(0, -controlBalance) * 12;
  }

  if (piece.type === "advisor") {
    const ownKing = findKing(state, piece.side);
    const guardBonus = ownKing ? Math.max(0, 6 - hexDistance(piece, ownKing)) * 7 : 0;
    return centerBonus + mobility * 1.5 + guardBonus + controlBalance * 1.5 + developmentBonus(piece, state);
  }

  if (piece.type === "rook") {
    return centerBonus * 1.2 + mobility * 2.4 + controlBalance * 1.2;
  }

  if (piece.type === "queen") {
    return centerBonus * 1.1 + mobility * 1.5 - Math.max(0, -controlBalance) * 8;
  }

  return centerBonus * 1.6 + mobility * 2 + controlBalance * 1.4 + developmentBonus(piece, state);
}

function buildControlTables(state) {
  const tables = {
    red: createBoardTable(0),
    green: createBoardTable(0),
    redWeighted: createBoardTable(0),
    greenWeighted: createBoardTable(0),
    redAttackers: createBoardTable(null),
    greenAttackers: createBoardTable(null)
  };

  for (const piece of state.pieces) {
    const attacks = attackCells(piece, state);
    for (const target of attacks) {
      const controlTable = tables[piece.side];
      const weightedTable = tables[`${piece.side}Weighted`];
      const attackerTable = tables[`${piece.side}Attackers`];
      controlTable[target.c][target.r] += 1;
      weightedTable[target.c][target.r] += lowPieceControlWeight(piece);
      if (!attackerTable[target.c][target.r]) attackerTable[target.c][target.r] = [];
      attackerTable[target.c][target.r].push(piece);
    }
  }

  return tables;
}

function createBoardTable(initialValue) {
  return Array.from({ length: BOARD_SIZE + 1 }, () =>
    Array.from({ length: BOARD_SIZE + 1 }, () => initialValue)
  );
}

function controlTableScore(state, perspective, tables) {
  const weights = currentWeights();
  let score = 0;
  const enemy = opponent(perspective);
  for (let c = 1; c <= BOARD_SIZE; c += 1) {
    for (let r = 1; r <= BOARD_SIZE; r += 1) {
      const weight = centerWeight(c, r);
      const own = controlAt(tables, perspective, c, r);
      const their = controlAt(tables, enemy, c, r);
      const ownWeighted = weightedControlAt(tables, perspective, c, r);
      const theirWeighted = weightedControlAt(tables, enemy, c, r);

      if (own > 0) score += weights.control * weight;
      if (their > 0) score -= weights.control * weight;
      if (own > 0 && their === 0) score += weights.exclusiveControl * weight;
      if (their > 0 && own === 0) score -= weights.exclusiveControl * weight;
      score += (ownWeighted - theirWeighted) * weights.lowPieceControl * weight;
    }
  }
  return score;
}

function kingSafetyScore(state, perspective, tables) {
  return sideKingSafety(state, perspective, tables) - sideKingSafety(state, opponent(perspective), tables);
}

function sideKingSafety(state, side, tables) {
  const weights = currentWeights();
  const king = findKing(state, side);
  if (!king) return -CHECKMATE_SCORE / 2;
  const enemy = opponent(side);
  let score = 0;
  for (const cell of neighbors(king)) {
    const enemyControl = controlAt(tables, enemy, cell.c, cell.r);
    const ownControl = controlAt(tables, side, cell.c, cell.r);
    if (enemyControl > 0) {
      score -= weights.kingDanger * enemyControl;
      if (enemyControl > ownControl) score -= weights.kingDanger;
    }
    if (ownControl > 0) score += weights.kingShelter * ownControl;
  }
  if (isKingInCheck(side, state)) score -= 70;
  return score;
}

function threatScore(state, perspective, tables) {
  const weights = currentWeights();
  let score = 0;
  for (const piece of state.pieces) {
    const sign = piece.side === perspective ? 1 : -1;
    for (const target of attackCells(piece, state)) {
      const victim = getPieceAt(state.pieces, target.c, target.r, piece.id);
      if (!victim || victim.side === piece.side) continue;
      const attackerValue = exchangePieceValue(piece);
      const victimValue = exchangePieceValue(victim);
      const ownControl = controlAt(tables, piece.side, target.c, target.r);
      const enemyControl = controlAt(tables, victim.side, target.c, target.r);
      const isLowPiecePressure = attackerValue < victimValue;
      const targetIsLoose = enemyControl <= 0;
      const targetIsPinnedByValue = ownControl > enemyControl && attackerValue <= victimValue;
      const highDefenderBonus = highValueDefenderThreatBonus(piece, victim, state, tables);
      if (!isLowPiecePressure && !targetIsLoose && !targetIsPinnedByValue && highDefenderBonus <= 0) continue;
      const threatValue = Math.max(0, 2 * victimValue - attackerValue);
      const multiplier = isLowPiecePressure ? weights.safeThreat : weights.threat;
      score += sign * (threatValue * multiplier + highDefenderBonus);
    }
  }
  return score;
}

function exchangeSafetyScore(state, perspective, tables) {
  const weights = currentWeights();
  let score = 0;
  for (const piece of state.pieces) {
    if (piece.type === "king") continue;
    const sign = piece.side === perspective ? 1 : -1;
    const own = weightedControlAt(tables, piece.side, piece.c, piece.r);
    const their = weightedControlAt(tables, opponent(piece.side), piece.c, piece.r);
    const ownCount = controlAt(tables, piece.side, piece.c, piece.r);
    const theirCount = controlAt(tables, opponent(piece.side), piece.c, piece.r);
    const value = exchangePieceValue(piece);

    if (theirCount > 0 && ownCount <= 0) {
      score -= sign * value * weights.hanging;
      continue;
    }

    const safety = own - their;
    if (theirCount > 0 && safety < 0) {
      score += sign * safety * value * 0.03;
    } else if (ownCount > 0) {
      score += sign * Math.min(value * 0.08, own * value * weights.defended);
    }
  }
  return score;
}

function buildValueMaps(state, side, tables) {
  const weights = currentWeights();
  const enemy = opponent(side);
  const base = createBoardTable(0);
  const derived = Object.fromEntries(PIECE_TYPES.map((type) => [type, createBoardTable(0)]));
  const hotspots = [];

  // Enemy pieces that are not positively controlled by us become negative
  // targets. The absolute value is still important: it says "this is worth
  // arranging pressure against", not "move here blindly".
  for (const piece of state.pieces) {
    if (piece.side !== enemy || piece.type === "king") continue;
    const net = netControlAt(tables, side, piece.c, piece.r);
    if (net <= 0) {
      base[piece.c][piece.r] -= exchangePieceValue(piece) * 0.11;
    }
  }

  for (const piece of state.pieces) {
    const sign = piece.side === side ? 1 : -1;
    const controlWeight = lowPieceControlWeight(piece) * 18;
    for (const target of attackCells(piece, state)) {
      base[target.c][target.r] += sign * controlWeight * centerWeight(target.c, target.r);
    }

    if (piece.side !== side) continue;
    for (const target of attackCells(piece, state)) {
      const victim = getPieceAt(state.pieces, target.c, target.r, piece.id);
      if (!victim || victim.side === side || victim.type === "king") continue;
      const threat = Math.max(
        exchangePieceValue(victim),
        2 * exchangePieceValue(victim) - exchangePieceValue(piece)
      );
      derived[piece.type][target.c][target.r] += threat * weights.safeThreat;
    }
  }

  // Step 8: endangered own pieces become positive protection targets. Pieces
  // that can move to defend or counter-attack those squares should prefer that.
  for (const piece of state.pieces) {
    if (piece.side !== side || piece.type === "king") continue;
    const net = netControlAt(tables, side, piece.c, piece.r);
    if (net < 0) {
      const urgency = exchangePieceValue(piece) * Math.min(3, -net) * weights.protectLoosePiece;
      base[piece.c][piece.r] += urgency;
      for (const type of PIECE_TYPES) {
        derived[type][piece.c][piece.r] += urgency * (type === "king" ? 0.2 : 0.45);
      }
    }
  }

  for (let c = 1; c <= BOARD_SIZE; c += 1) {
    for (let r = 1; r <= BOARD_SIZE; r += 1) {
      const value = base[c][r];
      if (Math.abs(value) >= 12) hotspots.push({ c, r, value });
    }
  }
  hotspots.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));

  return {
    side,
    base,
    derived,
    hotspots: hotspots.slice(0, 10)
  };
}

function valueMapStaticScore(maps) {
  const weights = currentWeights();
  let score = 0;
  for (let c = 1; c <= BOARD_SIZE; c += 1) {
    for (let r = 1; r <= BOARD_SIZE; r += 1) {
      score += maps.base[c][r] * centerWeight(c, r) * weights.valueMap;
    }
  }
  return score;
}

function attackCells(piece, state) {
  return getPseudoMoves(piece, state, {
    attackOnly: true,
    ignoreId: piece.id
  }).map((move) => move.to);
}

function controlAt(tables, side, c, r) {
  return tables[side]?.[c]?.[r] ?? 0;
}

function netControlAt(tables, side, c, r) {
  return controlAt(tables, side, c, r) - controlAt(tables, opponent(side), c, r);
}

function weightedControlAt(tables, side, c, r) {
  return tables[`${side}Weighted`]?.[c]?.[r] ?? 0;
}

function lowPieceControlWeight(piece) {
  const value = exchangePieceValue(piece);
  if (piece.type === "king") return 0.6;
  return Math.max(0.7, 4 - Math.sqrt(value / 100));
}

function initialPawnLeapProgress(piece, state) {
  if (piece.type !== "pawn" || !piece.moved) return 0;
  const firstMove = state.moveLog?.find((entry) => entry.pieceId === piece.id);
  if (!firstMove || firstMove.side !== piece.side || firstMove.piece !== "pawn") return 0;
  const from = firstMove.from;
  const to = firstMove.to;
  if (!from || !to || from.c !== to.c || from.c !== piece.c) return 0;
  if (from.r !== SIDES[piece.side].pawnRow) return 0;
  return piece.side === "red" ? to.r - from.r : from.r - to.r;
}
function exchangePieceValue(piece) {
  if (!piece) return 0;
  const royalTarget = piece.royalRole === "darkKing" ? DARK_REVEAL_ROYAL_TARGET_VALUE : 0;
  if (piece.hidden) {
    const actual = baseExchangePieceValue({ ...piece, hidden: false });
    const movement = hiddenMoveTypeValue(piece);
    const premium = DARK_REVEAL_HIDDEN_PREMIUM[piece.type] ?? 0;
    const blended = actual * DARK_REVEAL_ACTUAL_VALUE_WEIGHT +
      movement * DARK_REVEAL_MOVE_VALUE_WEIGHT +
      premium * 0.25;
    return clampBetween(blended, actual, movement) + royalTarget;
  }
  return baseExchangePieceValue(piece) + royalTarget;
}

function hiddenMoveTypeValue(piece) {
  const type = effectivePieceType(piece);
  if (type === "king") return PIECE_VALUES.king;
  return PIECE_VALUES[type] ?? 0;
}

function clampBetween(value, a, b) {
  const min = Math.min(a, b);
  const max = Math.max(a, b);
  return Math.max(min, Math.min(max, value));
}

function baseExchangePieceValue(piece) {
  if (!piece) return 0;
  if (piece.type !== "pawn") return piece.type === "king" ? 20000 : (PIECE_VALUES[piece.type] ?? 0);
  const start = SIDES[piece.side].pawnRow;
  const promotion = SIDES[piece.side].homeRow + SIDES[piece.side].dir * 9;
  const total = Math.max(1, Math.abs(promotion - start));
  const progress = Math.max(0, Math.min(total, Math.abs(piece.r - start)));
  const progressRatio = progress / total;
  const advScale = (currentWeights().pawnAdvanceValue ?? 1.0);
  const enemyHalfBonus = isInEnemyHalf(piece) ? 1.0 + 0.5 * advScale : 1.0;
  return PIECE_VALUES.pawn * Math.max(enemyHalfBonus, 1.0 + progressRatio * advScale);
}

function centerWeight(c, r) {
  const distance = Math.abs(c - 5.5) + Math.abs(r - 5.5);
  return Math.max(0.25, 1.2 - distance / 10);
}

function findKing(state, side) {
  return state.pieces.find((piece) => piece.side === side && piece.type === "king") ?? null;
}

function isInEnemyHalf(piece) {
  const [min, max] = SIDES[piece.side].enemyRows;
  return piece.r >= min && piece.r <= max;
}

function developmentBonus(piece, state) {
  const ply = state.moveLog?.length ?? 0;
  if (ply > 24 || !["knight", "bishop", "advisor"].includes(piece.type)) return 0;
  if (piece.r === SIDES[piece.side].homeRow) return 0;
  const mobility = attackCells(piece, state).length;
  return 18 + centerWeight(piece.c, piece.r) * 16 + Math.min(12, mobility);
}

function developmentMoveBonus(candidate, state, tables) {
  const weights = currentWeights();
  const { piece, move } = candidate;
  const ply = state.moveLog?.length ?? 0;
  if (ply > 22 || !["knight", "bishop", "advisor"].includes(piece.type)) return 0;
  if (piece.r !== SIDES[piece.side].homeRow) return -repeatMinorMovePenalty(candidate, state) * weights.developmentTempo;
  const net = netControlAt(tables, piece.side, move.to.c, move.to.r);
  const developed = developedMinorCount(state, piece.side);
  const scale = developed < 2 ? 1 : developed < 3 ? 0.45 : 0.15;
  return ((net >= -0.25 ? 34 : 14) + centerWeight(move.to.c, move.to.r) * 15) * scale * weights.developmentTempo;
}

function castlingMoveBonus(candidate, state, tables) {
  const weights = currentWeights();
  const side = candidate.piece.side;
  const developed = developedMinorCount(state, side);
  const net = netControlAt(tables, side, candidate.move.to.c, candidate.move.to.r);
  const readiness = developed >= 5 ? 1.35 : developed >= 4 ? 1.15 : developed >= 3 ? 0.85 : 0.35;
  return ((net >= -0.25 ? 115 : 65) * readiness + developed * 12) * weights.castlingReadiness;
}

function repeatMinorMovePenalty(candidate, state) {
  const ply = state.moveLog?.length ?? 0;
  if (ply > 18 || !["knight", "bishop", "advisor"].includes(candidate.piece.type)) return 0;
  const recent = state.moveLog?.slice(-8) ?? [];
  const samePieceMoves = recent.filter((entry) =>
    entry.side === candidate.piece.side &&
    entry.piece === candidate.piece.type
  ).length;
  return samePieceMoves >= 2 ? 26 + samePieceMoves * 8 : 0;
}

function pawnMoveProgressBonus(piece, move, state) {
  const weights = currentWeights();
  const progress = piece.side === "red" ? move.to.r - piece.r : piece.r - move.to.r;
  if (progress <= 0) return 0;
  const afterProgress = piece.side === "red" ? move.to.r - SIDES.red.pawnRow : SIDES.green.pawnRow - move.to.r;
  let bonus = Math.min(progress, 2) * 8 + Math.max(0, progress - 2) * 3;
  const ply = state.moveLog?.length ?? 0;
  if (!piece.moved && !move.captureId && !move.enPassantCaptureId && move.to.c === piece.c && ply < 12 && progress >= 2) {
    const leap = progress - 1;
    const centerScale = 1 + Math.max(0, 4.5 - Math.abs(piece.c - 5.5)) * 0.08;
    bonus += (leap * 12 + Math.max(0, progress - 2) * 10) * centerScale * weights.openingPawnLeap;
  }
  if (ply < 16 && afterProgress >= 3) bonus -= 12;
  if (ply < 12 && advancedPawnCount(state, piece.side) >= developedMinorCount(state, piece.side) + 3) bonus -= 28;
  return bonus * weights.pawnTempo;
}

function developedMinorCount(state, side) {
  const homeRow = SIDES[side].homeRow;
  return state.pieces.filter((piece) =>
    piece.side === side &&
    ["knight", "bishop", "advisor"].includes(piece.type) &&
    piece.r !== homeRow
  ).length;
}

function advancedPawnCount(state, side) {
  return state.pieces.filter((piece) =>
    piece.side === side &&
    piece.type === "pawn" &&
    (piece.side === "red" ? piece.r - SIDES.red.pawnRow : SIDES.green.pawnRow - piece.r) >= 2
  ).length;
}

function openingBalanceScore(state, perspective) {
  const ply = state.moveLog?.length ?? 0;
  if (ply > 22) return 0;
  return openingBalanceSideScore(state, perspective) - openingBalanceSideScore(state, opponent(perspective));
}

function checkingPositionScore(state, perspective, tables) {
  const weights = currentWeights();
  const enemyKing = findKing(state, opponent(perspective));
  if (!enemyKing) return 0;

  const checkers = state.pieces.filter((piece) =>
    piece.side === perspective &&
    attackCells(piece, state).some((cell) => cell.c === enemyKing.c && cell.r === enemyKing.r)
  );
  if (!checkers.length) return 45;

  let penalty = 0;
  for (const checker of checkers) {
    const value = exchangePieceValue(checker);
    const own = weightedControlAt(tables, perspective, checker.c, checker.r);
    const enemy = weightedControlAt(tables, opponent(perspective), checker.c, checker.r);
    const pressure = enemy - own;
    if (pressure > 0) penalty += Math.min(value * 0.45, pressure * value * 0.16) * weights.checkSafety;
    if (value >= PIECE_VALUES.rook && pressure > -0.25) penalty += value * 0.18 * weights.checkSafety;
  }

  return Math.max(-180, 45 - penalty);
}

function openingBalanceSideScore(state, side) {
  const weights = currentWeights();
  const developed = developedMinorCount(state, side);
  const advanced = advancedPawnCount(state, side);
  let score = 0;
  const king = findKing(state, side);
  if (king && king.r !== SIDES[side].homeRow && !hasCastled(state, side)) {
    score -= (300 + Math.abs(king.r - SIDES[side].homeRow) * 34) * weights.kingWalkPenalty;
  }
  if (plyLikeNoMinorDevelopment(state, side)) {
    score -= Math.min(110, Math.max(0, (state.moveLog?.length ?? 0) - 4) * 14) * weights.openingBalance;
  }
  if (advanced > developed + 3) score -= (advanced - developed - 3) * 26 * weights.openingBalance;
  if (developed > advanced + 2) score -= (developed - advanced - 2) * 48 * weights.openingBalance;
  return score;
}

function hasCastled(state, side) {
  return Boolean(state.moveLog?.some((entry) => entry.side === side && entry.castle));
}

function plyLikeNoMinorDevelopment(state, side) {
  return (state.moveLog?.length ?? 0) >= 6 && developedMinorCount(state, side) === 0;
}

function repetitionPenalty(state, perspective) {
  if (!state.repetition) return 0;
  const totalRepeats = Object.values(state.repetition).reduce((sum, value) => sum + Math.max(0, value - 1), 0);
  if (!totalRepeats) return 0;
  return state.turn === perspective ? -totalRepeats * 5 : totalRepeats * 3;
}

function orderCandidates(candidates, state, context = null, preferredMove = null) {
  const tables = buildControlTables(state);
  const maps = buildValueMaps(state, state.turn, tables);
  return [...candidates].sort(
    (a, b) =>
      moveOrderingScore(b, state, context, preferredMove, tables, maps) -
      moveOrderingScore(a, state, context, preferredMove, tables, maps)
  );
}

function estimateMove(candidate, state, tables = null, maps = null) {
  const weights = currentWeights();
  const { piece, move } = candidate;
  const currentTables = tables ?? buildControlTables(state);
  const currentMaps = maps ?? buildValueMaps(state, piece.side, currentTables);
  let score = 0;

  const victim = capturedPiece(candidate, state);
  if (victim) {
    const immediateTrade = immediateTradeScore(candidate, state, victim, currentTables);
    const exchangeTrade = staticExchangeScore(candidate, state);
    const trade = compositeTradeScore(candidate, victim, currentTables, immediateTrade, exchangeTrade);
    if (isMinorPawnCapture(candidate, victim)) {
      score += exchangePieceValue(victim) * 1.1;
      score += trade * 1.25;
      score -= minorPawnCapturePenalty(candidate, state, victim, trade, currentTables);
    } else {
      score += exchangePieceValue(victim) * 3;
      score += trade * 4;
    }
    if (trade < 0) score += trade * weights.badTrade;
    score += highValueDefenderCaptureBonus(candidate, state, victim, currentTables, trade);
  }
  if (move.enPassantCaptureId) score += PIECE_VALUES.pawn * 7;
  if (move.castle) score += castlingMoveBonus(candidate, state, currentTables);
  if (move.special) score += 16;
  if (piece.type === "king" && (state.moveLog?.length ?? 0) < 20 && !move.castle) {
    score -= 360 * weights.kingWalkPenalty;
  }
  if (piece.type === "pawn") {
    const promotionRow = SIDES[piece.side].homeRow + SIDES[piece.side].dir * 9;
    const progress = piece.side === "red" ? move.to.r - piece.r : piece.r - move.to.r;
    score += pawnMoveProgressBonus(piece, move, state);
    if (move.to.r === promotionRow) score += 900;
  } else {
    score += developmentMoveBonus(candidate, state, currentTables);
  }

  const centerDistance = Math.abs(move.to.c - (BOARD_SIZE + 1) / 2) + Math.abs(move.to.r - (BOARD_SIZE + 1) / 2);
  score += Math.max(0, 10 - centerDistance);
  score += derivedMoveValue(candidate, state, currentTables, currentMaps);
  if (!victim && !move.castle && !move.special && piece.type !== "pawn") {
    score -= quietMovePenalty(candidate, state, currentTables);
  }
  return score + Math.random() * 0.1;
}

function derivedMoveValue(candidate, state, tables, maps) {
  const weights = currentWeights();
  const { piece, move } = candidate;
  const direct = maps.derived[piece.type]?.[move.to.c]?.[move.to.r] ?? 0;
  const base = maps.base[move.to.c]?.[move.to.r] ?? 0;
  const net = netControlAt(tables, piece.side, move.to.c, move.to.r);
  let score = direct * weights.derivedMove;
  score += base * weights.valueMap;

  // Step 5: if moving to this square lets this piece aim at one of the
  // highest-value map cells, reward the preparation. This is intentionally a
  // move-ordering term, not a pseudo-legal move generator.
  if (maps.hotspots.length) {
    const movedPiece = { ...piece, c: move.to.c, r: move.to.r };
    const removedIds = new Set([move.captureId, move.enPassantCaptureId].filter(Boolean));
    const virtualState = {
      ...state,
      pieces: state.pieces
        .filter((candidatePiece) => !removedIds.has(candidatePiece.id))
        .map((candidatePiece) => candidatePiece.id === piece.id ? movedPiece : candidatePiece)
    };
    const attackedKeys = new Set(attackCells(movedPiece, virtualState).map((cell) => `${cell.c},${cell.r}`));
    for (const target of maps.hotspots) {
      if (attackedKeys.has(`${target.c},${target.r}`)) {
        score += Math.abs(target.value) * weights.preparation;
      }
    }
  }

  if (net < 0) {
    score += net * 22;
    score += Math.max(0, direct) * 0.35;
    if (exchangePieceValue(piece) >= PIECE_VALUES.rook) score += net * 18;
  }
  return score;
}

function immediateTradeScore(candidate, state, victim = capturedPiece(candidate, state), tables = null) {
  if (!victim) return 0;
  const currentTables = tables ?? buildControlTables(state);
  const recapturePressure = weightedControlAt(currentTables, opponent(candidate.piece.side), candidate.move.to.c, candidate.move.to.r);
  const ownSupport = weightedControlAt(currentTables, candidate.piece.side, candidate.move.to.c, candidate.move.to.r);
  const capturedValue = exchangePieceValue(victim);
  const moverValue = exchangePieceValue(candidate.piece);
  if (recapturePressure <= 0) return capturedValue;
  const supportDiscount = Math.min(0.55, ownSupport * 0.12);
  return capturedValue - moverValue * (1 - supportDiscount);
}

function highValueDefenderThreatBonus(attacker, victim, state, tables) {
  const weights = currentWeights();
  const move = findMoveToTarget(attacker, state, victim);
  if (!move) return 0;
  return highValueDefenderCaptureBonus({ piece: attacker, move }, state, victim, tables, staticExchangeScore({ piece: attacker, move }, state)) * 0.35 * weights.threat;
}

function highValueDefenderCaptureBonus(candidate, state, victim, tables, trade) {
  const weights = currentWeights();
  if (!victim || victim.type === "king") return 0;
  const victimValue = exchangePieceValue(victim);
  const moverValue = exchangePieceValue(candidate.piece);
  const defenders = tables[`${victim.side}Attackers`]?.[candidate.move.to.c]?.[candidate.move.to.r] ?? [];
  const highDefender = highestNonKingPieceValue(defenders);
  if (!Number.isFinite(highDefender) || highDefender < victimValue * 1.8 || highDefender < PIECE_VALUES.bishop) return 0;

  const fullExchange = Math.min(trade, staticExchangeScore(candidate, state, 7));
  const toleratedLoss = Math.min(victimValue * 0.45, moverValue * 0.22);
  if (fullExchange < -toleratedLoss) return fullExchange * 0.45 * weights.highDefenderAttack;

  const ownCount = controlAt(tables, candidate.piece.side, candidate.move.to.c, candidate.move.to.r);
  const enemyCount = controlAt(tables, victim.side, candidate.move.to.c, candidate.move.to.r);
  const countGap = Math.max(0, enemyCount - ownCount);
  const defenderTension = Math.min(highDefender - victimValue, highDefender * 0.55);
  const exchangeConfidence = fullExchange >= 0 ? 1 : Math.max(0.25, 1 + fullExchange / Math.max(toleratedLoss, 1));
  return Math.max(0, defenderTension * 0.18 + victimValue * 0.32 - countGap * 10) *
    exchangeConfidence *
    weights.highDefenderAttack;
}

function compositeTradeScore(candidate, victim, tables, immediateTrade, exchangeTrade) {
  if (!victim || victim.type === "king") return Math.min(immediateTrade, exchangeTrade);
  const victimValue = exchangePieceValue(victim);
  const moverValue = exchangePieceValue(candidate.piece);
  const defenders = tables[`${victim.side}Attackers`]?.[candidate.move.to.c]?.[candidate.move.to.r] ?? [];
  const highDefender = highestNonKingPieceValue(defenders);
  const isHighDefenderTarget =
    Number.isFinite(highDefender) &&
    highDefender >= PIECE_VALUES.bishop &&
    highDefender >= victimValue * 1.8;
  if (!isHighDefenderTarget) return Math.min(immediateTrade, exchangeTrade);

  const toleratedLoss = Math.min(victimValue * 0.45, moverValue * 0.22);
  if (exchangeTrade >= -toleratedLoss) return exchangeTrade;
  return Math.min(immediateTrade, exchangeTrade);
}

function staticExchangeScore(candidate, state, maxPlies = 5) {
  const victim = capturedPiece(candidate, state);
  if (!victim) return 0;

  let score = exchangePieceValue(victim);
  let next = applyMoveToState(state, candidate.piece, candidate.move);
  if (next.pendingPromotion) {
    next = promotePawn(next, { side: candidate.piece.side, type: "queen" });
  }
  const target = { c: candidate.move.to.c, r: candidate.move.to.r };
  let side = opponent(candidate.piece.side);
  let occupant = getPieceAt(next.pieces, target.c, target.r);
  let occupantValue = occupant ? exchangePieceValue(occupant) : exchangePieceValue(candidate.piece);
  let sign = -1;

  for (let ply = 0; ply < maxPlies; ply += 1) {
    const attacker = leastValuableAttacker(next, side, target, occupant?.id ?? null);
    if (!attacker) break;
    const reply = findMoveToTarget(attacker, next, target);
    if (!reply) break;

    score += sign * occupantValue;
    next = applyMoveToState({ ...next, turn: side }, attacker, reply);
    if (next.pendingPromotion) {
      next = promotePawn(next, { side, type: "queen" });
    }
    occupant = getPieceAt(next.pieces, target.c, target.r);
    occupantValue = exchangePieceValue(attacker);
    side = opponent(side);
    sign *= -1;
  }

  return score;
}

function leastValuableAttacker(state, side, target, occupantId = null) {
  let best = null;
  for (const attacker of state.pieces.filter((piece) => piece.side === side)) {
    if (occupantId && attacker.id === occupantId) continue;
    if (!attackCells(attacker, state).some((cell) => cell.c === target.c && cell.r === target.r)) continue;
    if (!best || exchangePieceValue(attacker) < exchangePieceValue(best)) best = attacker;
  }
  return best;
}

function findMoveToTarget(piece, state, target) {
  const turnState = { ...state, turn: piece.side };
  return getPseudoMoves(piece, turnState, {
    attackOnly: false,
    ignoreId: piece.id
  }).find((move) => move.to.c === target.c && move.to.r === target.r) ?? null;
}

function highestNonKingPieceValue(pieces) {
  let value = -Infinity;
  for (const piece of pieces ?? []) {
    if (piece.type === "king") continue;
    value = Math.max(value, exchangePieceValue(piece));
  }
  return value;
}

function isMinorPawnCapture(candidate, victim) {
  return Boolean(victim?.type === "pawn" && ["knight", "bishop", "advisor"].includes(candidate.piece.type));
}

function minorPawnCapturePenalty(candidate, state, victim, trade, tables) {
  const weights = currentWeights();
  if (!isMinorPawnCapture(candidate, victim)) return 0;
  const ply = state.moveLog?.length ?? 0;
  if (ply > 40) return 0;
  const pieceValue = exchangePieceValue(candidate.piece);
  const victimValue = exchangePieceValue(victim);
  const net = netControlAt(tables, candidate.piece.side, candidate.move.to.c, candidate.move.to.r);
  const developed = developedMinorCount(state, candidate.piece.side);
  let penalty = 80 + Math.max(0, 4 - developed) * 20;
  if (trade < victimValue * 1.4) penalty += pieceValue * 0.42;
  if (net < 0) penalty += Math.abs(net) * pieceValue * 0.18;
  if (ply < 18) penalty += 80;
  return penalty * weights.minorPawnPenalty;
}

function quietMovePenalty(candidate, state, tables = null) {
  const beforeTables = tables ?? buildControlTables(state);
  const beforeSafety =
    weightedControlAt(beforeTables, candidate.piece.side, candidate.piece.c, candidate.piece.r) -
    weightedControlAt(beforeTables, opponent(candidate.piece.side), candidate.piece.c, candidate.piece.r);
  const centerDistance = Math.abs(candidate.move.to.c - 5.5) + Math.abs(candidate.move.to.r - 5.5);
  const improvesCenter = centerDistance < Math.abs(candidate.piece.c - 5.5) + Math.abs(candidate.piece.r - 5.5);
  const wasLoose = beforeSafety < 0;
  return wasLoose || improvesCenter ? 0 : 18;
}

function moveOrderingScore(candidate, state, context, preferredMove, tables, maps) {
  const signature = moveSignature(candidate);
  let score = estimateMove(candidate, state, tables, maps);
  if (signature === preferredMove || signature === context?.previousBest) score += 200000;
  score += (context?.history.get(signature) ?? 0) * 3;
  if (isNoisyMove(candidate, state)) score += 1000;
  return score;
}

function isNoisyMove(candidate, state) {
  const promotionRow = SIDES[candidate.piece.side].homeRow + SIDES[candidate.piece.side].dir * 9;
  return Boolean(
    capturedPiece(candidate, state) ||
    candidate.move.enPassantCaptureId ||
    candidate.move.to.r === promotionRow
  );
}

export function capturedPiece(candidate, state) {
  const { move } = candidate;
  if (move.enPassantCaptureId) {
    return state.pieces.find((piece) => piece.id === move.enPassantCaptureId) ?? null;
  }
  if (move.captureId) {
    return state.pieces.find((piece) => piece.id === move.captureId) ?? getPieceAt(state.pieces, move.to.c, move.to.r);
  }
  return null;
}

function randomItem(items, random = Math.random) {
  return items[Math.floor(random() * items.length)];
}

function stateSignature(state) {
  const pieces = state.pieces
    .map((piece) => [
      piece.side[0],
      pieceCode(piece.type),
      piece.hidden ? "H" : "V",
      piece.hidden ? pieceCode(piece.moveType ?? piece.type) : "-",
      piece.royalRole ?? "-",
      piece.c,
      piece.r,
      piece.moved ? 1 : 0,
      piece.generated ? 1 : 0
    ].join(""))
    .sort()
    .join(".");
  const ep = state.enPassant
    ? [
      state.enPassant.moverSide[0],
      state.enPassant.fromC,
      state.enPassant.fromR,
      state.enPassant.toC,
      state.enPassant.toR
    ].join("")
    : "-";
  const dark = state.darkReveal
    ? ["red", "green"].map((side) => `${side[0]}${state.darkReveal?.royal?.[side]?.darkKingCaptured ? 1 : 0}`).join("")
    : "-";
  return `${state.variant ?? VARIANTS.classic}|${state.turn[0]}|${pieces}|${ep}|${dark}`;
}

function moveSignature(candidate) {
  const move = candidate.move;
  return [
    candidate.piece.side[0],
    pieceCode(candidate.piece.type),
    move.from.c,
    move.from.r,
    move.to.c,
    move.to.r,
    move.captureId ? "x" : "-",
    move.enPassantCaptureId ? "e" : "-",
    move.castle ? "c" : "-",
    move.special ? "s" : "-"
  ].join("");
}

function createTuningStats() {
  return {
    version: TUNING_VERSION,
    generation: 0,
    rounds: 0,
    games: 0,
    accepted: 0,
    rejected: 0,
    redWins: 0,
    greenWins: 0,
    draws: 0,
    adjudicatedGames: 0,
    totalPlies: 0,
    totalSearchNodes: 0,
    lastScore: 0,
    lastRedScore: 0,
    lastGreenScore: 0,
    lastDraws: 0,
    lastAveragePlies: 0,
    lastAverageDepth: 0,
    lastNodesPerSecond: 0,
    lastScoreInterval: { low: 0, high: 1 },
    lastAccepted: false,
    lastChanged: [],
    updatedAt: new Date().toISOString()
  };
}

function createChampionStats(options = {}) {
  return {
    version: 1,
    generation: Number(options.generation) || 0,
    weights: normalizeEvaluationWeights(options.weights ?? DEFAULT_POSITIONAL_WEIGHTS),
    acceptedScore: Number(options.acceptedScore) || 0,
    games: Number(options.games) || 0,
    changed: Array.isArray(options.changed) ? options.changed.slice(0, 6) : [],
    updatedAt: options.updatedAt ?? new Date().toISOString()
  };
}

function createTrainingStats(options = {}) {
  return {
    version: 1,
    samples: Number(options.samples) || 0,
    bootstrapSamples: Number(options.bootstrapSamples) || 0,
    terminalSamples: Number(options.terminalSamples) || 0,
    qualitySum: Number(options.qualitySum) || 0,
    updatedAt: options.updatedAt ?? new Date().toISOString()
  };
}

function normalizeEvaluationWeights(weights = {}) {
  const normalized = {};
  for (const [key, fallback] of Object.entries(DEFAULT_POSITIONAL_WEIGHTS)) {
    const [min, max] = TUNABLE_WEIGHT_RANGES[key] ?? [fallback * 0.25, fallback * 4];
    normalized[key] = clampNumber(Number(weights?.[key]), min, max, fallback);
  }
  return normalized;
}

function dampLegacyPinWeights(weights) {
  return {
    ...weights,
    batteryThreat: Math.max(weights.batteryThreat, 1.04),
    pinPressure: Math.min(weights.pinPressure, 0.76),
    activePin: Math.min(weights.activePin, 0.62),
    dualPin: Math.min(weights.dualPin, 0.64),
    lineBlockade: Math.min(weights.lineBlockade, 0.92),
    discoveredAttack: Math.max(weights.discoveredAttack, 1.08),
    lineEscapeUrgency: Math.max(weights.lineEscapeUrgency, 1.08)
  };
}

function normalizeTuningStats(tuning) {
  if (!tuning || ![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, TUNING_VERSION].includes(Number(tuning.version))) return createTuningStats();
  const games = Number(tuning.games) || 0;
  const redWins = Number(tuning.redWins) || 0;
  const greenWins = Number(tuning.greenWins) || 0;
  const draws = Number.isFinite(Number(tuning.draws))
    ? Math.max(0, Number(tuning.draws))
    : Math.max(0, games - redWins - greenWins);
  return {
    version: TUNING_VERSION,
    generation: Number(tuning.generation) || 0,
    rounds: Number(tuning.rounds) || 0,
    games,
    accepted: Number(tuning.accepted) || 0,
    rejected: Number(tuning.rejected) || 0,
    redWins,
    greenWins,
    draws,
    adjudicatedGames: Number(tuning.adjudicatedGames) || 0,
    totalPlies: Number(tuning.totalPlies) || 0,
    totalSearchNodes: Number(tuning.totalSearchNodes) || 0,
    lastScore: Number(tuning.lastScore) || 0,
    lastRedScore: Number(tuning.lastRedScore) || 0,
    lastGreenScore: Number(tuning.lastGreenScore) || 0,
    lastDraws: Number(tuning.lastDraws) || 0,
    lastAveragePlies: Number(tuning.lastAveragePlies) || 0,
    lastAverageDepth: Number(tuning.lastAverageDepth) || 0,
    lastNodesPerSecond: Number(tuning.lastNodesPerSecond) || 0,
    lastScoreInterval: normalizeScoreInterval(tuning.lastScoreInterval),
    lastAccepted: Boolean(tuning.lastAccepted),
    lastChanged: Array.isArray(tuning.lastChanged) ? tuning.lastChanged.slice(0, 6) : [],
    updatedAt: tuning.updatedAt ?? new Date().toISOString()
  };
}

function normalizeModel(model) {
  const sourceVersion = Number(model?.version);
  if (!model || ![2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, EVOLUTION_VERSION].includes(sourceVersion)) return createEvolutionModel();
  const shouldDampPins = sourceVersion < 8;
  const weights = shouldDampPins
    ? dampLegacyPinWeights(normalizeEvaluationWeights(model.weights))
    : normalizeEvaluationWeights(model.weights);
  const champion = normalizeChampionStats(model.champion, weights);
  if (shouldDampPins) {
    champion.weights = dampLegacyPinWeights(champion.weights);
    champion.changed = [...new Set([...(champion.changed ?? []), "pinDamp"])].slice(0, 6);
  }
  return {
    version: EVOLUTION_VERSION,
    weights: normalizeEvaluationWeights(champion.weights),
    champion,
    tuning: normalizeTuningStats(model.tuning),
    trainingStats: normalizeTrainingStats(model.trainingStats),
    games: Number(model.games) || 0,
    plies: Number(model.plies) || 0,
    states: model.states && typeof model.states === "object" ? model.states : {},
    moves: model.moves && typeof model.moves === "object" ? model.moves : {},
    updatedAt: model.updatedAt ?? new Date().toISOString()
  };
}

export function normalizeEvolutionModel(model) {
  return normalizeModel(model);
}

function normalizeScoreInterval(interval) {
  const low = Math.max(0, Math.min(1, Number(interval?.low) || 0));
  const highValue = Number(interval?.high);
  const high = Math.max(low, Math.min(1, Number.isFinite(highValue) ? highValue : 1));
  return { low, high };
}

function normalizeChampionStats(champion, fallbackWeights = DEFAULT_POSITIONAL_WEIGHTS) {
  if (!champion || typeof champion !== "object") {
    return createChampionStats({ weights: fallbackWeights });
  }
  return createChampionStats({
    generation: champion.generation,
    weights: champion.weights ?? fallbackWeights,
    acceptedScore: champion.acceptedScore,
    games: champion.games,
    changed: champion.changed,
    updatedAt: champion.updatedAt
  });
}

function normalizeTrainingStats(trainingStats) {
  if (!trainingStats || typeof trainingStats !== "object") return createTrainingStats();
  return createTrainingStats(trainingStats);
}

function trimModel(model, maxStates = MAX_MODEL_STATES, maxMoves = MAX_MODEL_MOVES) {
  trimTable(model.states, maxStates);
  trimTable(model.moves, maxMoves);
}

function trimTable(table, maxEntries) {
  const keys = Object.keys(table);
  if (keys.length <= maxEntries) return;
  keys
    .sort((a, b) => (table[a]?.n ?? 0) - (table[b]?.n ?? 0))
    .slice(0, keys.length - maxEntries)
    .forEach((key) => {
      delete table[key];
    });
}

function clampValue(value) {
  return Math.max(-1, Math.min(1, value));
}

function clampNumber(value, min, max, fallback) {
  if (!Number.isFinite(value)) return fallback;
  return Math.max(min, Math.min(max, value));
}

function getLocalStorage() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

function pieceCode(type) {
  return {
    king: "K",
    queen: "Q",
    rook: "R",
    bishop: "B",
    knight: "N",
    advisor: "A",
    pawn: "P"
  }[type] ?? "?";
}

