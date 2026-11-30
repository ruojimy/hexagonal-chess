import {
  BOARD_SIZE,
  BISHOP_DIRS,
  ROOK_DIRS,
  SIDES,
  VARIANTS,
  addVector,
  applyMoveToState,
  coordKey,
  createInitialState,
  effectivePieceType,
  getLegalMoves,
  getPieceAt,
  getPseudoMoves,
  getSearchStateRevision,
  hexDistance,
  isKingInCheck,
  kingDiagonalAllowed,
  makeSearchMoveInPlace,
  opponent,
  promotePawn,
  unmakeSearchMoveInPlace
} from "./game.js?v=20260828-evolution-v24";
import {
  extractLinearLeafFeatures,
  linearLeafWeightVector,
  scoreLinearLeafCpu
} from "./linearLeafFeatures.js?v=20260828-evolution-v24";
import { scoreNnueLeaf } from "./nnueLeafNet.js";

const TE_BASE_PIECE_VALUES = Object.freeze({
  king: 20000,
  queen: 900,
  rook: 600,
  bishop: 300,
  knight: 300,
  advisor: 300,
  pawn: 100
});
const TE_INITIAL_SIDE_MATERIAL = 4900;
const TE_SHARED_TT_NAMESPACES = 8;
const teSharedTranspositionTables = new Map();
const teStateKeyCache = new WeakMap();
const teZobristFeatures = new Map();
const teLegalCandidatesCache = new WeakMap();

const TE_COVERAGE_WEIGHTS = Object.freeze({
  king: 4,
  queen: 7,
  rook: 10,
  bishop: 15,
  knight: 16,
  advisor: 16,
  pawn: 28
});

const TE_PIECE_TYPES = ["king", "queen", "rook", "bishop", "knight", "advisor", "pawn"];
const TE_DARK_REVEAL_HIDDEN_PREMIUM = Object.freeze({
  king: 2400,
  queen: 260,
  rook: 170,
  bishop: 90,
  knight: 90,
  advisor: 90,
  pawn: 30
});
const TE_DARK_REVEAL_ACTUAL_VALUE_WEIGHT = 0.7;
const TE_DARK_REVEAL_MOVE_VALUE_WEIGHT = 0.3;
const TE_DARK_REVEAL_ROYAL_TARGET_VALUE = 20000;
const TE_DARK_REVEAL_TRUE_KING_OBJECTIVE = 12000;
const TE_DARK_REVEAL_DARK_KING_OBJECTIVE = 14000;
const TE_MATE_SCORE = 100000;
const TE_DEFAULT_DEPTH = 3;
const TE_DEFAULT_NODE_BUDGET = 12000;
const TE_DEFAULT_TIME_MS = 1400;
const TE_MAX_TT_ENTRIES = 50000;
const TE_CHILD_CHECK_EXTENSION_LIMIT = 4;
const TE_ROOT_CHECK_EXTRA_LIMIT = 4;
const TE_DEPTH_ONE_ROOT_SCAN_LIMIT = 18;
const TE_ROOT_CANDIDATE_MIN_MS = 260;
const TE_ROOT_CANDIDATE_MAX_MS = 2200;
const TE_INCOMPLETE_ROOT_DEPTH_PENALTY = 720;

let tePawnAdvanceScale = 1.0;

export function teUpdatePawnAdvanceScale(scale) {
  if (typeof scale === "number" && Number.isFinite(scale) && scale > 0) {
    tePawnAdvanceScale = scale;
  }
}

const TE_DEFAULT_WEIGHTS = Object.freeze({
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
  pawnAdvanceValue: 1,
  openingPawnLeap: 1,
  discoveryTrigger: 1,
  discoverySacrificeTolerance: 1,
  isolatedPawnPenalty: 1,
  connectedPawnBonus: 1,
  passedPawnValue: 1,
  passedPawnTargetValue: 1,
  tacticalOutpostSupport: 1,
  denyTacticalOutpost: 1,
  singularExtension: 1,
  nullMovePruning: 1,
  lesserThreatMoveOrdering: 1,
  fullThreatMap: 1,
  forcingCheckExtension: 1,
  parallelDiscoveryTrigger: 1,
  pawnFileMajorShufflePenalty: 1,
  nnueFeatureBlend: 1,
  leafStaticSafety: 1,
  nextMoveThreatSafety: 1,
  linearLeafBlend: 0,
  nnueLeafBlend: 0
});

class TeSearchTimeout extends Error {}

function teNormalizeWeights(weights = {}) {
  const normalized = {};
  for (const [key, fallback] of Object.entries(TE_DEFAULT_WEIGHTS)) {
    const value = Number(weights?.[key]);
    normalized[key] = Number.isFinite(value) ? Math.max(0, Math.min(3, value)) : fallback;
  }
  return normalized;
}

function teWeight(contextOrWeights, key) {
  const source = contextOrWeights?.weights ?? contextOrWeights;
  return source?.[key] ?? TE_DEFAULT_WEIGHTS[key] ?? 1;
}

export function chooseTableEngineMove(state, options = {}) {
  return teAnalyzeRootMoves(state, options)?.best ?? null;
}

export function analyzeTableEngineMoves(state, options = {}) {
  return teAnalyzeRootMoves(state, options)?.moves ?? [];
}

function teAnalyzeRootMoves(state, options = {}) {
  let maxDepth = teClampInt(options.maxDepth ?? TE_DEFAULT_DEPTH, 1, 5);
  let nodeBudget = teClampInt(options.nodeBudget ?? TE_DEFAULT_NODE_BUDGET, 500, 300000);
  let timeMs = teClampInt(options.timeMs ?? TE_DEFAULT_TIME_MS, 80, 30000);
  const rootTurn = state.turn;
  const rootKey = teStateKey(state);
  const transposition = teTranspositionTable(options, teNormalizeWeights(options.weights));
  const context = {
    nodes: 0,
    nodeBudget,
    deadline: Date.now() + timeMs,
    tt: transposition.table,
    ttNamespace: transposition.namespace,
    ttHits: 0,
    pvsResearches: 0,
    evalCache: new Map(),
    history: new Map(),
    singularTests: 0,
    singularExtensions: 0,
    nullCuts: 0,
    searchStateMode: options.searchStateMode === "make-unmake" ? "make-unmake" : "clone",
    madeMoves: 0,
    unmadeMoves: 0,
    clonedSearchStates: 0,
    leafSampleSink: typeof options.leafSampleSink === "function" ? options.leafSampleSink : null,
    leafSampleStride: teClampInt(options.leafSampleStride ?? 64, 1, 4096),
    leafSampleLimit: teClampInt(options.leafSampleLimit ?? 0, 0, 64),
    leafSamplesSeen: 0,
    leafSamplesStored: 0,
    leafSampleErrors: 0,
    moveBias: typeof options.moveBias === "function" ? options.moveBias : null,
    rootPly: state.moveLog?.length ?? 0,
    qDepth: teClampInt(state.variant === VARIANTS.darkReveal ? Math.min(options.qDepth ?? 1, 1) : (options.qDepth ?? 3), 0, 5),
    qBranchLimit: teClampInt(state.variant === VARIANTS.darkReveal ? Math.min(options.qBranchLimit ?? 10, 10) : (options.qBranchLimit ?? 14), 4, 24),
    searchBranchLimit: teClampInt(options.searchBranchLimit ?? 18, 4, 48),
    rootInCheck: isKingInCheck(rootTurn, state),
    weights: teNormalizeWeights(options.weights)
  };
  const rootTables = buildTableAnalysis(state, context.weights).bySide[rootTurn];
  const legalMoves = teOrderedMoves(state, rootTables, context.history, null, context);
  if (!legalMoves.length) return null;
  teAnnotateRootForcingMoves(state, legalMoves);
  const rootSearchBase = teClampInt(options.rootSearchLimit ?? 30, 6, legalMoves.length);
  const rootSearchLimit = Math.min(legalMoves.length, rootSearchBase);
  const checkExtensionExtraMs = teRootCheckExtensionExtraMs(state, legalMoves, rootSearchLimit, maxDepth, timeMs, options);
  if (checkExtensionExtraMs > 0) {
    timeMs = teClampInt(timeMs + checkExtensionExtraMs, 80, 30000);
    context.nodeBudget = teClampInt(context.nodeBudget + Math.round(checkExtensionExtraMs * 10), 500, 300000);
  }

  const rootStaticEval = teEvaluateSearchPosition(state, rootTurn, 0, context);
  const rootStaticScores = new Map();
  const rootStaticOrder = legalMoves.slice().sort((a, b) =>
    (b.rootForceScore ?? 0) - (a.rootForceScore ?? 0) ||
    b.orderScore - a.orderScore
  );
  const minRootStaticDefault = context.rootInCheck ? 4 : 10;
  const minRootStatic = Math.min(rootStaticOrder.length, teClampInt(options.minRootStatic ?? minRootStaticDefault, 2, 18));
  const maxRootStatic = Math.min(rootStaticOrder.length, teClampInt(options.rootStaticLimit ?? 18, minRootStatic, 36));
  const rootStaticDeadline = Date.now() + teClampInt(options.rootStaticTimeMs ?? Math.min(650, Math.max(120, timeMs * 0.45)), 60, 3000);
  const scoredStaticKeys = new Set();
  for (let index = 0; index < rootStaticOrder.length; index += 1) {
    if (index >= minRootStatic && (index >= maxRootStatic || Date.now() > rootStaticDeadline)) break;
    const candidate = rootStaticOrder[index];
    const staticScore = teScoreRootStaticCandidate(candidate, state, rootTurn, rootStaticEval, context);
    candidate.staticScore = Math.round(staticScore);
    candidate.staticDelta = Math.round(staticScore - rootStaticEval);
    const key = teMoveSignature(candidate);
    rootStaticScores.set(key, staticScore);
    scoredStaticKeys.add(key);
  }
  for (const candidate of legalMoves) {
    const key = teMoveSignature(candidate);
    if (scoredStaticKeys.has(key)) continue;
    const fallback = rootStaticEval + (Number.isFinite(candidate.orderScore) ? candidate.orderScore : 0) * 0.06 - 45;
    candidate.staticScore = Math.round(fallback);
    candidate.staticDelta = Math.round(fallback - rootStaticEval);
    rootStaticScores.set(key, fallback);
  }
  context.deadline = Date.now() + timeMs;
  context.rootDeadline = context.deadline;
  context.rootHadCheckExtensionTime = checkExtensionExtraMs > 0;

  let best = legalMoves
    .slice()
    .sort((a, b) =>
      (rootStaticScores.get(teMoveSignature(b)) ?? -Infinity) -
      (rootStaticScores.get(teMoveSignature(a)) ?? -Infinity) ||
      b.orderScore - a.orderScore
    )[0];
  let bestScore = rootStaticScores.get(teMoveSignature(best)) ?? 0;
  let completedDepth = 0;
  let finalRootScores = new Map(rootStaticScores);
  let finalRootSearchedKeys = new Set();
  let finalRootDepths = new Map();
  let rootDepthOneScores = new Map();
  const requiredDepth = maxDepth >= 2 ? 2 : 1;

  for (let depth = 1; depth <= maxDepth; depth += 1) {
    let depthBest = best;
    let depthScore = -Infinity;
    let alpha = -TE_MATE_SCORE;
    const beta = TE_MATE_SCORE;
    let depthFinished = false;

    try {
      const depthRootSearchLimit = depth === 1
        ? state.variant === VARIANTS.darkReveal
          ? rootSearchLimit
          : Math.min(legalMoves.length, Math.max(rootSearchLimit, Math.min(TE_DEPTH_ONE_ROOT_SCAN_LIMIT, legalMoves.length)))
        : rootSearchLimit;
      const rootCandidates = teSelectRootSearchCandidates(legalMoves, best, finalRootScores, depthRootSearchLimit, rootStaticScores, rootDepthOneScores, depth);
      let searchedAtDepth = 0;
      let timedOutAtDepth = 0;
      for (let index = 0; index < rootCandidates.length; index += 1) {
        const candidate = rootCandidates[index];
        const remaining = rootCandidates.length - index;
        const key = teMoveSignature(candidate);
        const previousDeadline = context.deadline;
        if (depth >= 2) {
          context.deadline = Math.min(context.rootDeadline, Date.now() + teRootCandidateTimeSliceMs(depth, context, remaining, options));
        }
        let score;
        try {
          teAssertSearchBudget(context);
          score = teWithSearchCandidate(state, candidate, context, (next) => {
            if (searchedAtDepth === 0) {
              return -teNegamax(next, depth - 1, -beta, -alpha, 1, context);
            }
            let pvsScore = -teNegamax(next, depth - 1, -alpha - 1, -alpha, 1, context);
            if (pvsScore > alpha && pvsScore < beta) {
              context.pvsResearches += 1;
              pvsScore = -teNegamax(next, depth - 1, -beta, -alpha, 1, context);
            }
            return pvsScore;
          });
        } catch (error) {
          context.deadline = previousDeadline;
          if (!(error instanceof TeSearchTimeout)) throw error;
          timedOutAtDepth += 1;
          if (Date.now() >= context.rootDeadline || context.nodes >= context.nodeBudget) break;
          continue;
        }
        context.deadline = previousDeadline;
        searchedAtDepth += 1;
        finalRootScores.set(key, score);
        finalRootSearchedKeys.add(key);
        finalRootDepths.set(key, depth);
        if (depth === 1) rootDepthOneScores.set(key, score);
        if (score > depthScore) {
          depthScore = score;
          depthBest = candidate;
        }
        alpha = Math.max(alpha, score);
      }
      depthFinished = searchedAtDepth > 0 && timedOutAtDepth === 0 && searchedAtDepth >= rootCandidates.length;
      if (searchedAtDepth <= 0) break;
    } catch (error) {
      if (error instanceof TeSearchTimeout) break;
      throw error;
    }

    if (depthFinished) {
      best = depthBest;
      bestScore = depthScore;
      completedDepth = depth;
    } else {
      break;
    }
  }

  if (teComputeStateKey(state) !== rootKey) {
    throw new Error("table engine mutated the root state");
  }

  const shallowFallback = false;
  const anyRequiredDepth = [...finalRootDepths.values()].some((depth) => depth >= requiredDepth);
  const anyPartialSearch = finalRootSearchedKeys.size > 0 && [...finalRootDepths.values()].some((depth) => depth < requiredDepth);

  if (finalRootSearchedKeys.size > 0) {
    const searchedBest = legalMoves
      .filter((candidate) => finalRootSearchedKeys.has(teMoveSignature(candidate)))
      .sort((a, b) =>
        (finalRootScores.get(teMoveSignature(b)) ?? -Infinity) -
        (finalRootScores.get(teMoveSignature(a)) ?? -Infinity) ||
        b.orderScore - a.orderScore
      )[0];
    if (searchedBest) {
      best = searchedBest;
      bestScore = finalRootScores.get(teMoveSignature(best)) ?? bestScore;
    }
  }

  best = teSelectRepetitionVariation(state, legalMoves, best, finalRootScores, context);
  const finalScore =
    finalRootScores.get(teMoveSignature(best)) ??
    (Number.isFinite(bestScore) ? bestScore : (Number.isFinite(best.orderScore) ? best.orderScore : 0));
  const engineBase = {
    type: "table-alpha-beta",
    depth: completedDepth,
    nodes: context.nodes,
    ttHits: context.ttHits,
    sharedTransposition: Boolean(context.ttNamespace),
    pvsResearches: context.pvsResearches,
    hash: "zobrist64",
    searchState: context.searchStateMode,
    madeMoves: context.madeMoves,
    unmadeMoves: context.unmadeMoves,
    clonedSearchStates: context.clonedSearchStates,
    leafSamplesSeen: context.leafSamplesSeen,
    leafSamplesStored: context.leafSamplesStored,
    leafSampleErrors: context.leafSampleErrors,
    singularExtensions: context.singularExtensions,
    nullCuts: context.nullCuts,
    shallowFallback,
    partialDepth: anyPartialSearch || completedDepth < requiredDepth,
    checkThreatDepthBoost: checkExtensionExtraMs > 0 ? checkExtensionExtraMs : null,
    summary: teSummarizeTables(rootTables)
  };
  const bestKey = teMoveSignature(best);
  const hasRepetitionOverride = Boolean(best.repetitionVariation?.avoided);
  const scoredMoves = legalMoves
    .map((candidate) => {
      const key = teMoveSignature(candidate);
      const searchedDepth = finalRootSearchedKeys.has(key) ? (finalRootDepths.get(key) ?? 0) : 0;
      const hasRequiredDepth = searchedDepth >= requiredDepth;
      const incompletePenalty = anyRequiredDepth && !hasRequiredDepth ? TE_INCOMPLETE_ROOT_DEPTH_PENALTY : 0;
      const score = (hasRequiredDepth
        ? (finalRootScores.get(key) ?? rootStaticScores.get(key) ?? 0)
        : (rootStaticScores.get(key) ?? finalRootScores.get(key) ?? 0)) - incompletePenalty;
      return {
        ...candidate,
        searchScore: Math.round(score),
        scoreGap: Math.round(finalScore - score),
        rootOrderScore: Math.round(Number.isFinite(candidate.orderScore) ? candidate.orderScore : 0),
        staticScore: Math.round(candidate.staticScore ?? rootStaticScores.get(key) ?? score),
        staticDelta: Math.round(candidate.staticDelta ?? 0),
        checkThreatExtended: false,
        recommended: key === bestKey,
        engine: {
          ...engineBase,
          depth: searchedDepth,
          searched: searchedDepth > 0,
          requiredDepth,
          partialDepth: searchedDepth < requiredDepth,
          incompleteDepthPenalty: incompletePenalty,
          score: Math.round(score),
          rootStaticEval: Math.round(rootStaticEval),
          rootOrderScore: Math.round(Number.isFinite(candidate.orderScore) ? candidate.orderScore : 0),
          staticScore: Math.round(candidate.staticScore ?? rootStaticScores.get(key) ?? score),
          staticDelta: Math.round(candidate.staticDelta ?? 0),
          checkThreatExtended: false,
          move: key,
          repetitionVariation: key === bestKey ? best.repetitionVariation ?? null : null
        }
      };
    })
    .sort((a, b) => {
      if (hasRepetitionOverride) {
        const recommended = Number(b.recommended) - Number(a.recommended);
        if (recommended) return recommended;
      }
      return b.searchScore - a.searchScore || Number(b.recommended) - Number(a.recommended) || b.orderScore - a.orderScore;
    })
    .map((candidate, index) => ({
      ...candidate,
      rank: index + 1
    }));
  const displayedBest = scoredMoves[0];
  if (displayedBest && !displayedBest.recommended && !hasRepetitionOverride) {
    for (const candidate of scoredMoves) {
      candidate.recommended = candidate === displayedBest;
      candidate.scoreGap = Math.round(displayedBest.searchScore - candidate.searchScore);
      candidate.engine = {
        ...candidate.engine,
        repetitionVariation: candidate === displayedBest ? candidate.engine?.repetitionVariation ?? null : null
      };
    }
  }
  const bestScored = scoredMoves.find((candidate) => candidate.recommended) ?? scoredMoves[0];
  return {
    best: {
      ...bestScored,
      searchScore: Math.round(bestScored?.searchScore ?? finalScore),
      scoreGap: 0,
      engine: {
        ...bestScored.engine,
        score: Math.round(bestScored?.searchScore ?? finalScore),
        move: teMoveSignature(bestScored ?? best),
        repetitionVariation: bestScored?.engine?.repetitionVariation ?? null
      }
    },
    moves: scoredMoves,
    context: engineBase
  };
}

export function evaluateTablePosition(state, perspective = state.turn, weights = null) {
  return teEvaluateClassicalPosition(state, perspective, weights);
}

export function evaluateTableSearchPosition(state, perspective = state.turn, weights = null) {
  const context = { weights: teNormalizeWeights(weights) };
  return Math.round(teEvaluateSearchPosition(state, perspective, 0, context));
}

function teEvaluateClassicalPosition(state, perspective = state.turn, weights = null) {
  if (state.winner) return teTerminalScore(state, perspective, 0);
  const analysis = buildTableAnalysis(state, weights);
  const classical = teScoreSide(analysis, perspective) - teScoreSide(analysis, opponent(perspective));
  return Math.round(classical + teDarkRevealObjectiveDelta(state, perspective, analysis));
}

function teEvaluateSearchPosition(state, perspective = state.turn, ply = 0, context = null) {
  if (state.winner) return teTerminalScore(state, perspective, ply);
  const weights = context?.weights ?? teNormalizeWeights(null);
  const cache = context?.evalCache;
  const cacheKey = cache ? `${teStateKey(state)}|${perspective}` : null;
  if (cacheKey && cache.has(cacheKey)) return cache.get(cacheKey);
  const analysis = buildTableAnalysis(state, weights);
  const classical = teScoreSide(analysis, perspective) - teScoreSide(analysis, opponent(perspective));
  const nnue = teNnueFeatureScore(state, analysis, perspective, weights);
  const blend = Math.min(1.35, Math.max(0, teWeight(weights, "nnueFeatureBlend")));
  const recentExchange = teRecentCaptureExchangeScore(state, analysis, perspective, weights);
  const recentSwing = teRecentCapturedMaterialSwingScore(state, perspective, weights);
  const recentSourceRemoval = teRecentCapturedTacticalSourceScore(state, perspective, weights);
  const darkRevealObjective = teDarkRevealObjectiveDelta(state, perspective, analysis);
  const linearBlend = Math.min(0.35, Math.max(0, teWeight(weights, "linearLeafBlend")));
  const nnueLeafBlend = Math.min(0.35, Math.max(0, teWeight(weights, "nnueLeafBlend")));
  let linearLeaf = 0;
  let nnueLeaf = 0;
  if (linearBlend > 0 || nnueLeafBlend > 0) {
    const leafFeatures = extractLinearLeafFeatures(state, perspective);
    if (linearBlend > 0) {
      const linearWeights = context?.linearLeafWeights ?? linearLeafWeightVector(weights);
      if (context && !context.linearLeafWeights) context.linearLeafWeights = linearWeights;
      linearLeaf = scoreLinearLeafCpu(leafFeatures, linearWeights);
    }
    if (nnueLeafBlend > 0) {
      const nnueScore = scoreNnueLeaf(leafFeatures);
      if (nnueScore !== null) nnueLeaf = nnueScore;
    }
  }
  const score = Math.round(
    classical + nnue * 0.34 * blend + recentExchange + recentSwing + recentSourceRemoval +
    darkRevealObjective + linearLeaf * linearBlend + nnueLeaf * nnueLeafBlend
  );
  teMaybeCollectLeafSample(state, perspective, score, context);
  if (cacheKey) cache.set(cacheKey, score);
  return score;
}

function teMaybeCollectLeafSample(state, perspective, score, context) {
  if (!context?.leafSampleSink || context.leafSamplesStored >= context.leafSampleLimit) return;
  const seen = context.leafSamplesSeen;
  context.leafSamplesSeen += 1;
  // Skip the root/static probes and sample a later evaluated frontier state.
  if (seen % context.leafSampleStride !== context.leafSampleStride - 1) return;
  try {
    context.leafSampleSink({
      features: extractLinearLeafFeatures(state, perspective),
      perspective,
      score,
      ply: Math.max(0, (state.moveLog?.length ?? 0) - (context.rootPly ?? 0))
    });
    context.leafSamplesStored += 1;
  } catch {
    // Sampling is an optional training side channel. A bad consumer must never
    // alter the legal move or the Alpha-Beta result.
    context.leafSampleErrors += 1;
    context.leafSampleSink = null;
  }
}

function teScoreRootStaticCandidate(candidate, state, rootTurn, rootStaticEval, context) {
  const next = teSimulateCandidate(state, candidate);
  const after = teEvaluateSearchPosition(next, rootTurn, 1, context);
  const nextMoveThreat = context?.rootInCheck ? 0 : teOpponentNextMoveThreatPenalty(candidate, state, next, context);
  const safety = teWeight(context, "leafStaticSafety");
  const orderNudge = (Number.isFinite(candidate.orderScore) ? candidate.orderScore : 0) * 0.035;
  const collapse = Math.max(0, rootStaticEval - after);
  return after + orderNudge + teDarkRevealHiddenCaptureTempoBonus(candidate, state, context) -
    collapse * 0.22 * safety - nextMoveThreat;
}

function teDarkRevealObjectiveDelta(state, perspective, analysis = null) {
  if (state.variant !== VARIANTS.darkReveal) return 0;
  const tableAnalysis = analysis ?? buildTableAnalysis(state);
  return teDarkRevealObjectiveSideScore(state, perspective, tableAnalysis) -
    teDarkRevealObjectiveSideScore(state, opponent(perspective), tableAnalysis);
}

function teDarkRevealHiddenCaptureTempoBonus(candidate, state, context = null) {
  if (state.variant !== VARIANTS.darkReveal || !candidate.piece.hidden) return 0;
  const victim = teCapturedPiece(candidate, state);
  if (!victim) return 0;
  if (teIsDarkRevealRoyalTarget(victim)) return 0;
  const victimValue = teTargetPieceValue(victim, state, context);
  if (victimValue < TE_BASE_PIECE_VALUES.bishop) return 0;
  const postMoveValue = tePostMoveCandidateValue(candidate, state, context);
  const inheritedValue = teHiddenMoveTypeValue(candidate.piece);
  const revealCost = Math.max(0, inheritedValue - postMoveValue);
  const tacticalUse = Math.max(0, victimValue - postMoveValue * 0.20);
  return tacticalUse * 1.25 + Math.min(revealCost, victimValue) * 0.35;
}

function teDarkRevealObjectiveSideScore(state, side, analysis) {
  const enemy = opponent(side);
  const enemyRoyal = state.darkReveal?.royal?.[enemy];
  let score = 0;
  if (enemyRoyal?.darkKingCaptured) score += TE_DARK_REVEAL_DARK_KING_OBJECTIVE;
  if (!teHasLivingTrueKing(state, enemy)) score += TE_DARK_REVEAL_TRUE_KING_OBJECTIVE;

  const tables = analysis?.bySide?.[side];
  for (const target of state.pieces.filter((piece) => piece.side === enemy && teIsDarkRevealRoyalTarget(piece))) {
    const targetValue = teDarkRevealRoyalObjectiveValue(target);
    const detail = tables?.details?.[teIndex(target.c, target.r)];
    const attackers = detail?.own ?? [];
    if (attackers.length) {
      const minAttacker = detail.minOwnValue;
      const efficientAttack = Number.isFinite(minAttacker)
        ? Math.max(0.24, Math.min(1.0, targetValue / Math.max(targetValue, minAttacker * 2.2)))
        : 0.35;
      score += targetValue * (target.royalRole === "darkKing" ? 0.34 : 0.26) * efficientAttack;
    }
    const nearest = teNearestNonKingDistance(state, side, target);
    if (Number.isFinite(nearest)) {
      score += Math.max(0, 10 - nearest) * (target.royalRole === "darkKing" ? 34 : 24);
    }
  }
  return score;
}

function teHasLivingTrueKing(state, side) {
  return state.pieces.some((piece) => piece.side === side && piece.type === "king");
}

function teIsDarkRevealRoyalTarget(piece) {
  return Boolean(piece && (piece.type === "king" || piece.royalRole === "darkKing"));
}

function teDarkRevealRoyalObjectiveValue(piece) {
  let value = 0;
  if (piece.type === "king") value += TE_DARK_REVEAL_TRUE_KING_OBJECTIVE;
  if (piece.royalRole === "darkKing") value += TE_DARK_REVEAL_DARK_KING_OBJECTIVE;
  return value || TE_BASE_PIECE_VALUES.king * 0.5;
}

function teNearestNonKingDistance(state, side, target) {
  let nearest = Infinity;
  for (const piece of state.pieces) {
    if (piece.side !== side || piece.type === "king") continue;
    nearest = Math.min(nearest, hexDistance(piece, target));
  }
  return nearest;
}

function teAnnotateRootForcingMoves(state, moves) {
  const enemy = opponent(state.turn);
  for (const candidate of moves) {
    const next = teSimulateCandidate(state, candidate);
    const enemyInCheck = !next.winner && isKingInCheck(enemy, next);
    const isMate = enemyInCheck && teLegalCandidates(next, enemy).length === 0;
    if (next.winner === state.turn || isMate) {
      candidate.rootForceScore = TE_MATE_SCORE;
      candidate.rootForce = "mate";
    } else if (next.winner && next.winner !== "draw") {
      candidate.rootForceScore = -TE_MATE_SCORE;
      candidate.rootForce = "losing-terminal";
    } else if (enemyInCheck) {
      candidate.rootForceScore = 1800 + (teCapturedPiece(candidate, state) ? tePieceValue(teCapturedPiece(candidate, state)) * 0.25 : 0);
      candidate.rootForce = "check";
    } else {
      candidate.rootForceScore = 0;
      candidate.rootForce = null;
    }
  }
}

function teOpponentNextMoveThreatPenalty(candidate, state, next, context = null) {
  const moved = next.pieces.find((piece) => piece.id === candidate.piece.id);
  if (!moved || moved.type === "king") return 0;
  const targetValue = tePieceValue(moved);
  if (targetValue < TE_BASE_PIECE_VALUES.bishop) return 0;

  const scale = Math.max(0.55, teWeight(context, "nextMoveThreatSafety"));
  if (scale <= 0) return 0;

  const enemy = opponent(moved.side);
  const ply = state.moveLog?.length ?? 0;
  const earlyQueenScale = moved.type === "queen" && ply < 24 ? 1.28 : 1;
  let best = 0;

  for (const reply of teLegalCandidates(next, enemy)) {
    if (reply.move.castle) continue;
    const replyNext = teSimulateCandidate(next, reply);
    const movedAfterReply = replyNext.pieces.find((piece) => piece.id === moved.id);
    const attackerAfterReply = replyNext.pieces.find((piece) => piece.id === reply.piece.id);
    if (!movedAfterReply) {
      const attackerValue = tePieceValue(reply.piece);
      const directLoss = teDirectNextMoveCapturePenalty(targetValue, attackerValue, moved.type, state);
      const captureGain = teRecentCaptureGainForPiece(next, moved);
      const netDirectLoss = teNetDirectRecapturePenalty(directLoss, captureGain, targetValue);
      best = Math.max(best, netDirectLoss);
      continue;
    }
    if (!attackerAfterReply) continue;
    const attacksMovedPiece = teAttackSquares(attackerAfterReply, { ...replyNext, turn: enemy })
      .some((square) => square.c === movedAfterReply.c && square.r === movedAfterReply.r);
    if (!attacksMovedPiece) continue;

    const attackerValue = tePieceValue(attackerAfterReply);
    const lowValueChaser = attackerValue <= targetValue * 0.55;
    const sameOrLowerValueChaser = attackerValue <= targetValue * 1.05;
    if (!lowValueChaser && !sameOrLowerValueChaser) continue;

    const tempoLoss = targetValue * (lowValueChaser ? 0.34 : 0.18);
    const valueGap = Math.max(0, targetValue - attackerValue) * (lowValueChaser ? 0.16 : 0.06);
    const captureThreat = teLeastValuableAttacker(replyNext, enemy, movedAfterReply, movedAfterReply.id);
    const directPressure = captureThreat ? Math.max(0, targetValue - tePieceValue(captureThreat) * 0.35) * 0.18 : 0;
    const developedThreat = reply.piece.r === SIDES[reply.piece.side].homeRow ? 18 : 0;
    const rawThreat = tempoLoss + valueGap + directPressure + developedThreat;
    const exchangeRelief = teRecentCaptureThreatRelief(replyNext, movedAfterReply, rawThreat, attackerValue, context?.weights);
    best = Math.max(best, Math.max(0, rawThreat - exchangeRelief) * earlyQueenScale);
  }

  return best * scale;
}

function teDirectNextMoveCapturePenalty(targetValue, attackerValue, targetType, state) {
  const ply = state.moveLog?.length ?? 0;
  const targetScale =
    targetType === "queen" ? 2.10 :
      targetType === "rook" ? 2.35 :
        targetType === "bishop" || targetType === "knight" || targetType === "advisor" ? 7.20 :
          1.0;
  const attackerEfficiency = attackerValue <= targetValue
    ? 1.22
    : Math.max(0.55, Math.min(1.0, targetValue / Math.max(1, attackerValue)));
  const earlyLooseScale = ply < 24 ? 1.12 : 1.0;
  return targetValue * targetScale * attackerEfficiency * earlyLooseScale;
}

function teNetDirectRecapturePenalty(directLoss, captureGain, targetValue) {
  if (captureGain <= 0) return directLoss;
  if (captureGain >= targetValue * 1.5) return Math.min(directLoss, targetValue * 0.35);
  if (captureGain >= targetValue) return Math.min(directLoss, targetValue * 0.80);
  const relief = captureGain * 0.85;
  return Math.max(0, directLoss - relief);
}

function teRecentCaptureExchangeScore(state, analysis, perspective, weights = null) {
  return teRecentCaptureExchangeSideScore(state, analysis, perspective, weights) -
    teRecentCaptureExchangeSideScore(state, analysis, opponent(perspective), weights);
}

function teRecentCapturedMaterialSwingScore(state, perspective, weights = null) {
  const moveLog = state.moveLog ?? [];
  const captured = state.captured ?? [];
  if (moveLog.length < 1 || captured.length < 1) return 0;

  const startMove = Math.max(1, moveLog.length - 2);
  const gain = { red: 0, green: 0 };
  for (const victim of captured) {
    if (victim.capturedOn < startMove) continue;
    const entry = moveLog[victim.capturedOn - 1];
    if (!entry?.side) continue;
    gain[entry.side] += tePieceValue(victim);
  }
  const swing = (gain[perspective] ?? 0) - (gain[opponent(perspective)] ?? 0);
  if (swing === 0) return 0;

  const phase = moveLog.length < 28 ? 1 : moveLog.length < 56 ? 0.72 : 0.45;
  const safetyScale = Math.max(0.65, Math.min(1.15, teWeight(weights, "nextMoveThreatSafety")));
  return Math.sign(swing) * Math.min(520, Math.abs(swing) * 0.68) * phase * safetyScale;
}

function teRecentCapturedTacticalSourceScore(state, perspective, weights = null) {
  const moveLog = state.moveLog ?? [];
  const captured = state.captured ?? [];
  if (moveLog.length < 1 || captured.length < 1) return 0;

  const startMove = Math.max(1, moveLog.length - 2);
  let score = 0;
  for (const victim of captured) {
    if (victim.capturedOn < startMove) continue;
    if (!["knight", "advisor", "bishop"].includes(victim.type)) continue;
    const entry = moveLog[victim.capturedOn - 1];
    if (!entry?.side) continue;
    const potential = teCapturedTacticalSourcePotential(state, victim, weights);
    if (potential <= 0) continue;
    score += entry.side === perspective ? potential : -potential;
  }
  return score;
}

function teCapturedTacticalSourcePotential(state, victim, weights = null) {
  const revived = { ...victim };
  delete revived.capturedOn;
  const reconstructed = {
    ...state,
    turn: victim.side,
    pieces: [...state.pieces.filter((piece) => piece.id !== victim.id), revived]
  };
  const enemy = opponent(victim.side);
  let best = 0;
  for (const move of tePseudoMovesForPiece(revived, reconstructed)) {
    if (getPieceAt(reconstructed.pieces, move.to.c, move.to.r, revived.id)) continue;
    const moved = { ...revived, c: move.to.c, r: move.to.r };
    const virtual = teVirtualStateAfterPseudoMove(reconstructed, revived, move.to);
    const profile = teMovedPieceAttackProfile(moved, virtual, enemy);
    const highFork = profile.forkValue >= TE_BASE_PIECE_VALUES.rook + TE_BASE_PIECE_VALUES.bishop;
    const highTarget = profile.bestValue >= TE_BASE_PIECE_VALUES.rook;
    if (!highFork && !highTarget) continue;
    const value =
      profile.forkValue * 0.14 * teWeight(weights, "tacticalOutpostSupport") +
      profile.bestValue * 0.10 * teWeight(weights, "fullThreatMap");
    best = Math.max(best, value);
  }
  return Math.max(0, Math.min(360, best));
}

function teRecentCaptureExchangeSideScore(state, analysis, side, weights = null) {
  const sideAnalysis = analysis.bySide[side];
  let score = 0;
  for (const piece of state.pieces.filter((item) => item.side === side && item.type !== "king")) {
    const detail = sideAnalysis.details[teIndex(piece.c, piece.r)];
    score += teRecentCaptureUnderAttackCredit(state, piece, detail, weights);
  }
  return score;
}

function teRecentCaptureUnderAttackCredit(state, piece, detail, weights = null) {
  if (!piece || piece.type === "king") return 0;
  const captureGain = teRecentCaptureGainForPiece(state, piece);
  if (captureGain <= 0 || !Number.isFinite(detail?.minEnemyNonKingValue)) return 0;

  const pieceValue = tePieceValue(piece);
  const attackerValue = detail.minEnemyNonKingValue;
  const attackerRelief =
    attackerValue <= pieceValue * 0.55 ? 0.18 :
      attackerValue <= pieceValue * 1.05 ? 0.38 :
        0.72;
  const defended = Number.isFinite(detail?.minOwnNonKingValue);
  const defenseCredit = defended ? Math.min(pieceValue * 0.18, Math.max(24, pieceValue - detail.minOwnNonKingValue) * 0.08) : 0;
  const continuation = teRecentCaptureContinuationCredit(state, piece, opponent(piece.side));
  const scale = Math.max(0.55, teWeight(weights, "nextMoveThreatSafety"));
  return Math.min(pieceValue * 1.20, captureGain * attackerRelief + continuation * 0.45 + defenseCredit) * scale;
}

function teRecentCaptureThreatRelief(state, target, baseThreat, attackerValue, weights = null) {
  if (!target || baseThreat <= 0) return 0;
  const captureGain = teRecentCaptureGainForPiece(state, target);
  if (captureGain <= 0) return 0;
  const targetValue = tePieceValue(target);
  const attackerRelief =
    attackerValue <= targetValue * 0.55 ? 0.16 :
      attackerValue <= targetValue * 1.05 ? 0.34 :
        0.70;
  const continuation = teRecentCaptureContinuationCredit(state, target, opponent(target.side));
  const scale = Math.max(0.55, teWeight(weights, "nextMoveThreatSafety"));
  return Math.min(baseThreat * 0.78, (captureGain * attackerRelief + continuation * 0.42) * scale);
}

function teRecentCaptureLossRelief(state, target, baseLoss, attackerValue, weights = null) {
  if (!target || baseLoss <= 0) return 0;
  const captureGain = teRecentCaptureGainForPiece(state, target);
  if (captureGain <= 0) return 0;
  const targetValue = tePieceValue(target);
  const attackerRelief =
    attackerValue <= targetValue * 0.55 ? 0.24 :
      attackerValue <= targetValue * 1.05 ? 0.46 :
        0.72;
  const scale = Math.max(0.55, teWeight(weights, "nextMoveThreatSafety"));
  return Math.min(baseLoss * 0.62, captureGain * attackerRelief * scale);
}

function teRecentCaptureGainForPiece(state, piece, maxPlies = 2) {
  const moveLog = state.moveLog ?? [];
  const captured = state.captured ?? [];
  if (!piece || moveLog.length < 1 || !captured.length) return 0;

  const start = Math.max(0, moveLog.length - maxPlies - 1);
  let gain = 0;
  for (let index = start; index < moveLog.length; index += 1) {
    const entry = moveLog[index];
    if (entry?.pieceId !== piece.id) continue;
    const moveNumber = index + 1;
    for (const victim of captured) {
      if (victim.capturedOn === moveNumber) gain += tePieceValue(victim);
    }
  }
  return gain;
}

function teRecentCaptureContinuationCredit(state, piece, attackingSide) {
  if (!piece || piece.type === "king") return 0;
  const targetValue = tePieceValue(piece);
  let best = 0;
  for (const candidate of teLegalCandidates(state, piece.side)) {
    if (candidate.piece.id !== piece.id) continue;
    const victim = teCapturedPiece(candidate, state);
    const next = teSimulateCandidate(state, candidate);
    const moved = next.pieces.find((item) => item.id === piece.id);
    if (!moved) continue;
    const attacker = teLeastValuableAttacker(next, attackingSide, moved, moved.id);
    const escapeCredit = !attacker
      ? targetValue * 0.26
      : tePieceValue(attacker) > targetValue ? targetValue * 0.12 : 0;
    const counterCredit = victim ? Math.min(targetValue, teTargetPieceValue(victim, state) * 0.62) : 0;
    best = Math.max(best, escapeCredit + counterCredit);
  }
  return best;
}

export function buildTableAnalysis(state, weights = null) {
  const normalizedWeights = teNormalizeWeights(weights);
  teUpdatePawnAdvanceScale(normalizedWeights.pawnAdvanceValue ?? 1.0);
  const attacks = {
    red: teCollectAttacks(state, "red"),
    green: teCollectAttacks(state, "green")
  };
  return {
    key: teStateKey(state),
    bySide: {
      red: teBuildSideTables(state, attacks, "red", normalizedWeights),
      green: teBuildSideTables(state, attacks, "green", normalizedWeights)
    }
  };
}

function teNegamax(state, depth, alpha, beta, ply, context, options = {}) {
  teAssertSearchBudget(context);
  if (state.winner) return teTerminalScore(state, state.turn, ply);
  if (depth <= 0) return teQuiescence(state, alpha, beta, ply, context, context.qDepth);

  const originalAlpha = alpha;
  const key = teStateKey(state);
  const cached = context.tt.get(key);
  if (cached && cached.depth >= depth) {
    context.ttHits += 1;
    if (cached.flag === "exact") return cached.score;
    if (cached.flag === "lower" && cached.score >= beta) return cached.score;
    if (cached.flag === "upper" && cached.score <= alpha) return cached.score;
  }

  const tables = buildTableAnalysis(state, context.weights).bySide[state.turn];
  const staticEval = teEvaluateSearchPosition(state, state.turn, ply, context);
  if (teCanUseNullMovePruning(state, depth, beta, ply, context, staticEval, options)) {
    const reduction = teNullMoveReduction(depth, context);
    const nullState = teMakeNullMoveState(state);
    const nullScore = -teNegamax(
      nullState,
      Math.max(0, depth - 1 - reduction),
      -beta,
      -beta + 1,
      ply + 1,
      context,
      { ...options, allowNull: false, allowSingular: false }
    );
    if (nullScore >= beta) {
      context.nullCuts += 1;
      return beta;
    }
  }

  const moves = teSelectSearchMoves(
    teOrderedMoves(state, tables, context.history, cached?.bestMove, context),
    context.searchBranchLimit,
    ply === 1
  );
  if (!moves.length) {
    return isKingInCheck(state.turn, state) ? -TE_MATE_SCORE + ply : 0;
  }

  let bestScore = -TE_MATE_SCORE;
  let bestMove = null;
  for (let moveIndex = 0; moveIndex < moves.length; moveIndex += 1) {
    const candidate = moves[moveIndex];
    const extension = teSearchExtension(candidate, state, moves, depth, ply, context, cached, options);
    const wasCapture = Boolean(teCapturedPiece(candidate, state));
    const score = teWithSearchCandidate(state, candidate, context, (next) => {
      if (moveIndex === 0) {
        return -teNegamax(next, depth - 1 + extension, -beta, -alpha, ply + 1, context, options);
      }
      let pvsScore = -teNegamax(next, depth - 1 + extension, -alpha - 1, -alpha, ply + 1, context, options);
      if (pvsScore > alpha && pvsScore < beta) {
        context.pvsResearches += 1;
        pvsScore = -teNegamax(next, depth - 1 + extension, -beta, -alpha, ply + 1, context, options);
      }
      return pvsScore;
    });
    if (score > bestScore) {
      bestScore = score;
      bestMove = candidate;
    }
    alpha = Math.max(alpha, score);
    if (alpha >= beta) {
      if (!wasCapture) {
        const keyText = teHistoryKey(candidate);
        context.history.set(keyText, (context.history.get(keyText) ?? 0) + depth * depth);
      }
      break;
    }
  }

  const flag = bestScore <= originalAlpha ? "upper" : bestScore >= beta ? "lower" : "exact";
  teStoreTransposition(context, key, {
    depth,
    score: bestScore,
    flag,
    bestMove: bestMove ? teMoveSignature(bestMove) : null
  });
  return bestScore;
}

function teCanUseNullMovePruning(state, depth, beta, ply, context, staticEval, options = {}) {
  const scale = teWeight(context, "nullMovePruning");
  if (options.allowNull === false || scale <= 0) return false;
  if (depth < 3 || ply <= 0 || state.pendingPromotion) return false;
  if (isKingInCheck(state.turn, state)) return false;
  if (teNonKingMaterial(state, state.turn) < TE_BASE_PIECE_VALUES.rook + TE_BASE_PIECE_VALUES.bishop) return false;
  const margin = Math.max(45, 125 / Math.max(0.35, scale));
  return staticEval >= beta + margin;
}

function teNullMoveReduction(depth, context) {
  const scale = teWeight(context, "nullMovePruning");
  if (depth >= 5 && scale >= 1.15) return 2;
  return 1;
}

function teMakeNullMoveState(state) {
  return {
    ...state,
    turn: opponent(state.turn),
    selectedId: null,
    pendingPromotion: null,
    enPassant: null
  };
}

function teSearchExtension(candidate, state, moves, depth, ply, context, cached, options = {}) {
  let extension = 0;
  if (teShouldHardExtendCheck(candidate, state, depth, ply)) {
    extension = 1;
  }
  if (teIsSingularMove(candidate, state, moves, depth, ply, context, cached, options)) {
    extension = Math.max(extension, 1);
  }
  if (extension < 1 && teShouldExtendForcingCheck(candidate, state, depth, ply, context)) {
    extension = 1;
  }
  return extension;
}

function teShouldHardExtendCheck(candidate, state, depth, ply) {
  if (depth < 1 || ply !== 1) return false;
  return teGivesCheck(candidate, state);
}

function teIsSingularMove(candidate, state, moves, depth, ply, context, cached, options = {}) {
  const scale = teWeight(context, "singularExtension");
  if (options.allowSingular === false || scale <= 0) return false;
  if (!cached?.bestMove || teMoveSignature(candidate) !== cached.bestMove) return false;
  if (depth < 3 || ply > 8 || moves.length < 2 || context.singularTests > 48) return false;
  if (cached.depth < depth - 2 || !Number.isFinite(cached.score)) return false;

  const staticRunnerUp = moves
    .filter((move) => teMoveSignature(move) !== cached.bestMove)
    .slice(0, 6)
    .reduce((best, move) => Math.max(best, Number.isFinite(move.orderScore) ? move.orderScore : -Infinity), -Infinity);
  if (Number.isFinite(staticRunnerUp) && candidate.orderScore < staticRunnerUp + 90 / Math.max(0.5, scale)) return false;

  context.singularTests += 1;
  const margin = (70 + depth * 22) / Math.max(0.45, scale);
  const threshold = cached.score - margin;
  const exclusionDepth = Math.max(0, depth - 3);
  for (const alternative of moves.slice(0, 8)) {
    if (teMoveSignature(alternative) === cached.bestMove) continue;
    const score = teWithSearchCandidate(state, alternative, context, (next) => -teNegamax(
      next,
      exclusionDepth,
      -threshold - 1,
      -threshold,
      ply + 1,
      context,
      { ...options, allowSingular: false, allowNull: false }
    ));
    if (score > threshold) return false;
  }

  context.singularExtensions += 1;
  return true;
}

function teShouldExtendForcingCheck(candidate, state, depth, ply, context) {
  const scale = teWeight(context, "forcingCheckExtension");
  if (scale <= 0 || depth < 2 || ply > 8) return false;
  if (!teGivesCheck(candidate, state)) return false;
  const victim = teCapturedPiece(candidate, state);
  const tradeScore = victim ? teStaticExchangeScore(candidate, state, 5, context) : 0;
  const exposure = tePostMoveExposure(candidate, state);
  const checkScore = teCheckMoveScore(candidate, state, exposure, tradeScore, victim, context);
  return checkScore * scale >= 160 || (victim && tradeScore >= -tePieceValue(candidate.piece) * 0.18);
}

function teQuiescence(state, alpha, beta, ply, context, depth) {
  teAssertSearchBudget(context);
  if (state.winner) return teTerminalScore(state, state.turn, ply);
  const inCheck = isKingInCheck(state.turn, state);
  if (inCheck && teLegalCandidates(state, state.turn).length === 0) return -TE_MATE_SCORE + ply;
  const standPat = teEvaluateSearchPosition(state, state.turn, ply, context);
  if (!inCheck) {
    if (standPat >= beta) return beta;
    alpha = Math.max(alpha, standPat);
  }
  if (depth <= 0) return inCheck ? standPat : alpha;

  const tables = buildTableAnalysis(state, context.weights).bySide[state.turn];
  const allMoves = teOrderedMoves(state, tables, context.history, null, context);
  const noisy = allMoves.filter((candidate) => teIsNoisyMove(candidate, state, context.weights));
  const hanging = teMostUrgentHangingPiece(state, tables);
  const moves = inCheck
    ? allMoves
    : hanging
      ? allMoves.filter((candidate) => teIsNoisyMove(candidate, state, context.weights) || candidate.piece.id === hanging.id)
      : noisy;

  for (const candidate of moves.slice(0, context.qBranchLimit ?? 14)) {
    if (ply > 8 && !teCapturedPiece(candidate, state)) continue;
    const score = teWithSearchCandidate(state, candidate, context, (next) =>
      -teQuiescence(next, -beta, -alpha, ply + 1, context, depth - 1)
    );
    if (score >= beta) return beta;
    alpha = Math.max(alpha, score);
  }
  return alpha;
}

function teBuildSideTables(state, attacks, side, weights = TE_DEFAULT_WEIGHTS) {
  const enemy = opponent(side);
  const base = teZeroTable();
  const control = teZeroTable();
  const weighted = teZeroTable();
  const details = teBuildControlDetails(attacks, side);
  const derived = Object.fromEntries(TE_PIECE_TYPES.map((type) => [type, teZeroTable()]));
  const summary = {
    material: 0,
    tableScore: 0,
    hangingPenalty: 0,
    kingSafety: 0,
    mobility: 0,
    tacticalRisk: 0,
    lineTactics: 0,
    openingDiscipline: 0,
    attackedPieces: [],
    targets: []
  };

  for (const piece of state.pieces) {
    if (piece.side === side && piece.type !== "king") {
      summary.material += tePieceValue(piece);
      summary.mobility += teMobilityBonus(piece, state);
    }
  }

  for (const attack of attacks[side]) {
    for (const square of attack.squares) {
      const idx = teIndex(square.c, square.r);
      const scale = teAttackSquareWeightScale(attack, square);
      const gain = attack.coverageWeight * scale;
      const weightedGain = attack.lowControlWeight * scale;
      base[idx] += gain * teCenterWeight(square.c, square.r);
      control[idx] += teAttackSquareControlWeight(attack, square);
      weighted[idx] += weightedGain;
    }
  }

  for (const attack of attacks[enemy]) {
    for (const square of attack.squares) {
      const idx = teIndex(square.c, square.r);
      const scale = teAttackSquareWeightScale(attack, square);
      const loss = attack.coverageWeight * scale;
      const weightedLoss = attack.lowControlWeight * scale;
      base[idx] -= loss * teCenterWeight(square.c, square.r);
      control[idx] -= teAttackSquareControlWeight(attack, square);
      weighted[idx] -= weightedLoss;
    }
  }

  for (const piece of state.pieces) {
    if (piece.side !== enemy || piece.type === "king") continue;
    const idx = teIndex(piece.c, piece.r);
    const square = details[idx];
    if (control[idx] <= 0 || square.minOwnValue >= square.minEnemyValue) {
      base[idx] -= tePieceValue(piece) * 0.08;
    }
  }

  for (const type of TE_PIECE_TYPES) {
    derived[type] = base.slice();
  }

  const targets = teSelectRepresentativeSquares(base, 12);
  summary.targets = targets.map(({ c, r, value }) => ({ c, r, value: Math.round(value), control: control[teIndex(c, r)] }));
  teAddPreparationBonuses(state, side, targets, derived);
  teAddTacticalOutpostSupport(state, side, control, weighted, details, derived, weights);
  teAddTacticalOutpostDenial(state, side, control, weighted, details, derived, summary, weights);
  teAddThreatBonuses(state, side, attacks, details, derived, weights);
  summary.tacticalRisk += teFullThreatFeatureScore(state, side, details, weights);
  teAddLineTactics(state, side, derived, summary, weights);
  teAddProtectionAndEscapeBonuses(state, side, control, weighted, details, attacks, derived, summary);
  teAddPassedPawnBonuses(state, side, control, weighted, derived, summary, weights);
  summary.kingSafety = teKingSafety(state, side, control, details, weights);

  for (const piece of state.pieces.filter((item) => item.side === side)) {
    const idx = teIndex(piece.c, piece.r);
    summary.tableScore += base[idx] * 0.30 + (derived[piece.type]?.[idx] ?? 0) * 0.16;
    if (piece.type === "pawn") summary.tableScore += tePawnStructureScore(piece, state, weights);
    else summary.tableScore += teDevelopmentScore(piece, state) * teWeight(weights, "developmentTempo");
  }

  summary.tacticalRisk += teMajorExposurePenalty(state, side, details) * teWeight(weights, "exposurePenalty");
  summary.openingDiscipline += teOpeningDisciplinePenalty(state, side, weights);

  return { side, base, control, weighted, details, derived, summary, weights };
}

function teAddPreparationBonuses(state, side, targets, derived) {
  if (!targets.length) return;
  const targetValues = new Map(targets.map(({ c, r, value }) => [coordKey(c, r), Math.abs(value)]));
  for (const piece of state.pieces.filter((item) => item.side === side)) {
    for (const move of tePseudoMovesForPiece(piece, state)) {
      const moved = { ...piece, c: move.to.c, r: move.to.r };
      const virtual = teVirtualStateAfterPseudoMove(state, piece, move.to);
      let bonus = 0;
      for (const square of teAttackSquares(moved, virtual)) {
        bonus += (targetValues.get(coordKey(square.c, square.r)) ?? 0) * 0.30;
      }
      if (bonus > 0) derived[piece.type][teIndex(move.to.c, move.to.r)] += bonus;
    }
  }
}

function teAddTacticalOutpostSupport(state, side, control, weighted, details, derived, weights = null) {
  const scale = teWeight(weights, "tacticalOutpostSupport");
  if (scale <= 0) return;
  const enemy = opponent(side);
  const tacticalPieces = state.pieces.filter((piece) =>
    piece.side === side &&
    ["knight", "advisor", "bishop"].includes(piece.type)
  );

  for (const piece of tacticalPieces) {
    for (const move of tePseudoMovesForPiece(piece, state)) {
      if (getPieceAt(state.pieces, move.to.c, move.to.r, piece.id)) continue;
      const targetIdx = teIndex(move.to.c, move.to.r);
      const detail = details[targetIdx];
      const moved = { ...piece, c: move.to.c, r: move.to.r };
      const virtual = teVirtualStateAfterPseudoMove(state, piece, move.to);
      const profile = teMovedPieceAttackProfile(moved, virtual, enemy);
      const givesCheck = teGivesCheck({ piece, move }, state);
      const forkPressure = profile.forkValue > TE_BASE_PIECE_VALUES.rook + TE_BASE_PIECE_VALUES.bishop;
      const highTarget = profile.bestValue >= TE_BASE_PIECE_VALUES.rook;
      if (!givesCheck && !forkPressure && !highTarget) continue;

      const highEnemyControl = detail.enemy.some((record) => record.value >= TE_BASE_PIECE_VALUES.rook);
      const underProtected = control[targetIdx] < 0 || weighted[targetIdx] < -0.2 || detail.minEnemyValue < tePieceValue(piece);
      if (!highEnemyControl && !underProtected) continue;

      const tacticValue =
        (givesCheck ? 150 : 0) +
        profile.forkValue * 0.18 +
        profile.bestValue * 0.10 +
        Math.max(0, tePieceValue(piece) - detail.minEnemyValue) * 0.10;
      if (tacticValue <= 0) continue;
      const supportNeed = tacticValue * scale * (highEnemyControl ? 1.25 : 1.0);

      derived[piece.type][targetIdx] += supportNeed * 0.10;
      for (const defender of state.pieces.filter((item) => item.side === side && item.id !== piece.id)) {
        for (const guardMove of tePseudoMovesForPiece(defender, state)) {
          const occupant = getPieceAt(state.pieces, guardMove.to.c, guardMove.to.r, defender.id);
          if (occupant?.side === side) continue;
          const guardVirtual = teVirtualStateAfterPseudoMove(state, defender, guardMove.to);
          const movedDefender = guardVirtual.pieces.find((item) => item.id === defender.id);
          if (!movedDefender) continue;
          if (!teAttackSquares(movedDefender, guardVirtual).some((square) => square.c === move.to.c && square.r === move.to.r)) continue;
          const defenderValue = tePieceValue(defender);
          const efficiency = Math.max(0.22, Math.min(1.15, (tePieceValue(piece) + profile.bestValue * 0.28) / Math.max(1, defenderValue)));
          const guardIdx = teIndex(guardMove.to.c, guardMove.to.r);
          derived[defender.type][guardIdx] += supportNeed * 0.13 * efficiency;
        }
      }
    }
  }
}

function teAddTacticalOutpostDenial(state, side, control, weighted, details, derived, summary, weights = null) {
  const scale = teWeight(weights, "denyTacticalOutpost");
  if (scale <= 0) return;
  const enemy = opponent(side);
  const enemyTacticalPieces = state.pieces.filter((piece) =>
    piece.side === enemy &&
    ["knight", "advisor", "bishop"].includes(piece.type)
  );

  for (const enemyPiece of enemyTacticalPieces) {
    for (const move of tePseudoMovesForPiece(enemyPiece, { ...state, turn: enemy })) {
      if (getPieceAt(state.pieces, move.to.c, move.to.r, enemyPiece.id)) continue;
      const targetIdx = teIndex(move.to.c, move.to.r);
      const detail = details[targetIdx];
      const movedEnemy = { ...enemyPiece, c: move.to.c, r: move.to.r };
      const virtual = teVirtualStateAfterPseudoMove(state, enemyPiece, move.to);
      const profile = teMovedPieceAttackProfile(movedEnemy, virtual, side);
      const givesCheck = teGivesCheck({ piece: enemyPiece, move }, { ...state, turn: enemy });
      const forkPressure = profile.forkValue > TE_BASE_PIECE_VALUES.rook + TE_BASE_PIECE_VALUES.bishop;
      const highTarget = profile.bestValue >= TE_BASE_PIECE_VALUES.rook;
      if (!givesCheck && !forkPressure && !highTarget) continue;

      const enemyPieceValue = tePieceValue(enemyPiece);
      const tacticValue =
        (givesCheck ? 170 : 0) +
        profile.forkValue * 0.16 +
        profile.bestValue * 0.10 +
        Math.max(0, profile.bestValue - enemyPieceValue * 0.45) * 0.10;
      if (tacticValue <= 0) continue;

      const lowControl = Number.isFinite(detail.minOwnNonKingValue) ? detail.minOwnNonKingValue : Infinity;
      const alreadyDenied = lowControl <= enemyPieceValue;
      const denyNeed = tacticValue * scale * (alreadyDenied ? 0.52 : 1.0) * (control[targetIdx] < 0 ? 1.18 : 1.0);

      if (alreadyDenied) {
        const lowEfficiency = Math.max(0.35, Math.min(1.25, enemyPieceValue / Math.max(1, lowControl)));
        summary.tacticalRisk += denyNeed * 0.055 * lowEfficiency;
      }

      for (const defender of state.pieces.filter((piece) => piece.side === side && piece.type !== "king")) {
        for (const guardMove of tePseudoMovesForPiece(defender, state)) {
          const occupant = getPieceAt(state.pieces, guardMove.to.c, guardMove.to.r, defender.id);
          if (occupant?.side === side) continue;
          const guardVirtual = teVirtualStateAfterPseudoMove(state, defender, guardMove.to);
          const movedDefender = guardVirtual.pieces.find((piece) => piece.id === defender.id);
          if (!movedDefender) continue;
          if (!teAttackSquares(movedDefender, guardVirtual).some((square) => square.c === move.to.c && square.r === move.to.r)) continue;
          const defenderValue = tePieceValue(defender);
          const lowPieceEfficiency = Math.max(0.22, Math.min(1.45, enemyPieceValue / Math.max(1, defenderValue)));
          const guardDetail = details[teIndex(guardMove.to.c, guardMove.to.r)];
          const safety = guardDetail?.minEnemyNonKingValue < defenderValue ? 0.55 : 1.0;
          const guardIdx = teIndex(guardMove.to.c, guardMove.to.r);
          derived[defender.type][guardIdx] += denyNeed * 0.14 * lowPieceEfficiency * safety;
        }
      }
    }
  }
}

function teAddThreatBonuses(state, side, attacks, details, derived, weights) {
  const enemyPieces = new Map(
    state.pieces
      .filter((piece) => piece.side === opponent(side))
      .map((piece) => [coordKey(piece.c, piece.r), piece])
  );
  for (const attack of attacks[side]) {
    for (const square of attack.squares) {
      const victim = enemyPieces.get(coordKey(square.c, square.r));
      if (!victim || victim.type === "king") continue;
      const victimValue = teTargetPieceValue(victim, state, weights);
      const attackerValue = attack.value;
      const detail = details[teIndex(square.c, square.r)];
      const recaptureRisk = detail.minEnemyValue < Infinity ? Math.max(0, attackerValue - detail.minEnemyValue) * 0.18 : 0;
      const bonus = 0.20 * Math.max(victimValue, 2 * victimValue - attackerValue) - recaptureRisk;
      const highDefenderBonus = teHighValueDefenderTargetBonus(
        attack,
        victim,
        detail,
        teWeight(weights, "highDefenderAttack")
      );
      derived[attack.type][teIndex(square.c, square.r)] += bonus;
      if (highDefenderBonus > 0) derived[attack.type][teIndex(square.c, square.r)] += highDefenderBonus;
    }
  }
}

function teHighValueDefenderTargetBonus(attack, victim, detail, scale = 1) {
  if (!scale || victim.type === "king") return 0;
  const victimValue = tePieceValue(victim);
  const attackerValue = attack.value;
  const highDefender = teHighestNonKingControlValue(detail.enemy);
  if (!Number.isFinite(highDefender) || highDefender < victimValue * 1.8 || highDefender < TE_BASE_PIECE_VALUES.bishop) return 0;

  const countGap = Math.max(0, detail.enemy.length - detail.own.length);
  const attackerFit = attackerValue <= victimValue * 1.65 ? 1 : 0.45;
  const defenderTension = Math.min(highDefender - victimValue, highDefender * 0.55);
  return Math.max(0, defenderTension * 0.035 + victimValue * 0.045 - countGap * 8) * attackerFit * scale;
}

function teFullThreatFeatureScore(state, side, details, weights = null) {
  const scale = teWeight(weights, "fullThreatMap");
  if (scale <= 0) return 0;
  let score = 0;
  for (const piece of state.pieces) {
    if (piece.type === "king") continue;
    const detail = details[teIndex(piece.c, piece.r)];
    const value = teTargetPieceValue(piece, state, weights);
    if (piece.side === side) {
      const minEnemy = detail.minEnemyNonKingValue;
      if (Number.isFinite(minEnemy)) {
        const defended = Number.isFinite(detail.minOwnNonKingValue);
        const looseScale = defended ? 0.52 : 1;
        score -= Math.max(0, value * 0.18 + (value - minEnemy) * 0.16) * looseScale;
      }
    } else {
      const minOwn = detail.minOwnNonKingValue;
      if (Number.isFinite(minOwn)) {
        const defender = detail.minEnemyNonKingValue;
        const defenderRelief = Number.isFinite(defender) ? Math.min(value * 0.10, defender * 0.08) : 0;
        score += Math.max(0, value * 0.12 + (value - minOwn) * 0.15 - defenderRelief);
      }
    }
  }
  return score * 0.22 * scale;
}

function teHighValueDefenderCaptureBonus(candidate, state, victim, tables, tradeScore, scale = 1) {
  if (!scale || !victim || victim.type === "king") return 0;
  const detail = tables.details[teIndex(candidate.move.to.c, candidate.move.to.r)];
  const victimValue = teTargetPieceValue(victim, state, tables?.weights);
  const moverValue = tePieceValue(candidate.piece);
  const highDefender = teHighestNonKingControlValue(detail.enemy);
  if (!Number.isFinite(highDefender) || highDefender < victimValue * 1.8 || highDefender < TE_BASE_PIECE_VALUES.bishop) return 0;

  const fullExchange = teStaticExchangeScore(candidate, state, 7, tables?.weights);
  const toleratedLoss = Math.min(victimValue * 0.45, moverValue * 0.22);
  if (fullExchange < -toleratedLoss) return fullExchange * 0.55 * scale;

  const countGap = Math.max(0, detail.enemy.length - detail.own.length);
  const defenderTension = Math.min(highDefender - victimValue, highDefender * 0.55);
  const exchangeConfidence = fullExchange >= 0 ? 1 : Math.max(0.25, 1 + fullExchange / Math.max(toleratedLoss, 1));
  return Math.max(0, defenderTension * 0.18 + victimValue * 0.32 - countGap * 10) * exchangeConfidence * scale;
}

function teCompositeTradeScore(candidate, state, victim, tables, immediateTrade, exchangeTrade) {
  if (!victim || victim.type === "king") return Math.min(immediateTrade, exchangeTrade);
  const detail = tables.details[teIndex(candidate.move.to.c, candidate.move.to.r)];
  const victimValue = teTargetPieceValue(victim, state, tables?.weights);
  const moverValue = tePieceValue(candidate.piece);
  const highDefender = teHighestNonKingControlValue(detail.enemy);
  const isHighDefenderTarget =
    Number.isFinite(highDefender) &&
    highDefender >= TE_BASE_PIECE_VALUES.bishop &&
    highDefender >= victimValue * 1.8;
  if (!isHighDefenderTarget) return Math.min(immediateTrade, exchangeTrade);

  const toleratedLoss = Math.min(victimValue * 0.45, moverValue * 0.22);
  if (exchangeTrade >= -toleratedLoss) return exchangeTrade;
  return Math.min(immediateTrade, exchangeTrade);
}

function teHighestNonKingControlValue(records) {
  let value = -Infinity;
  for (const record of records ?? []) {
    if (record.type === "king") continue;
    value = Math.max(value, record.value);
  }
  return value;
}

function teIsPawnBlockedColumnLine(dir, hits) {
  if (dir.mode !== "rook" || dir.vector[0] !== 0) return false;
  return hits.some((hit) => hit?.piece?.type === "pawn");
}

function teAddLineTactics(state, side, derived, summary, weights) {
  const enemy = opponent(side);
  for (const slider of state.pieces.filter((piece) => piece.side === side && teIsLinePiece(piece))) {
    for (const dir of teLineDirectionsForPiece(slider)) {
      const line = teScanLine(slider, dir, state, 3);
      if (line.hits.length < 2) continue;
      if (teIsPawnBlockedColumnLine(dir, line.hits)) continue;
      const [front, back, third] = line.hits;
      if (front.piece.side === side && back.piece.side === enemy) {
        teRewardBatteryAndDiscovery(slider, front.piece, back.piece, front, back, state, derived, summary, weights);
      } else if (front.piece.side === enemy && back.piece.side === enemy) {
        teRewardPinOrSkewer(slider, front.piece, back.piece, third?.piece ?? null, front, back, derived, summary, weights);
      } else if (front.piece.side === enemy && back.piece.side === side) {
        teRewardLineBlockadePressure(slider, front.piece, back.piece, front, back, derived, summary, weights);
      }
    }
  }

  for (const slider of state.pieces.filter((piece) => piece.side === enemy && teIsLinePiece(piece))) {
    for (const dir of teLineDirectionsForPiece(slider)) {
      const line = teScanLine(slider, dir, state, 3);
      if (line.hits.length < 2) continue;
      if (teIsPawnBlockedColumnLine(dir, line.hits)) continue;
      const [front, back] = line.hits;
      if (front?.piece.side === side && front.piece.type !== "king") {
        teRewardEscapesFromEnemyLine(slider, front.piece, line, state, derived, summary, weights);
        teRewardActiveLineBlocks(slider, front.piece, line, state, side, derived, summary, weights);
        if (back?.piece.side === side && back.piece.type !== "king") {
          teRewardRearProtectorLineChoices(slider, front.piece, back.piece, back, line, state, derived, summary, weights);
        }
      } else if (front?.piece.side === enemy && back?.piece.side === side && back.piece.type !== "king") {
        teRewardEscapesFromEnemyRearLine(slider, front.piece, back.piece, back, line, state, derived, summary, weights);
      }
    }
  }

  teRewardActivePinMoves(state, side, derived, summary, weights);
  teRewardParallelThreatEscapes(state, side, derived, summary, weights);
}

function teRewardActivePinMoves(state, side, derived, summary, weights) {
  for (const piece of state.pieces.filter((item) => item.side === side && teIsLinePiece(item))) {
    for (const move of tePseudoMovesForPiece(piece, state)) {
      const occupant = getPieceAt(state.pieces, move.to.c, move.to.r, piece.id);
      if (occupant) continue;
      const virtual = teVirtualStateAfterPseudoMove(state, piece, move.to);
      const moved = virtual.pieces.find((item) => item.id === piece.id);
      if (!moved) continue;

      const pins = [];
      const discoveries = [];
      for (const dir of teLineDirectionsForPiece(moved)) {
        const line = teScanLine(moved, dir, virtual, 3);
        if (line.hits.length < 2) continue;
        if (teIsPawnBlockedColumnLine(dir, line.hits)) continue;
        const [front, back, third] = line.hits;
        if (front.piece.side === opponent(side) && back.piece.side === opponent(side)) {
          const value = teActivePinScore(moved, front.piece, back.piece, dir, front.steps, back.steps, weights, third?.piece ?? null);
          if (value > 0) pins.push({ value, mode: dir.mode });
        } else if (front.piece.side === side && back.piece.side === opponent(side)) {
          const value = teActiveDiscoveryScore(moved, front.piece, back.piece, dir, front.steps, back.steps, weights, virtual);
          if (value > 0) discoveries.push({ value, mode: dir.mode });
        }
      }

      if (["queen", "bishop"].includes(moved.type)) {
        for (const dir of BISHOP_DIRS.map((bishopDir) => ({ ...bishopDir, mode: "bishop" }))) {
          const value = teActiveParallelDiscoveryScore(moved, dir, virtual, side, weights);
          if (value > 0) discoveries.push({ value, mode: "parallel-bishop" });
        }
      }

      if (!pins.length && !discoveries.length) continue;
      let bonus = pins.reduce((sum, pin) => sum + pin.value, 0);
      bonus += discoveries.reduce((sum, discovery) => sum + discovery.value, 0);
      if (pins.length >= 2) bonus += Math.min(70, bonus * 0.12 + pins.length * 9);
      if (discoveries.length >= 2) bonus += Math.min(120, discoveries.reduce((sum, discovery) => sum + discovery.value, 0) * 0.22 + discoveries.length * 18);
      derived[piece.type][teIndex(move.to.c, move.to.r)] += bonus;
      summary.lineTactics += bonus * 0.22;
    }
  }

  teRewardParallelPinMoves(state, side, derived, summary, weights);
}

function teActivePinScore(attacker, front, back, dir, frontSteps, backSteps, weights, third = null) {
  if (front.type === "king" || back.type === "king") return 0;
  const frontValue = tePieceValue(front);
  const backValue = tePieceValue(back);
  const thirdValue = third?.side === front.side ? tePieceValue(third) : 0;
  const attackerValue = tePieceValue(attacker);
  const frontCannotContestLine = !tePieceSupportsLineMode(front, dir.mode);
  const backCanFireLine = tePieceSupportsLineMode(back, dir.mode);
  const modeFit = frontCannotContestLine ? 1.18 : 0.48;
  const layerScale = thirdValue > 0 ? 0.72 : 1;
  const targetValue = frontValue * 0.55 + backValue * 0.42 + Math.max(0, backValue - frontValue) * 0.22 + thirdValue * 0.12;
  const distanceScale = teDistanceLineScale(frontSteps) * Math.max(0.55, teDistanceLineScale(backSteps));
  const attackerEfficiency = Math.max(0.35, Math.min(1.25, (frontValue + backValue * 0.65) / Math.max(1, attackerValue)));
  const backfire =
    backCanFireLine
      ? Math.max(0, attackerValue - frontValue * 0.35) * (attacker.type === "queen" ? 0.18 : 0.08) * teWeight(weights, "pinBackfireRisk")
      : 0;
  const score = targetValue * 0.22 * modeFit * distanceScale * attackerEfficiency * layerScale * teWeight(weights, "activePin") - backfire;
  return Math.max(0, score);
}

function teActiveDiscoveryScore(attacker, screen, target, dir, screenSteps, targetSteps, weights, state = null) {
  if (!teCanUseAsDiscoveryScreen(screen, state)) return 0;
  if (target.type === "king") {
    return 260 * teDistanceLineScale(targetSteps) * teWeight(weights, "discoveredAttack");
  }
  const targetValue = tePieceValue(target);
  const screenValue = tePieceValue(screen);
  const attackerValue = tePieceValue(attacker);
  const highTarget = targetValue >= TE_BASE_PIECE_VALUES.rook;
  const winsMaterial = targetValue >= Math.min(attackerValue, screenValue) * 1.15;
  if (!highTarget && !winsMaterial) return 0;

  const screenPressure = teLineHeadAttacksTarget(screen, target, { pieces: [screen, target, attacker], turn: screen.side }) ? 1.12 : 0.78;
  const targetBase = highTarget ? targetValue * 0.24 : Math.max(0, targetValue - Math.min(attackerValue, screenValue) * 0.35) * 0.32;
  const distanceScale = teDistanceLineScale(screenSteps) * teDistanceLineScale(targetSteps);
  const efficiency = Math.max(0.38, Math.min(1.25, (targetValue + screenValue * 0.35) / Math.max(1, attackerValue * 1.35)));
  return targetBase * screenPressure * distanceScale * efficiency * teWeight(weights, "discoveredAttack");
}

function teActiveParallelDiscoveryScore(attacker, dir, state, side, weights) {
  let current = { c: attacker.c, r: attacker.r };
  let best = 0;
  let steps = 0;
  while (true) {
    const next = addVector(current, dir.vector);
    if (!next) break;
    steps += 1;
    const sideA = addVector(current, dir.sideA);
    const sideB = addVector(current, dir.sideB);
    const blockers = teParallelBlockerPair(sideA, sideB, state);
    const ownBlockers = [blockers.partner, getPieceAt(state.pieces, sideA?.c, sideA?.r), getPieceAt(state.pieces, sideB?.c, sideB?.r)]
      .filter((piece, index, arr) =>
        piece?.side === side &&
        teCanUseAsDiscoveryScreen(piece, state) &&
        arr.findIndex((item) => item?.id === piece.id) === index
      );
    if (ownBlockers.length) {
      const target = teFirstTwoOccupantsAfter(next, dir, state, attacker.id)
        .map((hit) => hit.piece)
        .find((piece) => piece?.side === opponent(side) && piece.type !== "king");
      const enemyKing = teFirstTwoOccupantsAfter(next, dir, state, attacker.id)
        .map((hit) => hit.piece)
        .find((piece) => piece?.side === opponent(side) && piece.type === "king");
      const scoredTarget = enemyKing ?? target;
      if (scoredTarget) {
        const targetValue = scoredTarget.type === "king" ? 1200 : tePieceValue(scoredTarget);
        const highTarget = scoredTarget.type === "king" || targetValue >= TE_BASE_PIECE_VALUES.rook;
        const blockerValue = Math.min(...ownBlockers.map((piece) => tePieceValue(piece)));
        const materialReason = targetValue >= Math.min(tePieceValue(attacker), blockerValue) * 1.1;
        if (highTarget || materialReason) {
          const base = (scoredTarget.type === "king" ? 220 : targetValue * 0.20 + Math.max(0, targetValue - blockerValue) * 0.10);
          const multiBlocker = ownBlockers.length >= 2 ? 1.18 : 1;
          best = Math.max(best, base * multiBlocker * teDistanceLineScale(steps) * teWeight(weights, "discoveredAttack"));
        }
      }
    }
    if (blockers.blocked) break;
    const occupant = getPieceAt(state.pieces, next.c, next.r, attacker.id);
    if (occupant) break;
    current = next;
  }
  return best;
}

function teRewardParallelPinMoves(state, side, derived, summary, weights) {
  const enemy = opponent(side);
  for (const enemySlider of state.pieces.filter((piece) => piece.side === enemy && ["queen", "bishop"].includes(piece.type))) {
    for (const dir of BISHOP_DIRS.map((bishopDir) => ({ ...bishopDir, mode: "bishop" }))) {
      let current = { c: enemySlider.c, r: enemySlider.r };
      let steps = 0;
      while (true) {
        const next = addVector(current, dir.vector);
        if (!next) break;
        steps += 1;
        const sideA = addVector(current, dir.sideA);
        const sideB = addVector(current, dir.sideB);
        const blockers = teParallelBlockerPair(sideA, sideB, state);
        if (blockers.canComplete) {
          teRewardParallelPinSquare(enemySlider, dir, current, next, blockers, steps, state, side, derived, summary, weights);
        }
        if (blockers.blocked) break;
        const occupant = getPieceAt(state.pieces, next.c, next.r, enemySlider.id);
        if (occupant) break;
        current = next;
      }
    }
  }
}

function teRewardParallelPinSquare(enemySlider, dir, current, next, blockers, steps, state, side, derived, summary, weights) {
  const candidateSquare = blockers.empty;
  if (!candidateSquare || getPieceAt(state.pieces, candidateSquare.c, candidateSquare.r)) return;
  const lineAfterSegment = teFirstTwoOccupantsAfter(next, dir, state, enemySlider.id);
  const front = lineAfterSegment[0]?.piece ?? null;
  const back = lineAfterSegment[1]?.piece ?? null;
  if (!front || front.side !== side && front.side !== opponent(side)) return;

  const frontValue = front ? tePieceValue(front) : 0;
  const backValue = back ? tePieceValue(back) : 0;
  const enemyValue = tePieceValue(enemySlider);
  const layerScale = back ? 0.78 : 1;
  const protectedOwnValue = front?.side === side ? frontValue + (back?.side === side ? backValue * 0.25 : 0) : 0;
  const trappedEnemyValue = front?.side === opponent(side) ? frontValue + (back?.side === opponent(side) ? backValue * 0.25 : 0) : 0;
  const blockBase = enemyValue * 0.08 + protectedOwnValue * 0.16 + trappedEnemyValue * 0.06;
  const tacticBase = trappedEnemyValue * 0.18 + teParallelDiscoveryValue(blockers, side, state) + Math.max(0, frontValue - backValue * 0.15) * 0.06;
  const base = blockBase + tacticBase;
  if (base <= 0) return;

  const partnerValue = blockers.partner?.type ? tePieceValue(blockers.partner) : 0;
  const boundaryBoost = blockers.partnerBoundary ? 1.18 : 1;
  const modeBonus = Math.max(0, base - partnerValue * 0.05) * teDistanceLineScale(steps) * boundaryBoost * layerScale;
  const multiMotif = teParallelMotifCount(blockers, front, back, side, state);

  for (const piece of state.pieces.filter((item) => item.side === side && item.type !== "king")) {
    for (const move of tePseudoMovesForPiece(piece, state)) {
      if (move.to.c !== candidateSquare.c || move.to.r !== candidateSquare.r) continue;
      const moverValue = tePieceValue(piece);
      const efficiency = Math.max(0.18, Math.min(1.15, (enemyValue + protectedOwnValue + trappedEnemyValue) / Math.max(1, moverValue * 1.8)));
      const blockade = modeBonus * efficiency * teWeight(weights, "lineBlockade");
      if (!["queen", "bishop"].includes(piece.type)) {
        if (blockade > 0) {
          derived[piece.type][teIndex(move.to.c, move.to.r)] += blockade;
          summary.lineTactics += blockade * 0.12;
        }
        continue;
      }

      const tacticalEfficiency = Math.max(0.28, Math.min(1.25, (enemyValue + protectedOwnValue + trappedEnemyValue) / Math.max(1, moverValue * 1.6)));
      const backfire = teParallelPinBackfirePenalty(piece, front, back, dir, weights);
      const motifBonus = multiMotif >= 2 ? Math.min(120, modeBonus * 0.35 + multiMotif * 18) * teWeight(weights, "dualPin") : 0;
      const bonus = Math.max(0, blockade * 0.45 + modeBonus * tacticalEfficiency * teWeight(weights, "dualPin") + motifBonus - backfire);
      if (bonus <= 0) continue;
      derived[piece.type][teIndex(move.to.c, move.to.r)] += bonus;
      summary.lineTactics += bonus * 0.24;
    }
  }
}

function teParallelPinBackfirePenalty(blocker, front, back, dir, weights) {
  const enemyBack = teParallelBackfirePiece(blocker.side, front, back, dir);
  if (!enemyBack) return 0;

  const blockerValue = tePieceValue(blocker);
  const frontValue = front ? tePieceValue(front) : 0;
  const backValue = tePieceValue(enemyBack);
  const blockerRisk = blocker.type === "queen" ? 0.34 : blocker.type === "bishop" ? 0.13 : 0.20;
  const frontRelief = Math.min(frontValue * 0.10, blockerValue * 0.08);
  return Math.max(0, backValue * 0.20 + blockerValue * blockerRisk - frontRelief) *
    teWeight(weights, "pinBackfireRisk");
}

function teParallelBackfirePiece(side, front, back, dir) {
  for (const piece of [back, front]) {
    if (piece?.side === opponent(side) && tePieceSupportsLineMode(piece, dir.mode)) return piece;
  }
  return null;
}

function teParallelDiscoveryValue(blockers, side, state) {
  if (blockers.partner?.side !== side || !teCanUseAsDiscoveryScreen(blockers.partner, state)) return 0;
  return tePieceValue(blockers.partner) * 0.12;
}

function teParallelMotifCount(blockers, front, back, side, state) {
  let count = 0;
  if (front?.side === side || back?.side === side) count += 1;
  if (front?.side === opponent(side) && back?.side === opponent(side)) count += 1;
  if (blockers.partner?.side === side && teCanUseAsDiscoveryScreen(blockers.partner, state)) count += 1;
  if (blockers.partnerBoundary) count += 1;
  return count;
}

function teParallelBlockerPair(sideA, sideB, state) {
  const occA = sideA ? getPieceAt(state.pieces, sideA.c, sideA.r) : null;
  const occB = sideB ? getPieceAt(state.pieces, sideB.c, sideB.r) : null;
  const blockedA = !sideA || Boolean(occA);
  const blockedB = !sideB || Boolean(occB);
  const emptyA = sideA && !occA ? sideA : null;
  const emptyB = sideB && !occB ? sideB : null;
  return {
    blocked: blockedA && blockedB,
    canComplete: (blockedA && emptyB) || (blockedB && emptyA),
    empty: blockedA ? emptyB : emptyA,
    partner: blockedA ? occA : occB,
    partnerBoundary: blockedA ? !sideA : !sideB
  };
}

function teFirstTwoOccupantsAfter(start, dir, state, ignoreId = null) {
  const hits = [];
  const startOccupant = getPieceAt(state.pieces, start.c, start.r, ignoreId);
  if (startOccupant) hits.push({ piece: startOccupant, c: start.c, r: start.r });
  let current = start;
  while (hits.length < 2) {
    if (teLineSegmentBlocked(current, dir, state, ignoreId)) break;
    const next = addVector(current, dir.vector);
    if (!next) break;
    const occupant = getPieceAt(state.pieces, next.c, next.r, ignoreId);
    if (occupant) hits.push({ piece: occupant, c: next.c, r: next.r });
    current = next;
  }
  return hits;
}

function teRewardBatteryAndDiscovery(slider, head, target, headHit, targetHit, state, derived, summary, weights) {
  if (target.type === "king") return;
  const targetValue = teTargetPieceValue(target, state, weights);
  const sliderValue = tePieceValue(slider);
  const headValue = tePieceValue(head);
  const headCapture = teLineHeadCaptureInfo(head, target, state, weights);
  const directHeadPressure = headCapture.canCapture || teLineHeadAttacksTarget(head, target, state);
  const headModeScale = directHeadPressure ? 1 : 0.24;
  const alignment = teLineHeadSynergy(head, directHeadPressure) * teDistanceLineScale(targetHit.steps);
  const headCanReveal = teCanUseAsDiscoveryScreen(head, state);
  const battery = Math.max(targetValue * 0.16, targetValue - Math.min(sliderValue, headValue) * 0.18) *
    headModeScale *
    headCapture.exchangeScale *
    alignment *
    teWeight(weights, "batteryThreat");
  const discovered = headCanReveal
    ? Math.max(0, targetValue - headValue * 0.35) *
      0.13 *
      alignment *
      teWeight(weights, "discoveredAttack")
    : 0;
  const total = battery + discovered;
  summary.lineTactics += total;
  derived[slider.type][teIndex(slider.c, slider.r)] += total * 0.12;
  derived[head.type][teIndex(head.c, head.r)] += total * 0.10;
  derived[slider.type][teIndex(target.c, target.r)] += total * 0.14;
  if (directHeadPressure) {
    derived[head.type][teIndex(target.c, target.r)] += (battery * 0.12 + discovered * 0.04) * headCapture.exchangeScale;
  } else {
    derived[head.type][teIndex(target.c, target.r)] += discovered * 0.02;
  }

  if (headCanReveal) {
    for (const move of getLegalMoves(head, { ...state, turn: head.side })) {
      if (move.to.c === head.c && move.to.r === head.r) continue;
      if (teSameLineSquare(move.to, slider, target, headHit.dir)) continue;
      const virtual = teVirtualStateAfterPseudoMove(state, head, move.to);
      const moved = virtual.pieces.find((piece) => piece.id === head.id);
      if (!moved) continue;
      const canStillHelp = teAttackSquares(moved, virtual).some((square) => square.c === target.c && square.r === target.r);
      const revealBonus = discovered * (canStillHelp ? 0.22 : 0.12);
      if (revealBonus > 0) derived[head.type][teIndex(move.to.c, move.to.r)] += revealBonus;
    }
  }
}

function teRewardPinOrSkewer(slider, front, back, third, frontHit, backHit, derived, summary, weights) {
  if (front.type === "king") return;
  const frontValue = tePieceValue(front);
  const backValue = tePieceValue(back);
  const thirdValue = third && third.side === front.side ? tePieceValue(third) : 0;
  const layerScale = thirdValue > 0 ? 0.72 : 1;
  const highBehind = Math.max(backValue, thirdValue * 0.35);
  const pinPressure = (frontValue * 0.22 + Math.max(0, highBehind - frontValue * 0.35) * 0.20) *
    teDistanceLineScale(backHit.steps) *
    layerScale *
    teWeight(weights, "pinPressure");
  const skewer = Math.max(0, highBehind - frontValue) *
    0.12 *
    teDistanceLineScale(backHit.steps) *
    layerScale *
    teWeight(weights, "skewerEscape");
  const total = pinPressure + skewer;
  summary.lineTactics += total;
  derived[slider.type][teIndex(slider.c, slider.r)] += total * 0.14;
  derived[slider.type][teIndex(front.c, front.r)] += total * 0.18;
  derived[slider.type][teIndex(back.c, back.r)] += total * 0.10;
}

function teRewardLineBlockadePressure(slider, blocker, ownBehind, blockerHit, backHit, derived, summary, weights) {
  if (blocker.type === "king") return;
  const blockerValue = tePieceValue(blocker);
  const behindValue = tePieceValue(ownBehind);
  const pressure = Math.max(blockerValue * 0.16, behindValue * 0.08) *
    teDistanceLineScale(backHit.steps) *
    teWeight(weights, "lineBlockade");
  summary.lineTactics += pressure;
  derived[slider.type][teIndex(slider.c, slider.r)] += pressure * 0.10;
  derived[slider.type][teIndex(blocker.c, blocker.r)] += pressure * 0.12;
}

function teRewardEscapesFromEnemyLine(enemySlider, target, line, state, derived, summary, weights) {
  const back = line.hits[1]?.piece ?? null;
  const targetValue = tePieceValue(target);
  const looseScale = teLineTargetLooseScale(target, state);
  const backValue = back?.side === target.side ? tePieceValue(back) : 0;
  const escapeNeed = (targetValue * (targetValue >= TE_BASE_PIECE_VALUES.rook ? 0.13 : 0.07) + backValue * 0.035) *
    looseScale *
    teDistanceLineScale(line.hits[0].steps) *
    teWeight(weights, "skewerEscape") *
    teWeight(weights, "lineEscapeUrgency");
  if (escapeNeed <= 0) return;
  summary.lineTactics -= escapeNeed * 0.45;
  teRewardSafeLineEscapes(target, escapeNeed, state, derived, enemySlider, line.dir);
}

function teRewardEscapesFromEnemyRearLine(enemySlider, frontEnemy, target, targetHit, line, state, derived, summary, weights) {
  const targetValue = tePieceValue(target);
  const frontValue = tePieceValue(frontEnemy);
  const looseScale = teLineTargetLooseScale(target, state);
  if (targetValue < TE_BASE_PIECE_VALUES.rook && looseScale < 1.15) return;

  const frontCanCounterLine = tePieceSupportsLineMode(frontEnemy, line.dir.mode);
  const revealScale = frontCanCounterLine ? 0.58 : 1.04;
  const escapeNeed = (targetValue * 0.105 + Math.max(0, targetValue - frontValue * 0.45) * 0.08) *
    looseScale *
    revealScale *
    teDistanceLineScale(targetHit.steps) *
    teWeight(weights, "discoveredAttack") *
    teWeight(weights, "lineEscapeUrgency");
  if (escapeNeed <= 0) return;
  summary.lineTactics -= escapeNeed * 0.34;
  teRewardSafeLineEscapes(target, escapeNeed, state, derived, enemySlider, line.dir);
}

function teRewardRearProtectorLineChoices(enemySlider, frontOwn, rearOwn, rearHit, line, state, derived, summary, weights) {
  const rearValue = tePieceValue(rearOwn);
  const frontValue = tePieceValue(frontOwn);
  const protectsFront = tePieceAttacksSquare(rearOwn, state, frontOwn);
  if (!protectsFront || rearValue < TE_BASE_PIECE_VALUES.bishop) return;

  const frontOtherDefender = teLeastValuableAttacker(state, frontOwn.side, { c: frontOwn.c, r: frontOwn.r }, frontOwn.id, rearOwn.id);
  const frontEnemyAttacker = teLeastValuableAttacker(state, opponent(frontOwn.side), { c: frontOwn.c, r: frontOwn.r }, frontOwn.id);
  const frontNeedsGuard = !frontOtherDefender || Boolean(frontEnemyAttacker) || frontValue >= TE_BASE_PIECE_VALUES.bishop;
  if (!frontNeedsGuard) return;

  const escapeNeed = (rearValue * 0.075 + Math.max(0, rearValue - frontValue * 0.35) * 0.045) *
    teDistanceLineScale(rearHit.steps) *
    teWeight(weights, "skewerEscape") *
    teWeight(weights, "lineEscapeUrgency");
  if (escapeNeed > 0) {
    summary.lineTactics -= escapeNeed * 0.18;
    teRewardSafeLineEscapes(rearOwn, escapeNeed, state, derived, enemySlider, line.dir, {
      protectedFront: frontOwn,
      originalProtectorId: rearOwn.id,
      protectionDuty: teWeight(weights, "rearProtectorDuty")
    });
  }

  const guardNeed = (frontValue * 0.16 + rearValue * 0.055) *
    (frontOtherDefender ? 0.55 : 1) *
    teWeight(weights, "lineBlockade") *
    teWeight(weights, "pinnedFrontGuard");
  if (guardNeed > 0) {
    teRewardOtherFrontDefenders(frontOwn, rearOwn, guardNeed, state, derived, summary);
  }
}

function teRewardParallelThreatEscapes(state, side, derived, summary, weights) {
  const enemy = opponent(side);
  const bestRiskByPiece = new Map();

  for (const enemySlider of state.pieces.filter((piece) => piece.side === enemy && ["queen", "bishop"].includes(piece.type))) {
    for (const dir of BISHOP_DIRS.map((bishopDir) => ({ ...bishopDir, mode: "bishop" }))) {
      let current = { c: enemySlider.c, r: enemySlider.r };
      let steps = 0;
      while (true) {
        const next = addVector(current, dir.vector);
        if (!next) break;
        steps += 1;
        const sideA = addVector(current, dir.sideA);
        const sideB = addVector(current, dir.sideB);
        const blockers = teParallelBlockerPair(sideA, sideB, state);
        const structureScale = blockers.blocked ? 1 : blockers.canComplete ? 0.46 : 0;
        if (structureScale > 0) {
          const lineAfterSegment = teFirstTwoOccupantsAfter(next, dir, state, enemySlider.id);
          const motifScale = teParallelMotifCount(blockers, lineAfterSegment[0]?.piece ?? null, lineAfterSegment[1]?.piece ?? null, side) >= 2 ? 1.18 : 1;
          const candidates = [
            { piece: blockers.partner, scale: blockers.blocked ? 0.74 : 0.42 },
            { piece: lineAfterSegment[0]?.piece, scale: 1.0 },
            { piece: lineAfterSegment[1]?.piece, scale: 0.66 }
          ];
          for (const candidate of candidates) {
            if (!candidate.piece || candidate.piece.side !== side || candidate.piece.type === "king") continue;
            const risk = teLineEscapeRisk(candidate.piece, state, tePieceValue(enemySlider), steps, structureScale * candidate.scale * motifScale);
            if (risk <= 0) continue;
            const currentBest = bestRiskByPiece.get(candidate.piece.id);
            if (!currentBest || risk > currentBest.risk) {
              bestRiskByPiece.set(candidate.piece.id, { piece: candidate.piece, risk, enemySlider, dir });
            }
          }
        }
        if (blockers.blocked) break;
        const occupant = getPieceAt(state.pieces, next.c, next.r, enemySlider.id);
        if (occupant) break;
        current = next;
      }
    }
  }

  for (const item of bestRiskByPiece.values()) {
    const escapeNeed = item.risk * teWeight(weights, "lineEscapeUrgency");
    summary.lineTactics -= escapeNeed * 0.26;
    teRewardSafeLineEscapes(item.piece, escapeNeed, state, derived, item.enemySlider, item.dir);
  }
}

function teRewardSafeLineEscapes(piece, baseNeed, state, derived, enemySlider = null, dir = null, options = null) {
  if (!piece || piece.type === "king" || baseNeed <= 0) return;
  for (const move of tePseudoMovesForPiece(piece, state)) {
    if (enemySlider && dir && teSameLineSquare(move.to, enemySlider, piece, dir)) continue;
    const virtual = teVirtualStateAfterPseudoMove(state, piece, move.to);
    const moved = virtual.pieces.find((item) => item.id === piece.id);
    if (!moved) continue;
    const safety = teLineEscapeSafetyScale(moved, virtual);
    if (safety <= 0) continue;
    const duty = teLineEscapeProtectionDutyScale(moved, virtual, options);
    derived[piece.type][teIndex(move.to.c, move.to.r)] += baseNeed * safety * duty;
  }
}

function teLineEscapeProtectionDutyScale(moved, virtual, options) {
  const front = options?.protectedFront;
  if (!front) return 1;
  const currentFront = virtual.pieces.find((piece) => piece.id === front.id);
  if (!currentFront) return 1;
  if (tePieceAttacksSquare(moved, virtual, currentFront)) return 1;

  const substitute = teLeastValuableAttacker(virtual, currentFront.side, { c: currentFront.c, r: currentFront.r }, currentFront.id, moved.id);
  if (substitute) return 1;

  const enemyAttacker = teLeastValuableAttacker(virtual, opponent(currentFront.side), { c: currentFront.c, r: currentFront.r }, currentFront.id);
  const base = enemyAttacker ? 0.18 : 0.34;
  const duty = Math.max(0.2, options?.protectionDuty ?? 1);
  return Math.max(0.04, Math.min(1, base / duty));
}

function teRewardOtherFrontDefenders(front, currentProtector, guardNeed, state, derived, summary) {
  let total = 0;
  const frontValue = tePieceValue(front);
  for (const defender of state.pieces.filter((piece) =>
    piece.side === front.side &&
    piece.type !== "king" &&
    piece.id !== front.id &&
    piece.id !== currentProtector.id
  )) {
    const defenderValue = tePieceValue(defender);
    const efficiency = Math.max(0.18, Math.min(1.05, frontValue / Math.max(1, defenderValue * 0.95)));
    for (const move of tePseudoMovesForPiece(defender, state)) {
      const virtual = teVirtualStateAfterPseudoMove(state, defender, move.to);
      const moved = virtual.pieces.find((piece) => piece.id === defender.id);
      const currentFront = virtual.pieces.find((piece) => piece.id === front.id);
      if (!moved || !currentFront) continue;
      if (!tePieceAttacksSquare(moved, virtual, currentFront)) continue;
      const safety = teLineEscapeSafetyScale(moved, virtual);
      if (safety <= 0.08) continue;
      const bonus = guardNeed * efficiency * Math.min(1, 0.45 + safety);
      derived[defender.type][teIndex(move.to.c, move.to.r)] += bonus;
      total += bonus;
    }
  }
  if (total > 0) summary.lineTactics += total * 0.06;
}

function tePieceAttacksSquare(piece, state, square) {
  return teAttackSquares(piece, state).some((target) => target.c === square.c && target.r === square.r);
}

function teLineEscapeSafetyScale(piece, state) {
  const target = { c: piece.c, r: piece.r };
  const enemyAttacker = teLeastValuableAttacker(state, opponent(piece.side), target, piece.id);
  if (!enemyAttacker) return 1;

  const pieceValue = tePieceValue(piece);
  const attackerValue = tePieceValue(enemyAttacker);
  const defender = teLeastValuableAttacker(state, piece.side, target, piece.id, piece.id);
  if (!defender) return attackerValue >= pieceValue ? 0.18 : 0.03;

  const defenderValue = tePieceValue(defender);
  if (attackerValue < pieceValue * 0.72 && defenderValue > attackerValue * 1.8) return 0.08;
  if (attackerValue < pieceValue) return 0.28;
  return 0.54;
}

function teLineEscapeRisk(piece, state, sliderValue, steps, scale = 1) {
  const pieceValue = tePieceValue(piece);
  const looseScale = teLineTargetLooseScale(piece, state);
  if (pieceValue < TE_BASE_PIECE_VALUES.rook && looseScale < 1.15) return 0;
  const highValue = pieceValue >= TE_BASE_PIECE_VALUES.rook ? pieceValue * 0.09 : pieceValue * 0.035;
  const looseValue = looseScale > 1 ? pieceValue * 0.075 * looseScale : 0;
  return (highValue + looseValue + sliderValue * 0.025) * teDistanceLineScale(steps) * scale;
}

function teLineTargetLooseScale(piece, state) {
  const target = { c: piece.c, r: piece.r };
  const defender = teLeastValuableAttacker(state, piece.side, target, piece.id, piece.id);
  const enemyAttacker = teLeastValuableAttacker(state, opponent(piece.side), target, piece.id);
  if (!defender && enemyAttacker) return 1.75;
  if (!defender) return 1.38;
  if (enemyAttacker && tePieceValue(enemyAttacker) < tePieceValue(piece)) return 1.42;
  if (tePieceValue(piece) >= TE_BASE_PIECE_VALUES.rook) return 1.0;
  return 0.85;
}

function teRewardActiveLineBlocks(enemySlider, target, line, state, side, derived, summary, weights) {
  const targetValue = tePieceValue(target);
  if (targetValue < TE_BASE_PIECE_VALUES.bishop) return;
  const blockSquares = line.empties.slice(0, 5);
  if (!blockSquares.length) return;
  const blockNeed = Math.min(80, targetValue * 0.09) * teWeight(weights, "lineBlockade");
  for (const blocker of state.pieces.filter((piece) => piece.side === side && piece.type !== "king" && piece.id !== target.id)) {
    const blockerValue = tePieceValue(blocker);
    const efficiency = Math.max(0.18, Math.min(1, targetValue / Math.max(1, blockerValue * 1.7)));
    for (const move of tePseudoMovesForPiece(blocker, state)) {
      if (!blockSquares.some((square) => square.c === move.to.c && square.r === move.to.r)) continue;
      derived[blocker.type][teIndex(move.to.c, move.to.r)] += blockNeed * efficiency;
    }
  }
}

function teLineDirectionsForPiece(piece) {
  if (piece.type === "rook") return ROOK_DIRS.map((vector) => ({ vector, mode: "rook" }));
  if (piece.type === "bishop") return BISHOP_DIRS.map((dir) => ({ ...dir, mode: "bishop" }));
  if (piece.type === "queen") {
    return [
      ...ROOK_DIRS.map((vector) => ({ vector, mode: "rook" })),
      ...BISHOP_DIRS.map((dir) => ({ ...dir, mode: "bishop" }))
    ];
  }
  return [];
}

function teScanLine(piece, dir, state, maxHits = 3) {
  const hits = [];
  const empties = [];
  let current = { c: piece.c, r: piece.r };
  let steps = 0;
  while (hits.length < maxHits) {
    if (teLineSegmentBlocked(current, dir, state, piece.id)) break;
    const next = addVector(current, dir.vector);
    if (!next) break;
    steps += 1;
    const occupant = getPieceAt(state.pieces, next.c, next.r, piece.id);
    if (occupant) {
      hits.push({ piece: occupant, c: next.c, r: next.r, steps, dir });
    } else if (!hits.length) {
      empties.push({ c: next.c, r: next.r, steps });
    }
    current = next;
  }
  return { dir, hits, empties };
}

function teLineSegmentBlocked(current, dir, state, ignoreId = null) {
  if (dir.mode !== "bishop") return false;
  const sideA = addVector(current, dir.sideA);
  const sideB = addVector(current, dir.sideB);
  const aBlocked = !sideA || Boolean(getPieceAt(state.pieces, sideA.c, sideA.r, ignoreId));
  const bBlocked = !sideB || Boolean(getPieceAt(state.pieces, sideB.c, sideB.r, ignoreId));
  return aBlocked && bBlocked;
}

function teIsLinePiece(piece) {
  return piece && ["queen", "rook", "bishop"].includes(piece.type);
}

function tePieceSupportsLineMode(piece, mode) {
  if (!piece) return false;
  if (piece.type === "queen") return mode === "rook" || mode === "bishop";
  if (piece.type === "rook") return mode === "rook";
  if (piece.type === "bishop") return mode === "bishop";
  return false;
}

function teLineHeadSynergy(piece, directHeadPressure = false) {
  if (!piece) return 1;
  if (piece.type === "advisor") return directHeadPressure ? 1.30 : 1.08;
  if (piece.type === "bishop") return 1.14;
  if (piece.type === "rook" || piece.type === "queen") return 1.10;
  if (piece.type === "knight") return 0.92;
  if (piece.type === "pawn") return directHeadPressure ? 0.82 : 0.62;
  return 1;
}

function teLineHeadAttacksTarget(head, target, state) {
  return teAttackSquares(head, state).some((square) => square.c === target.c && square.r === target.r);
}

function teLineHeadCaptureInfo(head, target, state, weights = null) {
  const move = teFindMoveToTarget(head, state, target);
  if (!move || move.captureId !== target.id) {
    return { canCapture: false, exchangeScale: 1, tradeScore: 0 };
  }

  const candidate = { piece: head, move };
  const tradeScore = teStaticExchangeScore(candidate, state, 5, weights);
  if (tradeScore >= 0) return { canCapture: true, exchangeScale: 1, tradeScore };

  const headValue = tePieceValue(head);
  const targetValue = teTargetPieceValue(target, state, weights);
  const exchangeScale = Math.max(0.12, Math.min(0.85, 1 + tradeScore / Math.max(headValue, targetValue, 1)));
  return { canCapture: true, exchangeScale, tradeScore };
}

function teDistanceLineScale(steps) {
  return Math.max(0.45, 1.08 - Math.max(0, steps - 1) * 0.09);
}

function teSameLineSquare(square, a, b, dir) {
  const dc = b.c - a.c;
  const dr = b.r - a.r;
  const vc = dir.vector[0];
  const vr = dir.vector[1];
  const ac = square.c - a.c;
  const ar = square.r - a.r;
  if (vc === 0) return ac === 0 && Math.sign(ar) === Math.sign(dr);
  if (vr === 0) return ar === 0 && Math.sign(ac) === Math.sign(dc);
  return ac * vr === ar * vc && Math.sign(ac) === Math.sign(dc) && Math.sign(ar) === Math.sign(dr);
}

function teAddProtectionAndEscapeBonuses(state, side, control, weighted, details, attacks, derived, summary) {
  const enemy = opponent(side);
  const enemyAttackers = new Map();
  for (const attack of attacks[enemy]) {
    for (const square of attack.squares) {
      const key = coordKey(square.c, square.r);
      if (!enemyAttackers.has(key)) enemyAttackers.set(key, []);
      enemyAttackers.get(key).push(attack.type);
    }
  }

  for (const piece of state.pieces.filter((item) => item.side === side && item.type !== "king")) {
    const idx = teIndex(piece.c, piece.r);
    const square = details[idx];
    if (control[idx] >= 0 && weighted[idx] >= -0.3 && square.minEnemyValue >= tePieceValue(piece)) continue;

    const attackers = enemyAttackers.get(coordKey(piece.c, piece.r)) ?? ["queen"];
    const minAttacker = Math.min(
      square.minEnemyValue,
      ...attackers.map((type) => TE_BASE_PIECE_VALUES[type] ?? TE_BASE_PIECE_VALUES.queen)
    );
    const pieceValue = tePieceValue(piece);
    const defenderRelief = square.minOwnValue < Infinity ? Math.min(pieceValue * 0.35, square.minOwnValue * 0.18) : 0;
    const risk = Math.max(pieceValue * 0.35, pieceValue - minAttacker * 0.25 - defenderRelief);
    summary.hangingPenalty -= risk * 0.75;
    summary.attackedPieces.push({ c: piece.c, r: piece.r, type: piece.type, risk: Math.round(risk) });

    for (const defender of state.pieces.filter((item) => item.side === side)) {
      for (const move of tePseudoMovesForPiece(defender, state)) {
        const moved = { ...defender, c: move.to.c, r: move.to.r };
        const virtual = teVirtualStateAfterPseudoMove(state, defender, move.to);
        if (teAttackSquares(moved, virtual).some((square) => square.c === piece.c && square.r === piece.r)) {
          const defenderValue = tePieceValue(defender);
          const efficiency = Math.max(0.25, Math.min(1, pieceValue / Math.max(1, defenderValue)));
          derived[defender.type][teIndex(move.to.c, move.to.r)] += risk * 0.14 * efficiency;
        }
      }
    }

    for (const escape of tePseudoMovesForPiece(piece, state)) {
      const targetIdx = teIndex(escape.to.c, escape.to.r);
      const safety = control[targetIdx] >= 0 ? 0.20 : 0.04;
      derived[piece.type][targetIdx] += risk * safety;
    }
  }
}

function teAddPassedPawnBonuses(state, side, control, weighted, derived, summary, weights = null) {
  const scale = teWeight(weights, "passedPawnValue");
  if (scale <= 0) return;
  for (const pawn of state.pieces.filter((piece) => piece.side === side && piece.type === "pawn")) {
    const info = tePassedPawnInfo(pawn, state);
    if (info.value <= 0) continue;
    const front = tePawnForwardCell(pawn);
    const frontIdx = front ? teIndex(front.c, front.r) : -1;
    const frontSafe = front && !getPieceAt(state.pieces, front.c, front.r, pawn.id) && control[frontIdx] >= 0 && weighted[frontIdx] >= -0.45;
    const baseValue = info.value * scale;
    const pawnIdx = teIndex(pawn.c, pawn.r);
    summary.tableScore += baseValue * 0.20;

    for (const type of TE_PIECE_TYPES) {
      const protectionScale = type === "king" ? 0.10 : type === "pawn" ? 0.28 : 0.18;
      derived[type][pawnIdx] += baseValue * protectionScale;
      if (frontSafe) derived[type][frontIdx] += baseValue * (type === "pawn" ? 0.42 : 0.24);
    }

    teRewardPassedPawnRearMajorSupport(pawn, front, frontSafe, baseValue, state, derived, summary);

    if (!frontSafe || !front) continue;
    for (const defender of state.pieces.filter((piece) => piece.side === side)) {
      for (const move of tePseudoMovesForPiece(defender, state)) {
        const moved = { ...defender, c: move.to.c, r: move.to.r };
        const virtual = teVirtualStateAfterPseudoMove(state, defender, move.to);
        const protectsPawn = teAttackSquares(moved, virtual).some((square) => square.c === pawn.c && square.r === pawn.r);
        const protectsFront = teAttackSquares(moved, virtual).some((square) => square.c === front.c && square.r === front.r);
        if (protectsPawn || protectsFront) {
          derived[defender.type][teIndex(move.to.c, move.to.r)] += baseValue * (protectsPawn && protectsFront ? 0.18 : 0.10);
        }
      }
    }
  }
}

function teRewardPassedPawnRearMajorSupport(pawn, front, frontSafe, baseValue, state, derived, summary) {
  if (!front || getPieceAt(state.pieces, front.c, front.r, pawn.id)) return;
  const side = pawn.side;
  const existingSupporters = state.pieces.filter((piece) =>
    piece.side === side &&
    teIsRearMajorPawnSupport(piece, pawn, state)
  );
  if (frontSafe && existingSupporters.length) {
    const supportScale = Math.min(1.35, 0.85 + existingSupporters.length * 0.25);
    derived.pawn[teIndex(front.c, front.r)] += baseValue * 0.20 * supportScale;
    summary.tableScore += baseValue * 0.04 * supportScale;
  }

  const frontRiskScale = frontSafe ? 1 : 0.42;
  for (const major of state.pieces.filter((piece) =>
    piece.side === side &&
    ["rook", "queen"].includes(piece.type)
  )) {
    for (const move of tePseudoMovesForPiece(major, state)) {
      if (!teIsRearSupportSquareForPawn(move.to, pawn)) continue;
      if (!teClearSameFileBetween(state, pawn.c, move.to.r, pawn.r, [major.id, pawn.id])) continue;
      const virtual = teVirtualStateAfterPseudoMove(state, major, move.to);
      const movedMajor = { ...major, c: move.to.c, r: move.to.r };
      if (!teIsRearMajorPawnSupport(movedMajor, pawn, virtual)) continue;
      const distance = Math.abs(move.to.r - pawn.r);
      const distanceScale = Math.max(0.45, 1.05 - Math.max(0, distance - 2) * 0.10);
      const pieceScale = major.type === "queen" ? 0.72 : 0.92;
      const idx = teIndex(move.to.c, move.to.r);
      derived[major.type][idx] += baseValue * 0.16 * frontRiskScale * distanceScale * pieceScale;
    }
  }
}

function teIsRearMajorPawnSupport(piece, pawn, state) {
  if (!piece || !pawn || !["rook", "queen"].includes(piece.type)) return false;
  if (piece.side !== pawn.side || piece.c !== pawn.c) return false;
  if (!teIsRearSupportSquareForPawn(piece, pawn)) return false;
  return teClearSameFileBetween(state, pawn.c, piece.r, pawn.r, [piece.id, pawn.id]);
}

function teIsRearSupportSquareForPawn(square, pawn) {
  if (!square || !pawn || square.c !== pawn.c) return false;
  return (square.r - pawn.r) * SIDES[pawn.side].dir < 0;
}

function teClearSameFileBetween(state, c, a, b, ignoreIds = []) {
  const ignored = new Set(ignoreIds);
  return !state.pieces.some((piece) =>
    piece.c === c &&
    !ignored.has(piece.id) &&
    piece.r > Math.min(a, b) &&
    piece.r < Math.max(a, b)
  );
}

function teScoreSide(analysis, side) {
  const summary = analysis.bySide[side].summary;
  return summary.material + summary.tableScore + summary.hangingPenalty + summary.kingSafety + summary.mobility + summary.tacticalRisk + teLineTacticsScore(summary.lineTactics) + summary.openingDiscipline;
}

function teLineTacticsScore(value) {
  const numeric = Number(value) || 0;
  const cap = 220;
  return Math.sign(numeric) * cap * Math.tanh(Math.abs(numeric) / cap);
}

function teNnueFeatureScore(state, analysis, perspective, weights = null) {
  return teNnueSideFeatureScore(state, analysis, perspective, weights) -
    teNnueSideFeatureScore(state, analysis, opponent(perspective), weights);
}

function teNnueSideFeatureScore(state, analysis, side, weights = null) {
  const own = analysis.bySide[side];
  const ownKing = state.pieces.find((piece) => piece.side === side && piece.type === "king");
  const enemyKing = state.pieces.find((piece) => piece.side !== side && piece.type === "king");
  const phase = teGamePhase(state);
  const enemyMaterialRatio = teNonKingMaterial(state, opponent(side)) / TE_INITIAL_SIDE_MATERIAL;
  let score = 0;

  for (const piece of state.pieces.filter((item) => item.side === side)) {
    const value = tePieceValue(piece);
    const idx = teIndex(piece.c, piece.r);
    const ownDetail = own.details[idx];
    const center = teCenterWeight(piece.c, piece.r) - 1;
    const ownKingDistance = ownKing ? hexDistance(piece, ownKing) : 4;
    const enemyKingDistance = enemyKing ? hexDistance(piece, enemyKing) : 4;
    const defended = Number.isFinite(ownDetail.minOwnNonKingValue) ? 1 : 0;
    const loose = Number.isFinite(ownDetail.minEnemyNonKingValue) && !defended ? 1 : 0;

    if (piece.type === "king") {
      const chaseThreshold = teWeight(weights, "kingChaseMaterialThreshold");
      const chaseActive = enemyMaterialRatio <= chaseThreshold ? 1 : 0;
      score += center * 36 * (1 - phase) * chaseActive * teWeight(weights, "kingChasePressure");
      score -= Math.max(0, 3 - enemyKingDistance) * 16 * phase;
      continue;
    }

    score += center * Math.min(42, value * 0.055);
    score += defended * Math.min(24, value * 0.025);
    score -= loose * Math.min(88, value * 0.10) * teWeight(weights, "leafStaticSafety");
    score += Math.max(0, 6 - enemyKingDistance) * Math.min(18, value * 0.020) * (piece.type === "queen" || piece.type === "rook" ? 0.85 : 1.05);
    score -= Math.max(0, 2 - ownKingDistance) * (piece.type === "queen" ? 10 : 4) * phase;

    if (piece.type === "pawn") {
      score += tePawnProgress(piece) * 8 * teWeight(weights, "pawnAdvanceValue");
      const passed = tePassedPawnInfo(piece, state);
      score += passed.value * 0.10 * teWeight(weights, "passedPawnValue");
    }

    const attacks = teAttackSquares(piece, state);
    let bestTarget = 0;
    let highTargets = 0;
    for (const target of state.pieces.filter((item) => item.side !== side && item.type !== "king")) {
      if (!attacks.some((square) => square.c === target.c && square.r === target.r)) continue;
      const targetValue = teTargetPieceValue(target, state, weights);
      bestTarget = Math.max(bestTarget, targetValue);
      if (targetValue >= TE_BASE_PIECE_VALUES.bishop) highTargets += 1;
    }
    score += Math.min(80, bestTarget * 0.07) * teWeight(weights, "fullThreatMap");
    if (highTargets >= 2) score += Math.min(90, highTargets * 22 + bestTarget * 0.045) * teWeight(weights, "tacticalOutpostSupport");
    if (Number.isFinite(ownDetail.minEnemyNonKingValue) && ownDetail.minEnemyNonKingValue < value) {
      score -= Math.min(65, (value - ownDetail.minEnemyNonKingValue) * 0.08) * teWeight(weights, "lesserThreatMoveOrdering");
    }
  }

  score += teLineTacticsScore(own.summary.lineTactics) * 0.10;
  score += own.summary.tacticalRisk * 0.08;
  score += own.summary.kingSafety * 0.10;
  score += own.summary.openingDiscipline * 0.08;
  score += teNextMoveThreatOpportunityScore(state, side, weights);
  return score;
}

function teNextMoveThreatOpportunityScore(state, side, weights = null) {
  const scale = Math.max(0.55, teWeight(weights, "nextMoveThreatSafety"));
  if (scale <= 0) return 0;
  const enemy = opponent(side);
  const enemyHighPieces = state.pieces.filter((piece) =>
    piece.side === enemy &&
    piece.type !== "king" &&
    tePieceValue(piece) >= TE_BASE_PIECE_VALUES.bishop
  );
  if (!enemyHighPieces.length) return 0;

  let best = 0;
  let second = 0;
  for (const reply of teLegalCandidates(state, side)) {
    if (reply.move.castle) continue;
    const replyNext = teSimulateCandidate(state, reply);
    const attackerAfterReply = replyNext.pieces.find((piece) => piece.id === reply.piece.id);
    if (!attackerAfterReply) continue;

    let moveBest = 0;
    for (const targetBefore of enemyHighPieces) {
      const target = replyNext.pieces.find((piece) => piece.id === targetBefore.id);
      const targetValue = tePieceValue(targetBefore);
      if (!target) {
        moveBest = Math.max(moveBest, targetValue * 0.82);
        continue;
      }
      const directCapture = reply.move.captureId === target.id || (reply.move.to.c === target.c && reply.move.to.r === target.r);
      const attacksTarget = directCapture || teAttackSquares(attackerAfterReply, { ...replyNext, turn: side })
        .some((square) => square.c === target.c && square.r === target.r);
      if (!attacksTarget) continue;

      const attackerValue = tePieceValue(attackerAfterReply);
      const lowValueChaser = attackerValue <= targetValue * 0.55;
      const sameOrLowerValueChaser = attackerValue <= targetValue * 1.05;
      if (!directCapture && !lowValueChaser && !sameOrLowerValueChaser) continue;

      const targetScale = targetBefore.type === "queen" ? 1.25 : targetBefore.type === "rook" ? 1.08 : 0.78;
      let base = directCapture
        ? teDirectNextMoveCapturePenalty(targetValue, attackerValue, targetBefore.type, state)
        : targetValue * (lowValueChaser ? 0.30 : 0.16) + Math.max(0, targetValue - attackerValue) * (lowValueChaser ? 0.14 : 0.05);
      if (directCapture) {
        base = Math.max(0, base - teRecentCaptureLossRelief(state, targetBefore, base, attackerValue, weights));
      } else {
        base = Math.max(0, base - teRecentCaptureThreatRelief(replyNext, target, base, attackerValue, weights));
      }
      const development = reply.piece.r === SIDES[reply.piece.side].homeRow ? 16 : 0;
      moveBest = Math.max(moveBest, (base + development) * targetScale);
    }

    if (moveBest > best) {
      second = best;
      best = moveBest;
    } else if (moveBest > second) {
      second = moveBest;
    }
  }

  return (best + second * 0.28) * scale;
}

function teGamePhase(state) {
  const material = teNonKingMaterial(state, "red") + teNonKingMaterial(state, "green");
  return Math.max(0, Math.min(1, material / (TE_INITIAL_SIDE_MATERIAL * 2)));
}

function teOrderedMoves(state, tables, history, preferredMove = null, context = null) {
  return teLegalCandidates(state, state.turn)
    .map((candidate) => ({
      ...candidate,
      givesCheck: teGivesCheck(candidate, state),
      orderScore: teScoreMove(candidate, state, tables, history, preferredMove, context) +
        teForcingMoveOrderBonus(candidate, state)
    }))
    .sort((a, b) => b.orderScore - a.orderScore);
}

function teSelectSearchMoves(orderedMoves, limit, includeAllChecks = false) {
  if (orderedMoves.length <= limit) return orderedMoves;
  const picked = [];
  const seen = new Set();
  const add = (candidate) => {
    if (!candidate || seen.has(teMoveSignature(candidate))) return;
    seen.add(teMoveSignature(candidate));
    picked.push(candidate);
  };
  for (const candidate of orderedMoves) {
    if (picked.length >= limit) break;
    add(candidate);
  }
  if (includeAllChecks) {
    let checks = 0;
    for (const candidate of orderedMoves) {
      if (candidate.givesCheck) add(candidate);
      if (candidate.givesCheck) checks += 1;
      if (checks >= TE_CHILD_CHECK_EXTENSION_LIMIT) break;
    }
  }
  return picked;
}

function teForcingMoveOrderBonus(candidate, state) {
  if (!teGivesCheck(candidate, state)) return 0;
  const victim = teCapturedPiece(candidate, state);
  const victimValue = victim ? tePieceValue(victim) : 0;
  return 2600 + victimValue * 0.4;
}

function teOrderRootMoves(moves, best) {
  if (!best) return moves;
  const bestKey = teMoveSignature(best);
  return [...moves].sort((a, b) => {
    const aBest = teMoveSignature(a) === bestKey ? 1 : 0;
    const bBest = teMoveSignature(b) === bestKey ? 1 : 0;
    return bBest - aBest || b.orderScore - a.orderScore;
  });
}

function teRootCheckExtensionExtraMs(state, moves, rootSearchLimit, maxDepth, timeMs, options = {}) {
  if (maxDepth < 2 || options.allowCheckTimeExtension === false) return 0;
  const configured = Number(options.checkExtensionTimeMs);
  const defaultExtra = Math.min(6000, Math.max(1200, Math.round(timeMs * 0.7)));
  const extra = Number.isFinite(configured) ? Math.max(0, configured) : defaultExtra;
  if (extra <= 0) return 0;

  const side = state.turn;
  const enemy = opponent(side);
  const probeLimit = Math.min(moves.length, Math.max(rootSearchLimit, 8));
  const probeMoves = [...moves]
    .sort((a, b) => (b.rootForceScore ?? 0) - (a.rootForceScore ?? 0) || b.orderScore - a.orderScore)
    .slice(0, probeLimit);

  for (const candidate of probeMoves) {
    const next = teSimulateCandidate(state, candidate);
    if (next.winner) continue;
    const enemyChecks = teLegalCandidates(next, enemy).some((reply) => teGivesCheck(reply, next));
    if (enemyChecks) return extra;
  }
  return 0;
}

function teRootCandidateTimeSliceMs(depth, context, remainingCandidates, options = {}) {
  const remainingMs = Math.max(0, (context.rootDeadline ?? context.deadline) - Date.now());
  if (remainingMs <= 0) return 1;
  const configured = Number(options.rootCandidateTimeMs);
  if (Number.isFinite(configured) && configured > 0) {
    return Math.min(remainingMs, configured);
  }
  const divisor = Math.max(1, remainingCandidates);
  const urgencyScale = depth >= 3 ? 1.25 : 1.0;
  const base = Math.ceil((remainingMs / divisor) * urgencyScale);
  return Math.min(remainingMs, Math.max(TE_ROOT_CANDIDATE_MIN_MS, Math.min(TE_ROOT_CANDIDATE_MAX_MS, base)));
}

function teSelectRootSearchCandidates(moves, best, rootScores, limit, rootStaticScores = null, rootDepthOneScores = null, depth = 1) {
  const picked = [];
  const seen = new Set();
  const add = (candidate, force = false) => {
    if (!candidate || (!force && picked.length >= limit)) return;
    const key = teMoveSignature(candidate);
    if (seen.has(key)) return;
    seen.add(key);
    picked.push(candidate);
  };

  const forcingMoves = depth >= 2 ? moves.filter((candidate) => teIsRootExtraForcingCandidate(candidate)) : [];
  const normalMoves = depth >= 2 && forcingMoves.length < moves.length
    ? moves.filter((candidate) => !teIsRootExtraForcingCandidate(candidate))
    : moves;
  const bestKey = best ? teMoveSignature(best) : "";
  const normalBest = normalMoves.find((candidate) => teMoveSignature(candidate) === bestKey) ?? null;

  add(normalBest);
  const ordered = teOrderRootMoves(normalMoves, normalBest);
  const orderQuota = Math.max(1, Math.ceil(limit * 0.5));
  for (const candidate of ordered) {
    if (picked.length >= orderQuota) break;
    add(candidate);
  }
  for (const candidate of ordered) {
    if (candidate.move.castle) add(candidate);
  }

  const staticOrdered = [...normalMoves].sort((a, b) =>
    (rootScores.get(teMoveSignature(b)) ?? -Infinity) -
    (rootScores.get(teMoveSignature(a)) ?? -Infinity) ||
    b.orderScore - a.orderScore
  );
  for (const candidate of staticOrdered.slice(0, Math.min(4, staticOrdered.length))) add(candidate, true);
  if (depth >= 2 && rootDepthOneScores?.size) {
    const jumpOrdered = [...normalMoves]
      .filter((candidate) => rootDepthOneScores.has(teMoveSignature(candidate)))
      .sort((a, b) => {
        const aKey = teMoveSignature(a);
        const bKey = teMoveSignature(b);
        const aJump = (rootDepthOneScores.get(aKey) ?? -Infinity) - (rootStaticScores?.get(aKey) ?? 0);
        const bJump = (rootDepthOneScores.get(bKey) ?? -Infinity) - (rootStaticScores?.get(bKey) ?? 0);
        return bJump - aJump || (rootDepthOneScores.get(bKey) ?? -Infinity) - (rootDepthOneScores.get(aKey) ?? -Infinity);
      });
    for (const candidate of jumpOrdered.slice(0, Math.min(6, jumpOrdered.length))) add(candidate, true);
  }
  for (const candidate of staticOrdered) add(candidate);
  for (const candidate of ordered) add(candidate);
  if (depth < 2 || !forcingMoves.length) return picked;

  const result = [];
  const resultSeen = new Set();
  const push = (candidate) => {
    if (!candidate) return;
    const key = teMoveSignature(candidate);
    if (resultSeen.has(key)) return;
    resultSeen.add(key);
    result.push(candidate);
  };
  for (const candidate of picked.slice(0, limit)) push(candidate);
  const extraForcing = [...forcingMoves]
    .sort((a, b) =>
      (b.rootForceScore ?? 0) - (a.rootForceScore ?? 0) ||
      b.orderScore - a.orderScore
    )
    .slice(0, TE_ROOT_CHECK_EXTRA_LIMIT);
  for (const candidate of extraForcing) push(candidate);
  return result;
}

function teIsRootExtraForcingCandidate(candidate) {
  return candidate?.rootForce === "mate" || candidate?.rootForce === "check";
}

function teSelectRepetitionVariation(state, legalMoves, best, rootScores, context) {
  const margin = teWeight(context, "repetitionVariety") * 90;
  if (!best || margin <= 0) return best;

  const bestKey = teMoveSignature(best);
  const bestRepeat = teResultingRepetitionCount(state, best);
  if (bestRepeat.count < 2) return best;

  const bestScore = rootScores.get(bestKey) ?? best.orderScore ?? 0;
  let alternative = null;
  for (const candidate of legalMoves) {
    const key = teMoveSignature(candidate);
    if (key === bestKey) continue;
    const repeat = teResultingRepetitionCount(state, candidate);
    if (repeat.count >= 2) continue;
    const score = rootScores.get(key) ?? candidate.orderScore ?? -Infinity;
    const gap = bestScore - score;
    if (gap < 0 || gap > margin) continue;
    if (!alternative || score > alternative.score || (score === alternative.score && candidate.orderScore > alternative.move.orderScore)) {
      alternative = { move: candidate, score, gap, repeat };
    }
  }

  if (!alternative) return best;
  return {
    ...alternative.move,
    repetitionVariation: {
      avoided: true,
      avoidedRepeatCount: bestRepeat.count,
      chosenRepeatCount: alternative.repeat.count,
      scoreGap: Math.round(alternative.gap),
      margin: Math.round(margin)
    }
  };
}

function teResultingRepetitionCount(state, candidate) {
  const before = state.repetition ?? {};
  const next = teSimulateRecordedCandidate(state, candidate);
  let count = 0;
  for (const [key, value] of Object.entries(next.repetition ?? {})) {
    const previous = before[key] ?? 0;
    if (value > previous) count = Math.max(count, value);
  }
  return {
    count,
    draw: next.winner === "draw" && count >= 3
  };
}

function teScoreMove(candidate, state, tables, history, preferredMove = null, context = null) {
  const { piece, move } = candidate;
  const targetIdx = teIndex(move.to.c, move.to.r);
  const fromIdx = teIndex(move.from.c, move.from.r);
  const pieceValue = tePieceValue(piece);
  let score = (tables.derived[piece.type]?.[targetIdx] ?? 0) - (tables.derived[piece.type]?.[fromIdx] ?? 0) * 0.15;

  const victim = teCapturedPiece(candidate, state);
  let tradeScore = 0;
  if (victim) {
    const victimValue = teTargetPieceValue(victim, state, context);
    candidate.rootCaptureValue = victimValue;
    const immediateTrade = teImmediateTradeScore(candidate, state, victim, tables, context);
    const exchangeTrade = teStaticExchangeScore(candidate, state, 5, context);
    tradeScore = teCompositeTradeScore(candidate, state, victim, tables, immediateTrade, exchangeTrade);
    if (teIsMinorPawnCapture(candidate, victim)) {
      score += victimValue * 1.15 + tradeScore * 1.35;
    } else {
      score += victimValue * 2.8 + tradeScore * 4.2;
    }
    if (tradeScore < 0) score += tradeScore * 2.6;
    if (pieceValue >= TE_BASE_PIECE_VALUES.bishop && victimValue <= TE_BASE_PIECE_VALUES.pawn * 1.65 && tradeScore < 0) {
      score -= pieceValue * 1.35;
    }
    if (piece.type === "queen" && tradeScore < victimValue * 0.4) score -= pieceValue * 0.65;
    score += teHighValueDefenderCaptureBonus(
      candidate,
      state,
      victim,
      tables,
      tradeScore,
      teWeight(context, "highDefenderAttack")
    );
    const tacticalSourceCaptureBonus = teCaptureTacticalSourceMoveBonus(victim, state, context);
    candidate.tacticalSourceCaptureBonus = Math.round(tacticalSourceCaptureBonus);
    score += tacticalSourceCaptureBonus;
    score += teDarkRevealRoyalCaptureBonus(candidate, state, victim);
    score += teDarkRevealHiddenCaptureTempoBonus(candidate, state, context);
  }
  if (move.enPassantCaptureId) score += tePieceValue(victim) * 1.8;
  if (move.castle) score += teCastlingMoveBonus(candidate, state, tables, context);
  if (move.special) score += 16;
  const discoveryTrigger = teDiscoveryTriggerMoveInfo(candidate, state, victim, tradeScore, context);
  score += discoveryTrigger.bonus;
  score += teQuietForkMoveOrderingBonus(candidate, state, victim, context);
  score += teLesserThreatMoveOrdering(candidate, tables, context);
  if (piece.type === "king" && (state.moveLog?.length ?? 0) < 20 && !move.castle) {
    score -= 520 * teWeight(context, "kingWalkPenalty");
  }
  if (piece.type === "king" && !move.castle) score += teKingAttackMoveScore(candidate, state, context);
  if (piece.type === "pawn") {
    score += tePawnMoveProgressBonus(piece, move, state, context);
    score += tePassedPawnPushBonus(piece, move, state, tables, context);
    if (teIsPromotionMove(piece, move)) score += TE_BASE_PIECE_VALUES.queen * 5;
  } else {
    score += teDevelopmentMoveBonus(candidate, state, tables, context);
  }
  score += teDarkRevealRoyalPressureMoveBonus(candidate, state);
  if (tables.control[targetIdx] < 0) {
    const pressure = Math.abs(tables.control[targetIdx]);
    const triggerRelief = 1 - discoveryTrigger.riskRelief * 0.55;
    score -= pressure * pieceValue * 0.55 * triggerRelief;
    if (piece.type === "queen") score -= pressure * pieceValue * 0.35 * triggerRelief;
    else if (pieceValue >= TE_BASE_PIECE_VALUES.rook) score -= pressure * pieceValue * 0.25 * triggerRelief;
  }
  const exposure = tePostMoveExposure(candidate, state);
  if (exposure.penalty > 0) {
    const triggerRelief = 1 - discoveryTrigger.riskRelief;
    score -= exposure.penalty * (victim ? 0.75 : 0.95) * teWeight(context, "exposurePenalty") * triggerRelief;
  }
  score -= tePinnedPieceMovePenalty(candidate, state, victim, tradeScore, context);
  score -= teLineTacticStabilityPenalty(candidate, state, victim, tradeScore, context);
  score -= teLocalCycleMovePenalty(candidate, state, victim, tradeScore, context);
  score -= tePawnFileMajorShufflePenalty(candidate, state, victim, tradeScore, discoveryTrigger, context);
  score -= teOpeningPiecePenalty(candidate, state, victim, tradeScore, exposure, context);
  score -= teMinorPawnCapturePenalty(candidate, state, victim, tradeScore, exposure, context);
  if (teGivesCheck(candidate, state)) score += teCheckMoveScore(candidate, state, exposure, tradeScore, victim, context);
  if (!victim && !move.castle && !move.special && piece.type !== "pawn" && score < 20) score -= 18;
  if (preferredMove && teMoveSignature(candidate) === preferredMove) score += 200000;
  if (context?.moveBias && (state.moveLog?.length ?? 0) === context.rootPly) {
    score += Number(context.moveBias(candidate, state)) || 0;
  }
  score += history.get(teHistoryKey(candidate)) ?? 0;
  return score;
}

function teDarkRevealRoyalCaptureBonus(candidate, state, victim) {
  if (state.variant !== VARIANTS.darkReveal || !teIsDarkRevealRoyalTarget(victim)) return 0;
  const next = teSimulateCandidate(state, candidate);
  if (next.winner === candidate.piece.side) return TE_MATE_SCORE;
  return teDarkRevealRoyalObjectiveValue(victim) * 5;
}

function teDarkRevealRoyalPressureMoveBonus(candidate, state) {
  if (state.variant !== VARIANTS.darkReveal) return 0;
  const next = teSimulateCandidate(state, candidate);
  if (next.winner === candidate.piece.side) return TE_MATE_SCORE;
  const moved = next.pieces.find((piece) => piece.id === candidate.piece.id);
  if (!moved) return 0;
  const enemyTargets = next.pieces.filter((piece) =>
    piece.side === opponent(candidate.piece.side) && teIsDarkRevealRoyalTarget(piece)
  );
  if (!enemyTargets.length) return 0;

  let bonus = 0;
  const attacks = teAttackSquares(moved, next);
  for (const target of enemyTargets) {
    const value = teDarkRevealRoyalObjectiveValue(target);
    if (attacks.some((square) => square.c === target.c && square.r === target.r)) {
      bonus += value * (target.royalRole === "darkKing" ? 0.9 : 0.7);
      continue;
    }
    const beforeDistance = hexDistance(candidate.piece, target);
    const afterDistance = hexDistance(moved, target);
    if (afterDistance < beforeDistance) {
      bonus += (beforeDistance - afterDistance) * (target.royalRole === "darkKing" ? 95 : 70);
    }
  }
  return bonus;
}

function teIsMinorPawnCapture(candidate, victim) {
  return Boolean(victim?.type === "pawn" && ["knight", "bishop", "advisor"].includes(candidate.piece.type));
}

function teQuietForkMoveOrderingBonus(candidate, state, victim, context = null) {
  const { piece, move } = candidate;
  if (victim || move.castle || move.special || piece.type === "king" || piece.type === "pawn") return 0;
  if (!["knight", "advisor", "bishop"].includes(piece.type)) return 0;

  const next = teSimulateCandidate(state, candidate);
  const moved = next.pieces.find((item) => item.id === piece.id);
  if (!moved) return 0;

  const enemy = opponent(piece.side);
  const profile = teMovedPieceAttackProfile(moved, next, enemy);
  const highFork = profile.forkValue >= TE_BASE_PIECE_VALUES.rook + TE_BASE_PIECE_VALUES.bishop;
  const highTarget = profile.bestValue >= TE_BASE_PIECE_VALUES.rook;
  if (!highFork && !highTarget) return 0;

  const target = { c: moved.c, r: moved.r };
  const attacker = teLeastValuableAttacker(next, enemy, target, moved.id);
  const ownDefender = teLeastValuableAttacker(next, piece.side, target, moved.id, moved.id);
  const pieceValue = tePieceValue(piece);
  const attackerValue = attacker ? tePieceValue(attacker) : Infinity;
  const defenderRelief = ownDefender ? Math.min(pieceValue * 0.35, tePieceValue(ownDefender) * 0.22) : 0;
  const risk = Number.isFinite(attackerValue) && attackerValue <= pieceValue * 1.05
    ? Math.max(0, pieceValue - attackerValue * 0.35 - defenderRelief)
    : 0;
  const tactic =
    profile.forkValue * 0.20 * teWeight(context, "tacticalOutpostSupport") +
    profile.bestValue * 0.14 * teWeight(context, "fullThreatMap");
  const bonus = tactic - risk * 0.48 * teWeight(context, "nextMoveThreatSafety");
  return Math.max(0, Math.min(520, bonus));
}

function teCaptureTacticalSourceMoveBonus(victim, state, context = null) {
  if (!victim || !["knight", "advisor", "bishop"].includes(victim.type)) return 0;
  const potential = teCapturedTacticalSourcePotential(state, victim, context?.weights);
  if (potential <= 0) return 0;
  return Math.min(680, potential * 1.65 + tePieceValue(victim) * 0.35);
}

function teLesserThreatMoveOrdering(candidate, tables, context = null) {
  const scale = teWeight(context, "lesserThreatMoveOrdering");
  if (scale <= 0 || candidate.move.castle) return 0;
  const pieceValue = tePieceValue(candidate.piece);
  const from = tables.details[teIndex(candidate.move.from.c, candidate.move.from.r)];
  const to = tables.details[teIndex(candidate.move.to.c, candidate.move.to.r)];
  let score = 0;

  if (from.minEnemyNonKingValue < pieceValue) {
    score += Math.max(30, (pieceValue - from.minEnemyNonKingValue) * 0.18);
  } else if (teHasUnprotectedEqualDifferentThreat(from, candidate.piece)) {
    score += Math.max(18, pieceValue * 0.08);
  }
  if (to.minEnemyNonKingValue < pieceValue) {
    score -= Math.max(35, (pieceValue - to.minEnemyNonKingValue) * 0.26);
  } else if (teHasUnprotectedEqualDifferentThreat(to, candidate.piece)) {
    score -= Math.max(24, pieceValue * 0.11);
  }
  return score * scale;
}

function teHasUnprotectedEqualDifferentThreat(detail, piece) {
  if (!detail || piece.type === "king") return false;
  if (Number.isFinite(detail.minOwnNonKingValue)) return false;
  const pieceValue = tePieceValue(piece);
  return detail.enemy.some((attack) =>
    attack.type !== "king" &&
    attack.type !== piece.type &&
    Math.abs(attack.value - pieceValue) <= pieceValue * 0.08
  );
}

function tePinnedPieceMovePenalty(candidate, state, victim, tradeScore, context = null) {
  const piece = candidate.piece;
  if (piece.type === "king" || candidate.move.castle) return 0;
  const next = teVirtualStateAfterPseudoMove(state, piece, candidate.move.to);
  const discipline = teWeight(context, "pinnedPieceDiscipline");
  if (discipline <= 0) return 0;

  let penalty = 0;
  if (teIsAbsolutePinnedPiece(piece, state)) {
    penalty += tePieceValue(piece) * 0.52;
  }

  const lineExposure = teReleasedLineTargetValue(piece, state, next);
  if (lineExposure > 0) {
    penalty += Math.max(tePieceValue(piece) * 0.18, lineExposure * 0.34);
  }

  const compensation = Math.max(0, tradeScore) + (victim ? tePieceValue(victim) * 0.22 : 0);
  return Math.max(0, penalty - compensation) * discipline;
}

function teLineTacticStabilityPenalty(candidate, state, victim, tradeScore, context = null) {
  const piece = candidate.piece;
  if (!teIsLinePiece(piece) || victim || candidate.move.castle) return 0;
  const stability = teWeight(context, "lineTacticStability");
  const pinHold = teWeight(context, "pinHoldStability");
  const discoveryHold = teWeight(context, "discoveryHoldStability");
  if (stability <= 0 && pinHold <= 0 && discoveryHold <= 0) return 0;

  const current = teEstablishedLineTacticProfile(piece, state, context);
  if (current.total <= 0) return 0;

  const currentPressure = teLeastValuableAttacker(state, opponent(piece.side), { c: piece.c, r: piece.r }, piece.id);
  const next = teVirtualStateAfterPseudoMove(state, piece, candidate.move.to);
  const moved = next.pieces.find((item) => item.id === piece.id);
  if (!moved) return 0;
  const nextProfile = teEstablishedLineTacticProfile(moved, next, context);
  const pinDrop = Math.max(0, current.pin - nextProfile.pin);
  const discoveryDrop = Math.max(0, current.discovery - nextProfile.discovery);
  const totalDrop = Math.max(0, current.total - nextProfile.total);

  const givesCheck = teGivesCheck(candidate, state);
  const compensation = Math.max(0, tradeScore) + (givesCheck ? 90 : 0) + (currentPressure ? 70 : 0);
  let penalty = 0;

  if (nextProfile.total < current.total * 0.92) {
    penalty += totalDrop * 0.40 * stability;
    penalty += pinDrop * 0.36 * pinHold;
    penalty += discoveryDrop * 0.40 * discoveryHold;
  }

  if (!currentPressure && !givesCheck && tradeScore <= 35 && nextProfile.total <= current.total * 1.08) {
    const quietHold = current.pin * 0.18 * pinHold + current.discovery * 0.20 * discoveryHold + current.total * 0.06 * stability;
    const lineWobble = teLineTacticWobblePenalty(piece, candidate, state, current, nextProfile, context);
    penalty += quietHold + lineWobble;
  }

  return Math.max(0, penalty - compensation * 0.62);
}

function teEstablishedLineTacticValue(piece, state, weights = null) {
  return teEstablishedLineTacticProfile(piece, state, weights).total;
}

function teEstablishedLineTacticProfile(piece, state, weights = null) {
  if (!teIsLinePiece(piece)) return { pin: 0, discovery: 0, total: 0 };
  const profile = { pin: 0, discovery: 0, total: 0 };
  const enemy = opponent(piece.side);
  for (const dir of teLineDirectionsForPiece(piece)) {
    const line = teScanLine(piece, dir, state, 3);
    if (line.hits.length < 2) continue;
    if (teIsPawnBlockedColumnLine(dir, line.hits)) continue;
    const [front, back] = line.hits;
    if (front.piece.side === enemy && back.piece.side === enemy) {
      profile.pin += teActivePinScore(piece, front.piece, back.piece, dir, front.steps, back.steps, weights);
    } else if (front.piece.side === piece.side && back.piece.side === enemy) {
      profile.discovery += teActiveDiscoveryScore(piece, front.piece, back.piece, dir, front.steps, back.steps, weights, state) * 0.78;
    }
  }
  if (["queen", "bishop"].includes(piece.type)) {
    for (const dir of BISHOP_DIRS.map((bishopDir) => ({ ...bishopDir, mode: "bishop" }))) {
      profile.discovery += teActiveParallelDiscoveryScore(piece, dir, state, piece.side, weights) * 0.7;
    }
  }
  profile.total = profile.pin + profile.discovery;
  return profile;
}

function teLineTacticWobblePenalty(piece, candidate, state, current, nextProfile, context = null) {
  const recent = teRecentMovesForPiece(state, piece.id, 8);
  const target = candidate.move.to;
  const repeatedTarget = recent.some((entry) => {
    const from = entry.from ?? teParseMoveLogPoint(entry.text, 0);
    const to = entry.to ?? teParseMoveLogPoint(entry.text, 1);
    return (from && from.c === target.c && from.r === target.r) || (to && to.c === target.c && to.r === target.r);
  });
  const nearLineShuffle = recent.some((entry) => {
    const from = entry.from ?? teParseMoveLogPoint(entry.text, 0);
    const to = entry.to ?? teParseMoveLogPoint(entry.text, 1);
    return from && to && hexDistance(from, to) <= 3 && teSameLineTacticLane(piece, from, target, state);
  });
  if (!repeatedTarget && !nearLineShuffle) return 0;
  const scale = current.discovery > current.pin
    ? teWeight(context, "discoveryHoldStability")
    : teWeight(context, "pinHoldStability");
  const staleValue = Math.max(0, current.total * 1.04 - nextProfile.total);
  return Math.max(35, staleValue * 0.28 + current.total * 0.08) * scale;
}

function teDiscoveryTriggerMoveInfo(candidate, state, victim, tradeScore, context = null) {
  const piece = candidate.piece;
  if (piece.type === "king" || candidate.move.castle) return { bonus: 0, riskRelief: 0 };

  const next = teSimulateCandidate(state, candidate);
  const moved = next.pieces.find((item) => item.id === piece.id);
  if (!moved) return { bonus: 0, riskRelief: 0 };

  const side = piece.side;
  const enemy = opponent(side);
  const movedValue = tePieceValue(piece);
  const triggerScale = teWeight(context, "discoveryTrigger");
  const sacrificeScale = teWeight(context, "discoverySacrificeTolerance");
  let revealedValue = 0;
  let bestTargetValue = 0;

  for (const slider of state.pieces.filter((item) => item.side === side && item.id !== piece.id && teIsLinePiece(item))) {
    for (const dir of teLineDirectionsForPiece(slider)) {
      const beforeLine = teScanLine(slider, dir, state, 3);
      const front = beforeLine.hits[0]?.piece;
      const target = beforeLine.hits[1]?.piece;
      if (front?.id !== piece.id || !target || target.side !== enemy) continue;
      if (teIsPawnBlockedColumnLine(dir, beforeLine.hits)) continue;
      if (teSameLineSquare(moved, slider, target, dir)) continue;

      const afterSlider = next.pieces.find((item) => item.id === slider.id);
      if (!afterSlider) continue;
      const afterLine = teScanLine(afterSlider, dir, next, 2);
      if (afterLine.hits[0]?.piece?.id !== target.id) continue;

      const targetValue = target.type === "king" ? 1500 : tePieceValue(target);
      const distanceScale = teDistanceLineScale(beforeLine.hits[1].steps);
      const efficiency = Math.max(0.32, Math.min(1.25, targetValue / Math.max(1, movedValue * 1.15)));
      const kingScale = target.type === "king" ? 1.8 : 1;
      const reveal = (targetValue * 0.28 + Math.max(0, targetValue - movedValue * 0.45) * 0.18) *
        distanceScale *
        efficiency *
        kingScale *
        triggerScale;
      revealedValue += reveal;
      bestTargetValue = Math.max(bestTargetValue, targetValue);
    }
  }

  const parallel = teParallelDiscoveryTriggerValue(piece, moved, state, next, context);
  revealedValue += parallel.value;
  bestTargetValue = Math.max(bestTargetValue, parallel.bestTargetValue);

  if (revealedValue <= 0) return { bonus: 0, riskRelief: 0 };

  const movedAttack = teMovedPieceAttackProfile(moved, next, enemy);
  const givesCheck = teGivesCheck(candidate, state);
  const victimValue = victim ? tePieceValue(victim) : 0;
  const positiveTrade = Math.max(0, tradeScore);
  const directBonus = (givesCheck ? 220 : 0) + victimValue * 0.48 + positiveTrade * 0.42;
  const forkBonus = movedAttack.forkValue * 0.22 + movedAttack.bestValue * 0.12;
  const tacticalValue = revealedValue + directBonus + forkBonus;

  const enemyAttacker = teLeastValuableAttacker(next, enemy, { c: moved.c, r: moved.r }, moved.id);
  const targetJustifiesRisk = givesCheck || bestTargetValue >= TE_BASE_PIECE_VALUES.rook || movedAttack.forkValue > TE_BASE_PIECE_VALUES.bishop;
  const riskPressure = enemyAttacker ? Math.max(0, movedValue - tePieceValue(enemyAttacker) * 0.25) : 0;
  const rawRelief = targetJustifiesRisk
    ? tacticalValue / Math.max(160, movedValue + riskPressure * 1.35)
    : tacticalValue / Math.max(260, movedValue * 2.2);
  const riskRelief = Math.max(0, Math.min(0.82, rawRelief * 0.34 * sacrificeScale));

  return {
    bonus: tacticalValue,
    riskRelief
  };
}

function teParallelDiscoveryTriggerValue(piece, moved, before, after, context = null) {
  const side = piece.side;
  const enemy = opponent(side);
  const scale = teWeight(context, "parallelDiscoveryTrigger");
  if (scale <= 0) return { value: 0, bestTargetValue: 0 };
  let value = 0;
  let bestTargetValue = 0;

  for (const slider of before.pieces.filter((item) => item.side === side && item.id !== piece.id && ["queen", "bishop"].includes(item.type))) {
    const afterSlider = after.pieces.find((item) => item.id === slider.id);
    if (!afterSlider) continue;
    for (const dir of BISHOP_DIRS.map((bishopDir) => ({ ...bishopDir, mode: "bishop" }))) {
      let current = { c: slider.c, r: slider.r };
      let afterCurrent = { c: afterSlider.c, r: afterSlider.r };
      let steps = 0;
      while (true) {
        const next = addVector(current, dir.vector);
        const afterNext = addVector(afterCurrent, dir.vector);
        if (!next || !afterNext) break;
        steps += 1;
        const sideA = addVector(current, dir.sideA);
        const sideB = addVector(current, dir.sideB);
        const occA = sideA ? getPieceAt(before.pieces, sideA.c, sideA.r) : null;
        const occB = sideB ? getPieceAt(before.pieces, sideB.c, sideB.r) : null;
        const beforeBlockers = teParallelBlockerPair(sideA, sideB, before);
        const pieceWasBlocker = occA?.id === piece.id || occB?.id === piece.id;
        if (pieceWasBlocker) {
          const afterSideA = addVector(afterCurrent, dir.sideA);
          const afterSideB = addVector(afterCurrent, dir.sideB);
          const afterBlockers = teParallelBlockerPair(afterSideA, afterSideB, after);
          if (!afterBlockers.blocked && !teSameLineSquare(moved, slider, next, dir)) {
            const beforeTarget = beforeBlockers.blocked
              ? null
              : teParallelLineTargetAfter(next, dir, before, slider.id, enemy);
            const target = teParallelLineTargetAfter(afterNext, dir, after, slider.id, enemy);
            if (target) {
              const targetValue = target.type === "king" ? 1500 : tePieceValue(target);
              const beforeTargetValue = beforeTarget ? (beforeTarget.type === "king" ? 1500 : tePieceValue(beforeTarget)) : 0;
              const shouldScore = beforeBlockers.blocked ||
                beforeTarget?.id !== target.id ||
                targetValue > beforeTargetValue + TE_BASE_PIECE_VALUES.pawn * 0.6;
              if (shouldScore) {
                const blockerValue = tePieceValue(piece);
                const base = target.type === "king"
                  ? 260
                  : targetValue * 0.22 + Math.max(0, targetValue - blockerValue * 0.45) * 0.14 + Math.max(0, targetValue - beforeTargetValue) * 0.16;
                const partner = occA?.id === piece.id ? occB : occA;
                const partialBlockerBoost = partner?.side === side ? 1.12 : beforeBlockers.partnerBoundary ? 1.08 : 1;
                value += base * teDistanceLineScale(steps) * teWeight(context, "discoveryTrigger") * scale * partialBlockerBoost;
                bestTargetValue = Math.max(bestTargetValue, targetValue);
              }
            }
          }
        }
        if (beforeBlockers.blocked) break;
        const occupant = getPieceAt(before.pieces, next.c, next.r, slider.id);
        if (occupant) break;
        current = next;
        afterCurrent = afterNext;
      }
    }
  }

  return { value, bestTargetValue };
}

function teParallelLineTargetAfter(start, dir, state, ignoreId, enemy) {
  return teFirstTwoOccupantsAfter(start, dir, state, ignoreId)
    .map((hit) => hit.piece)
    .find((item) => item?.side === enemy) ?? null;
}

function teMovedPieceAttackProfile(piece, state, enemy) {
  const targets = [];
  const attacks = teAttackSquares(piece, state);
  for (const target of state.pieces.filter((item) => item.side === enemy)) {
    if (!attacks.some((square) => square.c === target.c && square.r === target.r)) continue;
    targets.push(target.type === "king" ? 1500 : tePieceValue(target));
  }
  targets.sort((a, b) => b - a);
  const bestValue = targets[0] ?? 0;
  const valuable = targets.filter((value) => value >= TE_BASE_PIECE_VALUES.bishop).slice(0, 3);
  const forkValue = valuable.length >= 2 ? valuable.reduce((sum, value) => sum + value, 0) : 0;
  return { bestValue, forkValue, count: targets.length };
}

function teSameLineTacticLane(piece, a, b, state) {
  if (!a || !b) return false;
  for (const dir of teLineDirectionsForPiece(piece)) {
    const scan = teScanLine({ ...piece, c: a.c, r: a.r }, dir, state, 4);
    if (scan.hits.some((hit) => hit.c === b.c && hit.r === b.r)) return true;
  }
  return false;
}

function teLocalCycleMovePenalty(candidate, state, victim, tradeScore, context = null) {
  if (victim || candidate.move.castle || candidate.move.special || candidate.piece.type === "pawn") return 0;
  const scale = teWeight(context, "localCyclePenalty");
  if (scale <= 0) return 0;
  const recent = teRecentMovesForPiece(state, candidate.piece.id, 12);
  if (recent.length < 2) return 0;

  const target = candidate.move.to;
  const repeatedTarget = recent.some((entry) => entry.from && entry.from.c === target.c && entry.from.r === target.r) ||
    recent.some((entry) => entry.to && entry.to.c === target.c && entry.to.r === target.r);
  const localMoves = recent.filter((entry) => {
    const from = entry.from ?? teParseMoveLogPoint(entry.text, 0);
    const to = entry.to ?? teParseMoveLogPoint(entry.text, 1);
    return from && to && hexDistance(from, to) <= 3;
  }).length;
  if (!repeatedTarget && localMoves < 2) return 0;

  const givesCheck = teGivesCheck(candidate, state);
  const compensation = Math.max(0, tradeScore) + (givesCheck ? 80 : 0);
  const base = (repeatedTarget ? 70 : 35) + Math.max(0, localMoves - 1) * 28;
  return Math.max(0, base - compensation * 0.35) * scale;
}

function tePawnFileMajorShufflePenalty(candidate, state, victim, tradeScore, discoveryTrigger, context = null) {
  const piece = candidate.piece;
  const move = candidate.move;
  if (!["rook", "queen"].includes(piece.type) || victim || move.castle || move.special) return 0;
  if (move.to.c !== piece.c) return 0;
  const scale = teWeight(context, "pawnFileMajorShufflePenalty");
  if (scale <= 0) return 0;

  const sameFilePawns = state.pieces.filter((item) => item.type === "pawn" && item.c === piece.c);
  if (!sameFilePawns.length) return 0;

  const enemyKing = state.pieces.find((item) => item.side !== piece.side && item.type === "king");
  const kingPawnWall = enemyKing?.c === piece.c && sameFilePawns.some((pawn) =>
    teBetweenRows(move.to.r, enemyKing.r, pawn.r, 1)
  );
  const enemyMajorPawnWall = state.pieces.some((target) =>
    target.side !== piece.side &&
    target.c === piece.c &&
    target.type !== "king" &&
    tePieceValue(target) >= TE_BASE_PIECE_VALUES.bishop &&
    sameFilePawns.some((pawn) => teBetweenRows(move.to.r, target.r, pawn.r, 0))
  );
  const ownPawnWall = sameFilePawns.some((pawn) =>
    pawn.side === piece.side && teBetweenRows(piece.r, move.to.r, pawn.r, 1)
  );
  const staysBehindOwnPawn = sameFilePawns.some((pawn) =>
    pawn.side === piece.side &&
    Math.sign((move.to.r - pawn.r) || (piece.r - pawn.r)) === -SIDES[piece.side].dir &&
    Math.abs(move.to.r - pawn.r) <= 4
  );
  if (!kingPawnWall && !enemyMajorPawnWall && !ownPawnWall && !staysBehindOwnPawn) return 0;

  const givesCheck = teGivesCheck(candidate, state);
  const meaningfulDiscovery = (discoveryTrigger?.bonus ?? 0) > 70 || (discoveryTrigger?.riskRelief ?? 0) > 0.35;
  const meaningfulTrade = tradeScore > tePieceValue(piece) * 0.12;
  if (givesCheck || meaningfulDiscovery || meaningfulTrade) return 0;

  const recent = teRecentMovesForPiece(state, piece.id, 10);
  const localShuffle = recent.filter((entry) => {
    const from = entry.from ?? teParseMoveLogPoint(entry.text, 0);
    const to = entry.to ?? teParseMoveLogPoint(entry.text, 1);
    return from && to && from.c === piece.c && to.c === piece.c && Math.abs(from.r - to.r) <= 4;
  }).length;
  const ply = state.moveLog?.length ?? 0;
  const earlyScale = ply < 24 ? 1.35 : ply < 48 ? 1.0 : 0.65;
  const pieceScale = piece.type === "queen" ? 1.22 : 1.0;
  const wallScale = kingPawnWall ? 1.28 : enemyMajorPawnWall ? 1.18 : ownPawnWall ? 1.08 : 0.82;
  const repeatScale = 1 + Math.min(2, localShuffle) * 0.45;
  return (46 + localShuffle * 26) * earlyScale * pieceScale * wallScale * repeatScale * scale;
}

function teBetweenRows(a, b, x, margin = 0) {
  const min = Math.min(a, b) - margin;
  const max = Math.max(a, b) + margin;
  return x >= min && x <= max;
}

function teRecentMovesForPiece(state, pieceId, limit) {
  return (state.moveLog ?? [])
    .slice(-limit)
    .filter((entry) => entry.pieceId === pieceId)
    .map((entry) => ({
      ...entry,
      from: entry.from ?? teParseMoveLogPoint(entry.text, 0),
      to: entry.to ?? teParseMoveLogPoint(entry.text, 1)
    }));
}

function teParseMoveLogPoint(text, index) {
  const matches = [...String(text ?? "").matchAll(/\((\d+),(\d+)\)/g)];
  const match = matches[index];
  if (!match) return null;
  return { c: Number(match[1]), r: Number(match[2]) };
}

function teIsAbsolutePinnedPiece(piece, state) {
  if (piece.type === "king" || piece.type === "pawn") return false;
  const stripped = {
    ...state,
    pieces: state.pieces.filter((item) => item.id !== piece.id)
  };
  return isKingInCheck(piece.side, stripped);
}

function teReleasedLineTargetValue(piece, before, after) {
  let maxValue = 0;
  const enemy = opponent(piece.side);
  for (const slider of before.pieces.filter((item) => item.side === enemy && teIsLinePiece(item))) {
    for (const dir of teLineDirectionsForPiece(slider)) {
      const beforeLine = teScanLine(slider, dir, before, 3);
      const front = beforeLine.hits[0]?.piece;
      if (front?.id !== piece.id) continue;
      const back = beforeLine.hits[1]?.piece;
      if (!back || back.side !== piece.side || back.type === "king") continue;
      const afterLine = teScanLine(slider, dir, after, 2);
      const afterFront = afterLine.hits[0]?.piece;
      if (afterFront?.id === piece.id) continue;
      if (afterFront?.side === piece.side) {
        maxValue = Math.max(maxValue, tePieceValue(afterFront) * 0.65);
      } else if (!afterFront || afterFront.id === back.id) {
        maxValue = Math.max(maxValue, tePieceValue(back));
      }
    }
  }
  maxValue = Math.max(maxValue, teReleasedParallelTargetValue(piece, before, after));
  return maxValue;
}

function teReleasedParallelTargetValue(piece, before, after) {
  let maxValue = 0;
  const enemy = opponent(piece.side);
  for (const slider of before.pieces.filter((item) => item.side === enemy && ["queen", "bishop"].includes(item.type))) {
    for (const dir of BISHOP_DIRS.map((bishopDir) => ({ ...bishopDir, mode: "bishop" }))) {
      let current = { c: slider.c, r: slider.r };
      while (true) {
        const next = addVector(current, dir.vector);
        if (!next) break;
        const sideA = addVector(current, dir.sideA);
        const sideB = addVector(current, dir.sideB);
        const beforeBlockers = teParallelBlockerPair(sideA, sideB, before);
        if (beforeBlockers.partner?.id === piece.id && beforeBlockers.blocked) {
          const afterBlockers = teParallelBlockerPair(sideA, sideB, after);
          if (!afterBlockers.blocked) {
            const target = teFirstTwoOccupantsAfter(next, dir, before, slider.id)
              .map((hit) => hit.piece)
              .find((item) => item?.side === piece.side && item.id !== piece.id && item.type !== "king");
            if (target) maxValue = Math.max(maxValue, tePieceValue(target));
          }
        }
        if (beforeBlockers.blocked) break;
        const occupant = getPieceAt(before.pieces, next.c, next.r, slider.id);
        if (occupant) break;
        current = next;
      }
    }
  }
  return maxValue;
}

function teMinorPawnCapturePenalty(candidate, state, victim, tradeScore, exposure, context = null) {
  if (!teIsMinorPawnCapture(candidate, victim)) return 0;
  const ply = state.moveLog?.length ?? 0;
  if (ply > 40) return 0;

  const pieceValue = tePieceValue(candidate.piece);
  const victimValue = tePieceValue(victim);
  const developed = teDevelopedMinorCount(state, candidate.piece.side);
  let penalty = 120 + Math.max(0, 4 - developed) * 28;
  if (tradeScore < victimValue * 1.4) penalty += pieceValue * 0.55;
  if (exposure.penalty > 0) penalty += exposure.penalty * 0.55;
  if ((state.moveLog?.length ?? 0) < 18) penalty += 110;
  return penalty * teWeight(context, "minorPawnPenalty");
}

function teCheckMoveScore(candidate, state, exposure, tradeScore, victim, context = null) {
  const pieceValue = tePieceValue(candidate.piece);
  const ply = state.moveLog?.length ?? 0;
  let score = 105;

  if (victim && tradeScore > 0) score += Math.min(60, tradeScore * 0.18);
  if (exposure.penalty > 0) {
    score -= exposure.penalty * (pieceValue >= TE_BASE_PIECE_VALUES.rook ? 1.35 : 1.05) * teWeight(context, "checkSafety");
  }
  if (!victim && pieceValue >= TE_BASE_PIECE_VALUES.bishop && exposure.penalty > pieceValue * 0.25) {
    score -= pieceValue * 0.55 * teWeight(context, "checkSafety");
  }
  if (ply < 24 && ["queen", "rook"].includes(candidate.piece.type) && exposure.penalty > 0) {
    score -= pieceValue * 0.35 * teWeight(context, "checkSafety");
  }
  score -= teUnsafeCheckingLandingPenalty(candidate, state, tradeScore, victim, context);

  return Math.max(-pieceValue * 0.9, score);
}

function teUnsafeCheckingLandingPenalty(candidate, state, tradeScore, victim, context = null) {
  const next = teSimulateCandidate(state, candidate);
  if (next.winner === candidate.piece.side) return 0;
  const moved = next.pieces.find((piece) => piece.id === candidate.piece.id);
  if (!moved || moved.type === "king") return 0;

  const pieceValue = tePieceValue(moved);
  const enemy = opponent(moved.side);
  const target = { c: moved.c, r: moved.r };
  const attackers = next.pieces
    .filter((piece) => piece.side === enemy && piece.type !== "king")
    .filter((piece) => teAttackSquares(piece, next).some((square) => square.c === target.c && square.r === target.r));
  if (!attackers.length) return 0;

  const minAttackerValue = Math.min(...attackers.map((piece) => tePieceValue(piece)));
  const lowAttackers = attackers.filter((piece) => tePieceValue(piece) <= pieceValue * 1.05).length;
  if (minAttackerValue > pieceValue * 1.2 && lowAttackers <= 0) return 0;

  const defender = teLeastValuableAttacker(next, moved.side, target, moved.id, moved.id);
  const defenderRelief = defender ? Math.min(pieceValue * 0.32, tePieceValue(defender) * 0.18) : 0;
  const victimValue = victim ? teTargetPieceValue(victim, state, context) : 0;
  const compensation = Math.max(0, tradeScore) * 0.42 + victimValue * 0.38;
  const lowPressure = Math.max(0, pieceValue - minAttackerValue * 0.25);
  const multiPressure = Math.max(0, lowAttackers - 1) * pieceValue * 0.18;
  const knightContact = moved.type === "knight" && lowAttackers >= 2 ? pieceValue * 0.16 : 0;
  const raw = lowPressure * 0.58 + multiPressure + knightContact - defenderRelief - compensation;
  return Math.max(0, raw) * teWeight(context, "checkSafety");
}

function teImmediateTradeScore(candidate, state, victim, tables, context = null) {
  const victimValue = teTargetPieceValue(victim, state, context);
  const moverValue = tePostMoveCandidateValue(candidate, state, context);
  const targetIdx = teIndex(candidate.move.to.c, candidate.move.to.r);
  const targetControl = tables.control[targetIdx];
  const directRecapture = teBestDirectRecapture(candidate, state);
  const ownSupport = Math.max(0, targetControl);
  const enemyPressure = Math.max(Math.max(0, -targetControl), directRecapture ? 1 : 0);

  if (enemyPressure <= 0) return victimValue;

  const supportDiscount = Math.min(0.55, ownSupport * 0.12);
  const recaptureLoss = directRecapture
    ? moverValue * (1 - supportDiscount) - Math.min(directRecapture.attackerValue, victimValue) * 0.18
    : moverValue * (1 - supportDiscount) * 0.55;
  return victimValue - recaptureLoss - enemyPressure * moverValue * 0.12;
}

function tePostMoveCandidateValue(candidate, state, context = null) {
  const next = teSimulateCandidate(state, candidate);
  const moved = next.pieces.find((piece) => piece.id === candidate.piece.id);
  return moved ? teTargetPieceValue(moved, next, context) : teTargetPieceValue(candidate.piece, state, context);
}

function teStaticExchangeScore(candidate, state, maxPlies = 5, context = null) {
  const victim = teCapturedPiece(candidate, state);
  if (!victim) return 0;

  let score = teTargetPieceValue(victim, state, context);
  let next = teSimulateCandidate(state, candidate);
  const target = { c: candidate.move.to.c, r: candidate.move.to.r };
  let side = opponent(candidate.piece.side);
  let occupant = getPieceAt(next.pieces, target.c, target.r);
  let occupantValue = occupant ? teTargetPieceValue(occupant, next, context) : tePostMoveCandidateValue(candidate, state, context);
  let sign = -1;

  for (let ply = 0; ply < maxPlies; ply += 1) {
    const attacker = teLeastValuableAttacker(next, side, target, occupant?.id ?? null);
    if (!attacker) break;
    const reply = teFindMoveToTarget(attacker, next, target);
    if (!reply) break;

    score += sign * occupantValue;
    next = applyMoveToState({ ...next, turn: side }, attacker, reply);
    if (next.pendingPromotion) {
      next = promotePawn(next, { side, type: "queen" });
    }
    occupant = getPieceAt(next.pieces, target.c, target.r);
    occupantValue = teTargetPieceValue(attacker, next, context);
    side = opponent(side);
    sign *= -1;
  }

  return score;
}

function tePostMoveExposure(candidate, state) {
  const next = teSimulateCandidate(state, candidate);
  const moved = next.pieces.find((piece) => piece.id === candidate.piece.id);
  const pieceValue = moved ? tePieceValue(moved) : tePieceValue(candidate.piece);
  const kingThreat = teEnemyKingContactThreat(candidate, state);
  if (pieceValue < TE_BASE_PIECE_VALUES.bishop && !teCapturedPiece(candidate, state)) {
    return { penalty: kingThreat.penalty, minEnemy: kingThreat.minEnemy, minOwn: Infinity, kingThreat };
  }

  if (!moved || moved.type === "king") {
    return { penalty: kingThreat.penalty, minEnemy: kingThreat.minEnemy, minOwn: Infinity, kingThreat };
  }

  const target = { c: moved.c, r: moved.r };
  const enemyAttacker = teLeastValuableAttacker(next, opponent(moved.side), target, moved.id);
  if (!enemyAttacker && kingThreat.penalty <= 0) return { penalty: 0, minEnemy: Infinity, minOwn: Infinity, kingThreat };

  const defender = teLeastValuableAttacker(next, moved.side, target, moved.id, moved.id);
  const minEnemy = enemyAttacker ? Math.min(tePieceValue(enemyAttacker), kingThreat.minEnemy) : kingThreat.minEnemy;
  const minOwn = defender ? tePieceValue(defender) : Infinity;
  const defenderRelief = Number.isFinite(minOwn) ? Math.min(pieceValue * 0.42, minOwn * 0.22) : 0;
  const lowPiecePressure = minEnemy < pieceValue ? 1 : 0.45;
  const normalPenalty = Number.isFinite(minEnemy)
    ? Math.max(0, pieceValue - minEnemy * 0.25 - defenderRelief) * lowPiecePressure
    : 0;
  const penalty = Math.max(normalPenalty, kingThreat.penalty);
  return { penalty, minEnemy, minOwn, kingThreat };
}

function teEnemyKingContactThreat(candidate, state) {
  if (candidate.piece.type === "king") {
    return { penalty: 0, minEnemy: Infinity, mode: null };
  }

  const next = teSimulateCandidate(state, candidate);
  const moved = next.pieces.find((piece) => piece.id === candidate.piece.id);
  const enemyKing = next.pieces.find((piece) => piece.side === opponent(candidate.piece.side) && piece.type === "king");
  if (!moved || !enemyKing) return { penalty: 0, minEnemy: Infinity, mode: null };

  const mode = teKingThreatModeForPiece(candidate, next, moved, enemyKing);
  if (!mode) return { penalty: 0, minEnemy: Infinity, mode: null };

  const pieceValue = tePieceValue(moved);
  const defender = teLeastValuableAttacker(next, moved.side, { c: moved.c, r: moved.r }, moved.id, moved.id);
  const defenderRelief = defender ? Math.min(pieceValue * 0.62, tePieceValue(defender) * 0.28) : 0;
  const modeScale = mode === "king-extra-latent" ? 0.42 : 1;
  const floorScale = mode === "king-extra-latent" ? 0.18 : 0.42;
  const penalty = Math.max(pieceValue * floorScale, pieceValue * 0.86 * modeScale - defenderRelief);
  return { penalty, minEnemy: TE_BASE_PIECE_VALUES.king, mode, defended: Boolean(defender) };
}

function teKingThreatModeForPiece(candidate, state, moved, enemyKing) {
  if (teIsKingRookAdjacent(moved, enemyKing)) return "king-six";
  if (["queen", "rook"].includes(moved.type)) return null;
  if (["bishop", "advisor", "knight"].includes(moved.type) && teIsKingBishopAdjacent(moved, enemyKing)) {
    return teCanKingReachExtraSquare(enemyKing, moved, state) ? "king-extra" : "king-extra-latent";
  }
  if (moved.type === "pawn" && teEnhancedPawnTouchesKing(moved, enemyKing)) {
    return teCanKingReachExtraSquare(enemyKing, moved, state) ? "king-extra" : "king-extra-latent";
  }
  return null;
}

function teEnhancedPawnTouchesKing(pawn, king) {
  if (!teIsInEnemyHalf(pawn)) return false;
  const forward = {
    ...pawn,
    r: pawn.r + SIDES[pawn.side].dir
  };
  return tePawnAttackCellsFrom(forward).some((cell) => cell.c === king.c && cell.r === king.r);
}

function teCanKingReachExtraSquare(king, target, state) {
  return kingDiagonalAllowed(king, target, state);
}

function teIsKingRookAdjacent(piece, king) {
  return ROOK_DIRS.some((vector) => {
    const cell = addVector(king, vector);
    return cell?.c === piece.c && cell?.r === piece.r;
  });
}

function teIsKingBishopAdjacent(piece, king) {
  return BISHOP_DIRS.some((dir) => {
    const cell = addVector(king, dir.vector);
    return cell?.c === piece.c && cell?.r === piece.r;
  });
}

function teLeastValuableAttacker(state, side, target, occupantId = null, excludeId = null) {
  let best = null;
  for (const attacker of state.pieces.filter((piece) => piece.side === side && piece.id !== excludeId)) {
    if (!teAttackSquares(attacker, state).some((square) => square.c === target.c && square.r === target.r)) continue;
    if (occupantId && attacker.id === occupantId) continue;
    if (!best || tePieceValue(attacker) < tePieceValue(best)) best = attacker;
  }
  return best;
}

function teFindMoveToTarget(piece, state, target) {
  const turnState = { ...state, turn: piece.side };
  return getPseudoMoves(piece, turnState, {
    attackOnly: false,
    ignoreId: piece.id
  }).find((move) => move.to.c === target.c && move.to.r === target.r) ?? null;
}

function teOpeningPiecePenalty(candidate, state, victim, tradeScore, exposure, context = null) {
  const ply = state.moveLog?.length ?? 0;
  if (ply > 18 || candidate.move.castle || candidate.piece.type === "king" || candidate.piece.type === "pawn") return 0;
  if (victim && victim.type !== "pawn" && tradeScore > tePieceValue(candidate.piece) * 0.45) return 0;

  const piece = candidate.piece;
  const majorScale = teWeight(context, "majorOpeningDiscipline");
  const minorScale = teWeight(context, "minorPawnPenalty");
  const movedFromHome = piece.r === SIDES[piece.side].homeRow && !piece.moved;
  const risky = exposure.penalty > 0 || !victim || victim?.type === "pawn";
  if (piece.type === "queen" && victim?.type === "pawn") {
    return ((movedFromHome ? 1550 : 1320) + Math.max(0, exposure.penalty * 0.20)) * majorScale;
  }
  if (piece.type === "rook" && victim?.type === "pawn") {
    return ((movedFromHome ? 760 : 560) + Math.max(0, exposure.penalty * 0.12)) * majorScale;
  }
  if (piece.type === "bishop" && victim?.type === "pawn") {
    return ((movedFromHome ? 170 : 360) + Math.max(0, exposure.penalty * 0.18)) * minorScale;
  }
  if (piece.type === "advisor" && victim?.type === "pawn") return (movedFromHome ? 110 : 240) * minorScale;
  if (!movedFromHome || !risky) return 0;

  if (piece.type === "queen") return (145 + Math.max(0, exposure.penalty * 0.20)) * majorScale;
  if (piece.type === "rook") return (90 + Math.max(0, exposure.penalty * 0.12)) * majorScale;
  return 0;
}

function teBestDirectRecapture(candidate, state) {
  const next = teSimulateCandidate(state, candidate);
  const moved = next.pieces.find((piece) => piece.id === candidate.piece.id);
  if (!moved) return null;

  const enemy = opponent(candidate.piece.side);
  let best = null;
  for (const attacker of next.pieces.filter((piece) => piece.side === enemy)) {
    for (const reply of getPseudoMoves(attacker, next, { attackOnly: true, ignoreId: attacker.id })) {
      const recapturesMovedPiece =
        reply.captureId === moved.id ||
        reply.enPassantCaptureId === moved.id ||
        (reply.to.c === moved.c && reply.to.r === moved.r && getPieceAt(next.pieces, moved.c, moved.r)?.id === moved.id);
      if (!recapturesMovedPiece) continue;
      const attackerValue = tePieceValue(attacker);
      if (!best || attackerValue < best.attackerValue) {
        best = { attacker, attackerValue, move: reply };
      }
    }
  }
  return best;
}

function teLegalCandidates(state, side) {
  const revision = getSearchStateRevision(state);
  let cached = teLegalCandidatesCache.get(state);
  if (!cached || cached.revision !== revision) {
    cached = { revision, bySide: new Map() };
    teLegalCandidatesCache.set(state, cached);
  }
  const bySide = cached.bySide;
  if (bySide.has(side)) return bySide.get(side);
  const turnState = state.turn === side ? state : { ...state, turn: side };
  const candidates = turnState.pieces
    .filter((piece) => piece.side === side)
    .flatMap((piece) => getLegalMoves(piece, turnState).map((move) => ({ piece, move })))
    .filter((candidate) => !teIsAiForbiddenDarkKingMove(candidate, turnState));
  bySide.set(side, candidates);
  return candidates;
}

function teIsAiForbiddenDarkKingMove(candidate, state) {
  return Boolean(
    state.variant === VARIANTS.darkReveal &&
    candidate?.piece?.hidden &&
    candidate.piece.royalRole === "darkKing" &&
    candidate.piece.type !== "king"
  );
}

function teCollectAttacks(state, side) {
  return state.pieces
    .filter((piece) => piece.side === side)
    .map((piece) => {
      const value = tePieceValue(piece);
      const pinProfile = tePinControlProfile(piece, state);
      const pinWeight = pinProfile.weight;
      const attackType = effectivePieceType(piece);
      const kingWeight = attackType === "king" ? 0.45 : 1;
      const controlWeight = pinWeight * kingWeight;
      return {
        pieceId: piece.id,
        from: { c: piece.c, r: piece.r },
        type: attackType,
        side,
        value,
        controlWeight,
        pinnedWeight: pinWeight,
        coverageWeight: teCoverageWeight(piece) * controlWeight,
        lowControlWeight: teLowPieceControlWeight(piece) * controlWeight,
        fullControlSquares: pinProfile.fullControlSquares,
        squares: teAttackSquares(piece, state)
      };
    });
}

function teAttackSquareControlWeight(attack, square = null) {
  if (!square || !attack.fullControlSquares?.has(coordKey(square.c, square.r))) return attack.controlWeight;
  const kingWeight = attack.type === "king" ? 0.45 : 1;
  return kingWeight;
}

function teAttackSquareWeightScale(attack, square = null) {
  if (!attack.controlWeight) return 1;
  return teAttackSquareControlWeight(attack, square) / attack.controlWeight;
}

function teBuildControlDetails(attacks, side) {
  const details = teEmptyControlDetails();
  const enemy = opponent(side);
  for (const attack of attacks[side]) {
    for (const square of attack.squares) {
      teAddControlRecord(details[teIndex(square.c, square.r)], "own", attack, square);
    }
  }
  for (const attack of attacks[enemy]) {
    for (const square of attack.squares) {
      teAddControlRecord(details[teIndex(square.c, square.r)], "enemy", attack, square);
    }
  }
  return details;
}

function teEmptyControlDetails() {
  return Array.from({ length: BOARD_SIZE * BOARD_SIZE }, () => ({
    own: [],
    enemy: [],
    minOwnValue: Infinity,
    minEnemyValue: Infinity,
    minOwnNonKingValue: Infinity,
    minEnemyNonKingValue: Infinity
  }));
}

function teAddControlRecord(detail, relation, attack, square = null) {
  const controlWeight = teAttackSquareControlWeight(attack, square);
  const record = {
    pieceId: attack.pieceId,
    type: attack.type,
    side: attack.side,
    value: attack.value,
    controlWeight,
    pinnedWeight: attack.pinnedWeight
  };
  detail[relation].push(record);
  const minKey = relation === "own" ? "minOwnValue" : "minEnemyValue";
  const nonKingKey = relation === "own" ? "minOwnNonKingValue" : "minEnemyNonKingValue";
  detail[minKey] = Math.min(detail[minKey], attack.value);
  if (attack.type !== "king") detail[nonKingKey] = Math.min(detail[nonKingKey], attack.value);
}

function teAttackSquares(piece, state) {
  if (effectivePieceType(piece) === "pawn") return tePawnAttackSquares(piece);
  return getPseudoMoves(piece, state, {
    attackOnly: true,
    ignoreId: piece.id
  }).map((move) => move.to);
}

function tePawnAttackSquares(piece) {
  const basic = tePawnAttackCellsFrom(piece);
  if (!teIsInEnemyHalf(piece)) return basic;
  const forward = {
    ...piece,
    r: piece.r + SIDES[piece.side].dir
  };
  return teUniqueSquares([...basic, ...tePawnAttackCellsFrom(forward)]);
}

function tePawnAttackCellsFrom(pieceLike) {
  const targetRow =
    pieceLike.side === "red"
      ? pieceLike.r + (pieceLike.c % 2 === 0 ? 1 : 0)
      : pieceLike.r - (pieceLike.c % 2 === 1 ? 1 : 0);
  return [
    { c: pieceLike.c - 1, r: targetRow },
    { c: pieceLike.c + 1, r: targetRow }
  ].filter((cell) => cell.c >= 1 && cell.c <= BOARD_SIZE && cell.r >= 1 && cell.r <= BOARD_SIZE);
}

function teUniqueSquares(squares) {
  const seen = new Set();
  return squares.filter((square) => {
    const key = coordKey(square.c, square.r);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function tePseudoMovesForPiece(piece, state) {
  return getPseudoMoves(piece, state, {
    attackOnly: false,
    ignoreId: piece.id
  }).filter((move) => {
    const occupant = getPieceAt(state.pieces, move.to.c, move.to.r, piece.id);
    return !occupant || occupant.side !== piece.side;
  });
}

function teCanUseAsDiscoveryScreen(piece, state) {
  if (!piece || piece.type === "king" || !state) return false;
  return getLegalMoves(piece, { ...state, turn: piece.side }).length > 0;
}

function teVirtualStateAfterPseudoMove(state, piece, to) {
  const pieces = state.pieces
    .filter((item) => !(item.c === to.c && item.r === to.r && item.side !== piece.side))
    .map((item) => item.id === piece.id ? { ...item, c: to.c, r: to.r } : item);
  return { ...state, pieces };
}

function teSimulateCandidate(state, candidate) {
  let next = applyMoveToState(state, candidate.piece, candidate.move, { search: true, skipStatus: true });
  if (next.pendingPromotion) {
    next = promotePawn(next, {
      side: candidate.piece.side,
      type: "queen"
    }, { search: true, skipStatus: true });
  }
  return next;
}

function teWithSearchCandidate(state, candidate, context, callback) {
  if (context?.searchStateMode === "clone") {
    if (context) context.clonedSearchStates += 1;
    return callback(teSimulateCandidate(state, candidate));
  }
  const cacheSnapshot = {
    stateKey: teStateKeyCache.get(state),
    legalCandidates: teLegalCandidatesCache.get(state)
  };
  const undo = makeSearchMoveInPlace(state, candidate.piece, candidate.move, {
    autoPromote: { side: candidate.piece.side, type: "queen" }
  });
  if (!undo) {
    if (context) context.clonedSearchStates += 1;
    return callback(teSimulateCandidate(state, candidate));
  }
  if (context) context.madeMoves += 1;
  try {
    return callback(state);
  } finally {
    unmakeSearchMoveInPlace(state, undo);
    teRestoreMutableStateCaches(state, cacheSnapshot);
    if (context) context.unmadeMoves += 1;
  }
}

function teRestoreMutableStateCaches(state, snapshot) {
  const revision = getSearchStateRevision(state);
  if (snapshot?.stateKey?.key) {
    teStateKeyCache.set(state, { revision, key: snapshot.stateKey.key });
  } else {
    teStateKeyCache.delete(state);
  }
  if (snapshot?.legalCandidates?.bySide) {
    teLegalCandidatesCache.set(state, { revision, bySide: snapshot.legalCandidates.bySide });
  } else {
    teLegalCandidatesCache.delete(state);
  }
}

function teSimulateRecordedCandidate(state, candidate) {
  let next = applyMoveToState(state, candidate.piece, candidate.move);
  if (next.pendingPromotion) {
    next = promotePawn(next, {
      side: candidate.piece.side,
      type: "queen"
    });
  }
  return next;
}

function teCapturedPiece(candidate, state) {
  if (candidate.move.enPassantCaptureId) {
    return state.pieces.find((piece) => piece.id === candidate.move.enPassantCaptureId) ?? null;
  }
  if (candidate.move.captureId) {
    return state.pieces.find((piece) => piece.id === candidate.move.captureId) ??
      getPieceAt(state.pieces, candidate.move.to.c, candidate.move.to.r, candidate.piece.id);
  }
  return null;
}

function teIsNoisyMove(candidate, state, weights = null) {
  return Boolean(
    teCapturedPiece(candidate, state) ||
    candidate.move.enPassantCaptureId ||
    teIsPromotionMove(candidate.piece, candidate.move) ||
    teIsConstructiveCheck(candidate, state, weights) ||
    teIsConstructiveDiscoveryTrigger(candidate, state, weights)
  );
}

function teGivesCheck(candidate, state) {
  const next = teSimulateCandidate(state, candidate);
  return !next.winner && isKingInCheck(opponent(candidate.piece.side), next);
}

function teIsConstructiveCheck(candidate, state, weights = null) {
  if (!teGivesCheck(candidate, state)) return false;
  const victim = teCapturedPiece(candidate, state);
  const tables = buildTableAnalysis(state, weights).bySide[candidate.piece.side];
  const tradeScore = victim
    ? Math.min(teImmediateTradeScore(candidate, state, victim, tables, weights), teStaticExchangeScore(candidate, state, 5, weights))
    : 0;
  return teCheckMoveScore(candidate, state, tePostMoveExposure(candidate, state), tradeScore, victim, weights) > 0;
}

function teIsConstructiveDiscoveryTrigger(candidate, state, weights = null) {
  if (candidate.piece.type === "king" || candidate.move.castle) return false;
  const victim = teCapturedPiece(candidate, state);
  const tradeScore = victim ? teStaticExchangeScore(candidate, state, 5, weights) : 0;
  const trigger = teDiscoveryTriggerMoveInfo(candidate, state, victim, tradeScore, weights);
  return trigger.bonus >= 120 || trigger.riskRelief >= 0.28;
}

function teIsPromotionMove(piece, move) {
  if (piece.type !== "pawn") return false;
  return move.to.r === SIDES[piece.side].homeRow + SIDES[piece.side].dir * 9;
}

function teTerminalScore(state, perspective, ply) {
  if (state.winner === "draw") return 0;
  if (!state.winner) return evaluateTablePosition(state, perspective);
  return state.winner === perspective ? TE_MATE_SCORE - ply : -TE_MATE_SCORE + ply;
}

function teKingSafety(state, side, control, details, weights = null) {
  const king = state.pieces.find((piece) => piece.side === side && piece.type === "king");
  if (!king) return -TE_MATE_SCORE / 2;
  let score = isKingInCheck(side, state) ? -95 : 0;
  for (let dc = -1; dc <= 1; dc += 1) {
    for (let dr = -1; dr <= 1; dr += 1) {
      if (!dc && !dr) continue;
      const c = king.c + dc;
      const r = king.r + dr;
      if (c < 1 || c > BOARD_SIZE || r < 1 || r > BOARD_SIZE) continue;
      const idx = teIndex(c, r);
      const pressure = control[idx];
      const detail = details[idx];
      if (pressure < 0) score += pressure * 16;
      if (pressure > 0) score += Math.min(pressure * 5, 15);
      if (detail.minEnemyNonKingValue < Infinity) score -= Math.max(4, 30 - detail.minEnemyNonKingValue / 18);
    }
  }
  score += teKingAttackActivityScore(state, side, weights);
  return score;
}

function teKingAttackActivityScore(state, side, weights = null) {
  const phase = teKingAttackPhase(state, side, weights);
  const king = state.pieces.find((piece) => piece.side === side && piece.type === "king");
  if (!king) return 0;
  let score = 0;
  if (phase > 0) {
    const center = teCenterWeight(king.c, king.r);
    const enemyHome = SIDES[opponent(side)].homeRow;
    const forward = Math.max(0, 1 - Math.abs(king.r - enemyHome) / 9);
    score += phase * (center * 70 + forward * 22);
  }
  score += teKingChasePhase(state, side, weights) * teKingChasePressure(weights) * teKingProximityScore(king, state);
  return score;
}

function teKingAttackMoveScore(candidate, state, context = null) {
  const phase = teKingAttackPhase(state, candidate.piece.side, context);
  const fromCenter = teCenterWeight(candidate.move.from.c, candidate.move.from.r);
  const toCenter = teCenterWeight(candidate.move.to.c, candidate.move.to.r);
  const centerGain = toCenter - fromCenter;
  let score = 0;
  if (phase > 0) {
    const forward = candidate.piece.side === "red"
      ? candidate.move.to.r - candidate.move.from.r
      : candidate.move.from.r - candidate.move.to.r;
    score += phase * (centerGain * 150 + Math.max(0, forward) * 10);
  }

  const ply = state.moveLog?.length ?? 0;
  if (ply >= 28 && centerGain > 0) {
    const ratio = teOpponentMaterialRatio(state, candidate.piece.side);
    const threshold = teWeight(context, "kingAttackMaterialThreshold");
    const premature = Math.min(1, Math.max(0, (ratio - threshold) / Math.max(0.12, 1 - threshold)));
    score -= centerGain * 120 * premature;
  }

  const chasePhase = teKingChasePhase(state, candidate.piece.side, context);
  if (chasePhase > 0) {
    const enemyKing = state.pieces.find((piece) => piece.side === opponent(candidate.piece.side) && piece.type === "king");
    if (enemyKing) {
      const before = hexDistance(candidate.move.from, enemyKing);
      const after = hexDistance(candidate.move.to, enemyKing);
      score += chasePhase * teKingChasePressure(context) * (before - after) * 70;
    }
  }
  return score;
}

function teKingAttackPhase(state, side, weights = null) {
  const ply = state.moveLog?.length ?? 0;
  const threshold = teWeight(weights, "kingAttackMaterialThreshold");
  const ratio = teOpponentMaterialRatio(state, side);
  if (ratio > threshold) return 0;
  const materialPhase = Math.min(1, (threshold - ratio) / Math.max(0.12, threshold * 0.55));
  const movePhase = Math.max(0.55, Math.min(1, (ply - 18) / 22));
  return materialPhase * movePhase;
}

function teOpponentMaterialRatio(state, side) {
  return teSideNonKingBaseMaterial(state, opponent(side)) / TE_INITIAL_SIDE_MATERIAL;
}

function teKingChasePhase(state, side, weights = null) {
  const ply = state.moveLog?.length ?? 0;
  const threshold = teWeight(weights, "kingChaseMaterialThreshold");
  const ratio = teOpponentMaterialRatio(state, side);
  if (ratio > threshold) return 0;
  const materialPhase = Math.min(1, (threshold - ratio) / Math.max(0.08, threshold * 0.65));
  const movePhase = Math.max(0.45, Math.min(1, (ply - 22) / 24));
  return materialPhase * movePhase;
}

function teKingChasePressure(weights = null) {
  return teWeight(weights, "kingChasePressure");
}

function teKingProximityScore(king, state) {
  const enemyKing = state.pieces.find((piece) => piece.side === opponent(king.side) && piece.type === "king");
  if (!enemyKing) return 0;
  return Math.max(0, 10 - hexDistance(king, enemyKing)) * 16;
}

function teSideNonKingBaseMaterial(state, side) {
  return state.pieces
    .filter((piece) => piece.side === side && piece.type !== "king")
    .reduce((sum, piece) => sum + (TE_BASE_PIECE_VALUES[piece.type] ?? 0), 0);
}

function teMajorExposurePenalty(state, side, details) {
  let penalty = 0;
  for (const piece of state.pieces.filter((item) => item.side === side && item.type !== "king")) {
    const value = tePieceValue(piece);
    const idx = teIndex(piece.c, piece.r);
    const detail = details[idx];
    const minEnemy = detail.minEnemyNonKingValue;
    if (minEnemy >= value || minEnemy === Infinity) continue;

    const minOwn = detail.minOwnNonKingValue;
    const defenderRelief = minOwn < Infinity ? Math.min(value * 0.30, minOwn * 0.16) : 0;
    const risk = Math.max(0, value - minEnemy * 0.35 - defenderRelief);
    const multiplier = value >= TE_BASE_PIECE_VALUES.rook ? 0.70 : 0.45;
    penalty -= risk * multiplier;
  }
  return penalty;
}

function teOpeningDisciplinePenalty(state, side, weights = null) {
  const ply = state.moveLog?.length ?? 0;
  if (ply > 22) return 0;

  let penalty = 0;
  const balanceScale = teWeight(weights, "openingBalance");
  const kingScale = teWeight(weights, "kingWalkPenalty");
  const majorScale = teWeight(weights, "majorOpeningDiscipline");
  const enemyHasQueen = state.pieces.some((piece) => piece.side === opponent(side) && piece.type === "queen");
  const homeRow = SIDES[side].homeRow;
  let developedMinorCount = 0;
  let advancedPawnCount = 0;
  const king = state.pieces.find((piece) => piece.side === side && piece.type === "king");
  for (const piece of state.pieces.filter((item) => item.side === side)) {
    if (["knight", "bishop", "advisor"].includes(piece.type) && piece.r !== homeRow) developedMinorCount += 1;
    if (piece.type === "pawn" && tePawnProgress(piece) >= 2) advancedPawnCount += 1;
  }
  if (king && !teHasCastled(state, side)) {
    if (king.moved) {
      const displacement = Math.abs(king.r - homeRow) + Math.abs(king.c - 6) * 0.55;
      const readiness = developedMinorCount >= 5 ? 1.35 : developedMinorCount >= 4 ? 1.15 : developedMinorCount >= 3 ? 0.85 : 0.45;
      penalty -= (300 + displacement * 58 + Math.min(140, ply * 7)) * kingScale;
      penalty -= (185 + developedMinorCount * 24) * readiness * teWeight(weights, "castlingReadiness");
    } else if (king.r !== homeRow) {
      penalty -= (420 + Math.abs(king.r - homeRow) * 45) * kingScale;
    }
  }
  for (const piece of state.pieces.filter((item) => item.side === side)) {
    if (piece.type === "queen" && (piece.r !== homeRow || piece.c !== 5)) {
      const progress = Math.abs(piece.r - homeRow) + Math.abs(piece.c - 5) * 0.6;
      penalty -= ((enemyHasQueen ? 520 : 140) + progress * 28) * majorScale;
    }
    if (piece.type === "rook" && piece.r !== homeRow) {
      const progress = Math.abs(piece.r - homeRow);
      penalty -= (180 + progress * 18) * majorScale;
    }
  }
  if (ply >= 6 && developedMinorCount === 0) penalty -= Math.min(140, (ply - 4) * 18) * balanceScale;
  if (advancedPawnCount > developedMinorCount + 3) {
    penalty -= (advancedPawnCount - developedMinorCount - 3) * 34 * balanceScale;
  }
  if (developedMinorCount > advancedPawnCount + 2) {
    penalty -= (developedMinorCount - advancedPawnCount - 2) * 70 * balanceScale;
  }
  return penalty;
}

function teHasCastled(state, side) {
  return Boolean(state.moveLog?.some((entry) => entry.side === side && entry.castle));
}

function teMostUrgentHangingPiece(state, tables) {
  let worst = null;
  for (const piece of state.pieces.filter((item) => item.side === state.turn && item.type !== "king")) {
    const value = tePieceValue(piece);
    if (value < TE_BASE_PIECE_VALUES.bishop) continue;
    const detail = tables.details[teIndex(piece.c, piece.r)];
    if (detail.minEnemyNonKingValue >= value) continue;
    const risk = value - detail.minEnemyNonKingValue * 0.35;
    if (!worst || risk > worst.risk) worst = { ...piece, risk };
  }
  return worst;
}

function teMobilityBonus(piece, state) {
  if (piece.type === "king") return 0;
  return Math.min(18, tePseudoMovesForPiece(piece, state).length * 1.5);
}

function tePieceValue(piece) {
  if (!piece) return 0;
  const royalTarget = piece.royalRole === "darkKing" ? TE_DARK_REVEAL_ROYAL_TARGET_VALUE : 0;
  if (piece.hidden) {
    const actual = teBasePieceValue({ ...piece, hidden: false });
    const movement = teHiddenMoveTypeValue(piece);
    const premium = TE_DARK_REVEAL_HIDDEN_PREMIUM[piece.type] ?? 0;
    const blended = actual * TE_DARK_REVEAL_ACTUAL_VALUE_WEIGHT +
      movement * TE_DARK_REVEAL_MOVE_VALUE_WEIGHT +
      premium * 0.25;
    return teClampBetween(blended, actual, movement) + royalTarget;
  }
  return teBasePieceValue(piece) + royalTarget;
}

function teHiddenMoveTypeValue(piece) {
  const type = effectivePieceType(piece);
  if (type === "king") return TE_BASE_PIECE_VALUES.king;
  return TE_BASE_PIECE_VALUES[type] ?? 0;
}

function teClampBetween(value, a, b) {
  const min = Math.min(a, b);
  const max = Math.max(a, b);
  return Math.max(min, Math.min(max, value));
}

function teBasePieceValue(piece) {
  if (!piece) return 0;
  if (piece.type !== "pawn") return TE_BASE_PIECE_VALUES[piece.type] ?? 0;
  const start = SIDES[piece.side].pawnRow;
  const promotion = SIDES[piece.side].homeRow + SIDES[piece.side].dir * 9;
  const total = Math.max(1, Math.abs(promotion - start));
  const progress = Math.max(0, Math.min(total, Math.abs(piece.r - start)));
  const progressRatio = progress / total;
  const enemyHalfBonus = teIsInEnemyHalf(piece) ? 1.0 + 0.5 * tePawnAdvanceScale : 1.0;
  const multiplier = Math.max(enemyHalfBonus, 1.0 + progressRatio * tePawnAdvanceScale);
  return TE_BASE_PIECE_VALUES.pawn * multiplier;
}

function teTargetPieceValue(piece, state = null, context = null) {
  if (!piece) return 0;
  let value = tePieceValue(piece);
  if (piece.type !== "pawn" || !state) return value;
  const scale = teWeight(context, "passedPawnTargetValue");
  if (scale <= 0) return value;
  const passed = tePassedPawnInfo(piece, state);
  if (passed.value <= 0) return value;
  const progress = Math.max(0, tePawnProgress(piece));
  const urgency = 0.58 + Math.min(4, progress) * 0.08;
  value += passed.value * urgency * scale;
  return value;
}

function teNonKingMaterial(state, side) {
  return state.pieces
    .filter((piece) => piece.side === side && piece.type !== "king")
    .reduce((sum, piece) => sum + tePieceValue(piece), 0);
}

function teCoverageWeight(piece) {
  if (piece.type === "king") return TE_COVERAGE_WEIGHTS.king;
  const value = tePieceValue(piece);
  return Math.max(5, 32 - Math.sqrt(value / 100) * 8);
}

function tePawnProgress(piece) {
  if (piece.type !== "pawn") return 0;
  return piece.side === "red" ? piece.r - SIDES.red.pawnRow : SIDES.green.pawnRow - piece.r;
}

function tePawnMoveProgress(piece, move) {
  if (piece.type !== "pawn") return 0;
  return piece.side === "red" ? move.to.r - piece.r : piece.r - move.to.r;
}

function teInitialPawnLeapProgress(piece, state) {
  if (piece.type !== "pawn" || !piece.moved) return 0;
  const firstMove = state.moveLog?.find((entry) => entry.pieceId === piece.id);
  if (!firstMove || firstMove.side !== piece.side || firstMove.piece !== "pawn") return 0;
  const from = firstMove.from ?? teParseMoveLogPoint(firstMove.text, 0);
  const to = firstMove.to ?? teParseMoveLogPoint(firstMove.text, 1);
  if (!from || !to || from.c !== to.c || from.c !== piece.c) return 0;
  if (from.r !== SIDES[piece.side].pawnRow) return 0;
  return piece.side === "red" ? to.r - from.r : from.r - to.r;
}

function tePawnStructureScore(piece, state, weights = null) {
  const progress = tePawnProgress(piece);
  const ply = state.moveLog?.length ?? 0;
  const earlyScale = ply < 14 ? 0.55 : 1;
  const capped = Math.min(progress, 3);
  const extra = Math.max(0, progress - 3);
  let score = progress > 0 ? (capped * 5 + extra * 9) * earlyScale * teWeight(weights, "pawnTempo") : 0;
  const initialLeap = teInitialPawnLeapProgress(piece, state);
  if (ply < 18 && initialLeap >= 2) {
    const centerScale = 1 + Math.max(0, 4.5 - Math.abs(piece.c - 5.5)) * 0.06;
    score += ((initialLeap - 1) * 32 + Math.max(0, initialLeap - 2) * 24) *
      earlyScale *
      centerScale *
      teWeight(weights, "openingPawnLeap");
  }

  const structurePhase = ply < 10 ? 0.62 : 1;
  const isolated = teIsIsolatedPawn(piece, state);
  const connected = teConnectedPawnCount(piece, state);
  const doubled = teDoubledPawnCount(piece, state);
  const blocked = tePawnForwardBlocked(piece, state);

  if (isolated) {
    score -= (10 + Math.max(0, progress) * 4 + (blocked ? 8 : 0)) *
      structurePhase *
      teWeight(weights, "isolatedPawnPenalty");
  }
  if (doubled > 0) {
    score -= (7 + doubled * 6 + Math.max(0, progress - 1) * 3) *
      structurePhase *
      teWeight(weights, "isolatedPawnPenalty");
  }
  if (connected > 0) {
    score += (7 + Math.max(0, progress) * 3 + Math.min(connected, 2) * 4) *
      structurePhase *
      teWeight(weights, "connectedPawnBonus");
  }
  const passed = tePassedPawnInfo(piece, state);
  if (passed.value > 0) {
    score += passed.value * structurePhase * teWeight(weights, "passedPawnValue");
  }
  return score;
}

function tePassedPawnInfo(piece, state) {
  if (!piece || piece.type !== "pawn") return { firstLayer: 0, secondLayer: 0, value: 0 };
  const enemy = opponent(piece.side);
  const sameFileEnemy = state.pieces.some((other) => other.side === enemy && other.type === "pawn" && other.c === piece.c);
  if (sameFileEnemy) return { firstLayer: 0, secondLayer: 0, value: 0 };

  const progress = Math.max(0, tePawnProgress(piece));
  let adjacentScarcity = 0;
  for (const dc of [-1, 1]) {
    const c = piece.c + dc;
    if (c < 1 || c > BOARD_SIZE) continue;
    const count = state.pieces.filter((other) => other.side === enemy && other.type === "pawn" && other.c === c).length;
    adjacentScarcity += count === 0 ? 1 : count === 1 ? 0.45 : 0;
  }
  const secondLayer = adjacentScarcity / 2;
  const firstLayer = 1;
  const advanceScale = 1 + Math.min(5, progress) * 0.13;
  const value = (18 * firstLayer + 18 * secondLayer + Math.max(0, progress - 2) * 5) * advanceScale;
  return { firstLayer, secondLayer, value };
}

function teIsIsolatedPawn(piece, state) {
  return teFriendlyPawnNeighbors(piece, state, 1).length === 0;
}

function teConnectedPawnCount(piece, state) {
  return teFriendlyPawnNeighbors(piece, state, 2)
    .filter((pawn) => Math.abs(tePawnProgress(pawn) - tePawnProgress(piece)) <= 2)
    .length;
}

function teFriendlyPawnNeighbors(piece, state, radius) {
  return state.pieces.filter((other) => (
    other.id !== piece.id &&
    other.side === piece.side &&
    other.type === "pawn" &&
    Math.abs(other.c - piece.c) <= radius &&
    hexDistance(piece, other) <= radius + 1
  ));
}

function teDoubledPawnCount(piece, state) {
  return state.pieces.filter((other) => (
    other.id !== piece.id &&
    other.side === piece.side &&
    other.type === "pawn" &&
    other.c === piece.c
  )).length;
}

function tePawnForwardBlocked(piece, state) {
  const target = { c: piece.c, r: piece.r + SIDES[piece.side].dir };
  if (target.r < 1 || target.r > BOARD_SIZE) return false;
  return Boolean(getPieceAt(state.pieces, target.c, target.r, piece.id));
}

function tePawnForwardCell(piece) {
  const target = { c: piece.c, r: piece.r + SIDES[piece.side].dir };
  return target.r >= 1 && target.r <= BOARD_SIZE ? target : null;
}

function tePawnMoveProgressBonus(piece, move, state, context = null) {
  const progress = tePawnMoveProgress(piece, move);
  if (progress <= 0) return 0;
  const ply = state.moveLog?.length ?? 0;
  const afterProgress = piece.side === "red" ? move.to.r - SIDES.red.pawnRow : SIDES.green.pawnRow - move.to.r;
  let bonus = Math.min(progress, 2) * 14 + Math.max(0, progress - 2) * 5;
  if (!piece.moved && !move.captureId && !move.enPassantCaptureId && move.to.c === piece.c && ply < 12 && progress >= 2) {
    const leap = progress - 1;
    const centerScale = 1 + Math.max(0, 4.5 - Math.abs(piece.c - 5.5)) * 0.08;
    bonus += (leap * 18 + Math.max(0, progress - 2) * 14) * centerScale * teWeight(context, "openingPawnLeap");
  }
  if (ply < 16 && afterProgress >= 3) bonus -= 18;
  if (ply < 12 && teAdvancedPawnCount(state, piece.side) >= teDevelopedMinorCount(state, piece.side) + 3) bonus -= 42;
  return bonus * teWeight(context, "pawnTempo");
}

function tePassedPawnPushBonus(piece, move, state, tables, context = null) {
  if (piece.type !== "pawn" || move.captureId || move.enPassantCaptureId || move.to.c !== piece.c) return 0;
  const info = tePassedPawnInfo(piece, state);
  if (info.value <= 0) return 0;
  const targetIdx = teIndex(move.to.c, move.to.r);
  const safe = tables.control[targetIdx] >= 0 && tables.weighted[targetIdx] >= -0.45;
  if (!safe) return 0;
  const progress = tePawnMoveProgress(piece, move);
  const distanceToPromotion = Math.abs((SIDES[piece.side].homeRow + SIDES[piece.side].dir * 9) - move.to.r);
  const urgency = Math.max(0.7, 1.35 - distanceToPromotion * 0.08);
  return info.value * (0.28 + Math.min(2, progress) * 0.10) * urgency * teWeight(context, "passedPawnValue");
}

function teDevelopmentScore(piece, state) {
  const ply = state.moveLog?.length ?? 0;
  if (ply > 24 || !["knight", "bishop", "advisor"].includes(piece.type)) return 0;
  const homeRow = SIDES[piece.side].homeRow;
  if (piece.r === homeRow) return 0;
  const center = teCenterWeight(piece.c, piece.r);
  return 22 + center * 18 + Math.min(12, tePseudoMovesForPiece(piece, state).length * 1.2);
}

function teDevelopmentMoveBonus(candidate, state, tables, context = null) {
  const { piece, move } = candidate;
  const ply = state.moveLog?.length ?? 0;
  if (ply > 22 || !["knight", "bishop", "advisor"].includes(piece.type)) return 0;
  const homeRow = SIDES[piece.side].homeRow;
  if (piece.r !== homeRow) return -teRepeatMinorMovePenalty(candidate, state) * teWeight(context, "developmentTempo");
  const targetIdx = teIndex(move.to.c, move.to.r);
  const safe = tables.control[targetIdx] >= -0.25;
  const center = teCenterWeight(move.to.c, move.to.r);
  const developed = teDevelopedMinorCount(state, piece.side);
  const scale = developed < 2 ? 1 : developed < 3 ? 0.45 : 0.15;
  return ((safe ? 42 : 16) + center * 20) * scale * teWeight(context, "developmentTempo");
}

function teCastlingMoveBonus(candidate, state, tables, context = null) {
  const side = candidate.piece.side;
  const developed = teDevelopedMinorCount(state, side);
  const targetIdx = teIndex(candidate.move.to.c, candidate.move.to.r);
  const safe = tables.control[targetIdx] >= -0.25;
  const readiness = developed >= 5 ? 1.35 : developed >= 4 ? 1.15 : developed >= 3 ? 0.85 : 0.35;
  return ((safe ? 150 : 80) * readiness + developed * 18) * teWeight(context, "castlingReadiness");
}

function teRepeatMinorMovePenalty(candidate, state) {
  const ply = state.moveLog?.length ?? 0;
  if (ply > 18 || !["knight", "bishop", "advisor"].includes(candidate.piece.type)) return 0;
  const recent = state.moveLog?.slice(-8) ?? [];
  const samePieceMoves = recent.filter((entry) =>
    entry.side === candidate.piece.side &&
    entry.piece === candidate.piece.type
  ).length;
  return samePieceMoves >= 2 ? 38 + samePieceMoves * 12 : 0;
}

function teDevelopedMinorCount(state, side) {
  const homeRow = SIDES[side].homeRow;
  return state.pieces.filter((piece) =>
    piece.side === side &&
    ["knight", "bishop", "advisor"].includes(piece.type) &&
    piece.r !== homeRow
  ).length;
}

function teAdvancedPawnCount(state, side) {
  return state.pieces.filter((piece) => piece.side === side && piece.type === "pawn" && tePawnProgress(piece) >= 2).length;
}

function teLowPieceControlWeight(pieceOrType) {
  const type = typeof pieceOrType === "string" ? pieceOrType : pieceOrType.type;
  const value = typeof pieceOrType === "string" ? (TE_BASE_PIECE_VALUES[type] ?? 0) : tePieceValue(pieceOrType);
  if (type === "king") return 0.6;
  return Math.max(0.7, 4 - Math.sqrt(value / 100));
}

function tePinControlProfile(piece, state) {
  if (piece.type === "king" || piece.type === "pawn") {
    return { weight: 1, fullControlSquares: null };
  }

  const threats = teLinePinThreatsForPiece(piece, state);
  const absoluteWeight = teIsAbsolutePinnedPiece(piece, state) ? 0.35 : 1;
  let weight = absoluteWeight;
  for (const threat of threats) {
    weight = Math.min(weight, threat.weight);
  }
  if (weight >= 0.995) return { weight: 1, fullControlSquares: null };

  return {
    weight,
    fullControlSquares: teFullControlSquaresForPinnedPiece(piece, state, threats)
  };
}

function teLinePinThreatsForPiece(piece, state) {
  const threats = [];
  const enemy = opponent(piece.side);
  for (const slider of state.pieces.filter((item) => item.side === enemy && teIsLinePiece(item))) {
    for (const dir of teLineDirectionsForPiece(slider)) {
      const line = teScanLine(slider, dir, state, 3);
      if (line.hits.length < 2 || teIsPawnBlockedColumnLine(dir, line.hits)) continue;
      const [front, back, third] = line.hits;
      if (front?.piece.id !== piece.id || back?.piece.side !== piece.side) continue;
      const backValue = back.piece.type === "king" ? TE_BASE_PIECE_VALUES.king : tePieceValue(back.piece);
      const layerScale = third?.piece.side === piece.side ? 0.72 : 1;
      const valueRatio = Math.min(1, backValue / Math.max(1, backValue + tePieceValue(piece)));
      const relativeWeight = back.piece.type === "king"
        ? 0.35
        : Math.max(0.38, Math.min(0.86, 1 - valueRatio * 0.72 * layerScale));
      threats.push({
        slider,
        dir,
        back: back.piece,
        weight: relativeWeight,
        layerScale
      });
    }
  }
  return threats;
}

function teFullControlSquaresForPinnedPiece(piece, state, threats) {
  const full = new Set();
  if (!threats.length) return full;
  for (const move of tePseudoMovesForPiece(piece, state)) {
    const occupant = getPieceAt(state.pieces, move.to.c, move.to.r, piece.id);
    if (occupant?.side === piece.side) continue;
    const keepsBackCovered = threats.some((threat) =>
      teMoveKeepsPinnedBackCovered(piece, move.to, threat, state)
    );
    if (keepsBackCovered) full.add(coordKey(move.to.c, move.to.r));
  }
  return full;
}

function teMoveKeepsPinnedBackCovered(piece, target, threat, state) {
  if (target.c === threat.slider.c && target.r === threat.slider.r) return true;
  const virtual = teVirtualStateAfterPseudoMove(state, piece, target);
  if (!virtual.pieces.some((item) => item.id === threat.slider.id)) return true;
  if (!virtual.pieces.some((item) => item.id === threat.back.id)) return true;
  const line = teScanLine(threat.slider, threat.dir, virtual, 3);
  const first = line.hits[0]?.piece ?? null;
  return !first || first.id !== threat.back.id;
}

function teCenterWeight(c, r) {
  const distance = Math.abs(c - 5.5) + Math.abs(r - 5.5);
  return Math.max(0.35, 1.22 - distance / 10);
}

function teIsInEnemyHalf(piece) {
  const [min, max] = SIDES[piece.side].enemyRows;
  return piece.r >= min && piece.r <= max;
}

function teSelectRepresentativeSquares(table, count) {
  return table
    .map((value, index) => ({ ...teCellFromIndex(index), value }))
    .filter(({ c, r, value }) => c && r && Math.abs(value) > 0.1)
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, count);
}

function teSummarizeTables(tables) {
  return {
    material: tables.summary.material,
    tableScore: Math.round(tables.summary.tableScore),
    hangingPenalty: Math.round(tables.summary.hangingPenalty),
    kingSafety: Math.round(tables.summary.kingSafety),
    mobility: Math.round(tables.summary.mobility),
    tacticalRisk: Math.round(tables.summary.tacticalRisk),
    lineTactics: Math.round(tables.summary.lineTactics),
    topTargets: tables.summary.targets.slice(0, 8),
    hanging: tables.summary.attackedPieces.slice(0, 8)
  };
}

function teStoreTransposition(context, key, entry) {
  if (context.tt.size > TE_MAX_TT_ENTRIES) {
    context.tt.delete(context.tt.keys().next().value);
  }
  context.tt.set(key, entry);
}

function teMoveSignature(candidate) {
  const move = candidate.move;
  return [
    candidate.piece.id,
    move.from.c,
    move.from.r,
    move.to.c,
    move.to.r,
    move.captureId ? "x" : "-",
    move.enPassantCaptureId ? "e" : "-",
    move.castle ? "c" : "-",
    move.special ? "s" : "-"
  ].join(":");
}

function teHistoryKey(candidate) {
  return `${candidate.piece.type}:${candidate.move.from.c},${candidate.move.from.r}:${candidate.move.to.c},${candidate.move.to.r}`;
}

function teStateKey(state) {
  const revision = getSearchStateRevision(state);
  const cached = teStateKeyCache.get(state);
  if (cached?.revision === revision) return cached.key;
  const key = teComputeStateKey(state);
  teStateKeyCache.set(state, { revision, key });
  return key;
}

function teComputeStateKey(state) {
  let low = 0x243f6a88;
  let high = 0x85a308d3;
  const toggle = (feature) => {
    const pair = teZobristFeature(feature);
    low = (low ^ pair.low) >>> 0;
    high = (high ^ pair.high) >>> 0;
  };

  toggle(`variant:${state.variant ?? VARIANTS.classic}`);
  toggle(`turn:${state.turn}`);
  for (const piece of state.pieces) {
    toggle([
      "piece",
      piece.id,
      piece.side,
      piece.type,
      piece.hidden ? 1 : 0,
      piece.hidden ? (piece.moveType ?? piece.type) : "-",
      piece.royalRole ?? "-",
      piece.c,
      piece.r,
      piece.moved ? 1 : 0,
      piece.generated ? 1 : 0
    ].join(":"));
  }
  if (state.enPassant) {
    toggle([
      "ep",
      state.enPassant.moverSide,
      state.enPassant.capturedId,
      state.enPassant.fromC,
      state.enPassant.fromR,
      state.enPassant.toC,
      state.enPassant.toR,
      state.enPassant.generated ? 1 : 0
    ].join(":"));
  }
  if (state.pendingPromotion) toggle(`promotion:${state.pendingPromotion.pieceId ?? "-"}`);
  if (state.darkReveal) {
    for (const side of ["red", "green"]) {
      toggle(`dark:${side}:${state.darkReveal?.royal?.[side]?.darkKingCaptured ? 1 : 0}`);
    }
  }
  const key = `${low.toString(16).padStart(8, "0")}${high.toString(16).padStart(8, "0")}`;
  return key;
}

function teZobristFeature(feature) {
  const cached = teZobristFeatures.get(feature);
  if (cached) return cached;
  let low = 0x811c9dc5;
  let high = 0x9e3779b9;
  for (let index = 0; index < feature.length; index += 1) {
    const code = feature.charCodeAt(index);
    low = Math.imul(low ^ code, 0x01000193) >>> 0;
    high = Math.imul(high ^ (code + index), 0x85ebca6b) >>> 0;
  }
  low = teAvalanche32(low);
  high = teAvalanche32(high ^ low);
  const pair = { low, high };
  teZobristFeatures.set(feature, pair);
  return pair;
}

function teAvalanche32(value) {
  let result = value >>> 0;
  result = Math.imul(result ^ (result >>> 16), 0x7feb352d);
  result = Math.imul(result ^ (result >>> 15), 0x846ca68b);
  return (result ^ (result >>> 16)) >>> 0;
}

function teTranspositionTable(options, weights) {
  const explicitNamespace = typeof options.transpositionNamespace === "string"
    ? options.transpositionNamespace
    : "";
  const namespace = explicitNamespace || (!options.moveBias ? `weights:${teWeightFingerprint(weights)}` : "");
  if (!namespace) return { namespace: "", table: new Map() };
  if (teSharedTranspositionTables.has(namespace)) {
    const table = teSharedTranspositionTables.get(namespace);
    teSharedTranspositionTables.delete(namespace);
    teSharedTranspositionTables.set(namespace, table);
    return { namespace, table };
  }
  while (teSharedTranspositionTables.size >= TE_SHARED_TT_NAMESPACES) {
    teSharedTranspositionTables.delete(teSharedTranspositionTables.keys().next().value);
  }
  const table = new Map();
  teSharedTranspositionTables.set(namespace, table);
  return { namespace, table };
}

function teWeightFingerprint(weights) {
  let hash = 0x811c9dc5;
  for (const key of Object.keys(weights).sort()) {
    const text = `${key}:${Number(weights[key]).toPrecision(8)};`;
    for (let index = 0; index < text.length; index += 1) {
      hash = Math.imul(hash ^ text.charCodeAt(index), 0x01000193) >>> 0;
    }
  }
  return hash.toString(16).padStart(8, "0");
}

function teZeroTable() {
  return Array(BOARD_SIZE * BOARD_SIZE).fill(0);
}

function teIndex(c, r) {
  return (r - 1) * BOARD_SIZE + (c - 1);
}

function teCellFromIndex(index) {
  return {
    c: (index % BOARD_SIZE) + 1,
    r: Math.floor(index / BOARD_SIZE) + 1
  };
}

function teClampInt(value, min, max) {
  const parsed = Number.parseInt(value, 10);
  if (!Number.isFinite(parsed)) return min;
  return Math.max(min, Math.min(max, parsed));
}

function teAssertSearchBudget(context) {
  context.nodes += 1;
  if (context.nodes > context.nodeBudget || Date.now() > context.deadline) {
    throw new TeSearchTimeout("table engine search stopped");
  }
}

export function makeTableEngineForInitialPosition(options = {}) {
  return chooseTableEngineMove(createInitialState(), options);
}

