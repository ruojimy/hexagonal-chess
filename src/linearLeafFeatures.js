import {
  BOARD_SIZE,
  effectivePieceType,
  getPseudoMoves,
  hexDistance,
  opponent
} from "./game.js?v=20260828-evolution-v24";

export const LINEAR_LEAF_FEATURE_NAMES = Object.freeze([
  "materialQueen",
  "materialRook",
  "materialBishop",
  "materialKnight",
  "materialAdvisor",
  "materialPawn",
  "centerKing",
  "centerQueen",
  "centerRook",
  "centerBishop",
  "centerKnight",
  "centerAdvisor",
  "centerPawn",
  "mobility",
  "captureTargets",
  "captureValue",
  "defendedPieces",
  "loosePieces",
  "pawnProgress",
  "connectedPawns",
  "isolatedPawns",
  "passedPawns",
  "kingShelter",
  "kingProximity",
  "kingAttackers",
  "development",
  "tempo",
  "hiddenMaterial",
  "darkRoyalAlive",
  "castlingRights",
  "enPassantTempo",
  "halfmoveMaterialPressure"
]);

export const LINEAR_LEAF_FEATURE_COUNT = LINEAR_LEAF_FEATURE_NAMES.length;

const LINEAR_LEAF_PIECE_ORDER = Object.freeze(["king", "queen", "rook", "bishop", "knight", "advisor", "pawn"]);
const LINEAR_LEAF_PIECE_VALUES = Object.freeze({
  king: 0,
  queen: 900,
  rook: 600,
  bishop: 300,
  knight: 300,
  advisor: 300,
  pawn: 100
});

export function extractLinearLeafFeatures(state, perspective = state.turn) {
  const enemy = opponent(perspective);
  const own = collectSideFeatures(state, perspective);
  const other = collectSideFeatures(state, enemy);
  const values = new Float32Array(LINEAR_LEAF_FEATURE_COUNT);
  let index = 0;

  for (const type of ["queen", "rook", "bishop", "knight", "advisor", "pawn"]) {
    values[index++] = own.counts[type] - other.counts[type];
  }
  for (const type of LINEAR_LEAF_PIECE_ORDER) values[index++] = own.center[type] - other.center[type];
  values[index++] = (own.mobility - other.mobility) / 16;
  values[index++] = (own.captureTargets - other.captureTargets) / 4;
  values[index++] = (own.captureValue - other.captureValue) / 900;
  values[index++] = (own.defendedPieces - other.defendedPieces) / 6;
  values[index++] = (own.loosePieces - other.loosePieces) / 6;
  values[index++] = (own.pawnProgress - other.pawnProgress) / 12;
  values[index++] = (own.connectedPawns - other.connectedPawns) / 4;
  values[index++] = (own.isolatedPawns - other.isolatedPawns) / 4;
  values[index++] = (own.passedPawns - other.passedPawns) / 3;
  values[index++] = (own.kingShelter - other.kingShelter) / 4;
  values[index++] = (own.kingProximity - other.kingProximity) / 6;
  values[index++] = (own.kingAttackers - other.kingAttackers) / 3;
  values[index++] = (own.development - other.development) / 6;
  values[index++] = state.turn === perspective ? 1 : -1;
  values[index++] = (own.hiddenMaterial - other.hiddenMaterial) / 1800;
  values[index++] = own.darkRoyalAlive - other.darkRoyalAlive;
  values[index++] = own.castlingRights - other.castlingRights;
  values[index++] = enPassantFeature(state, perspective);
  const materialDelta = own.material - other.material;
  values[index++] = (Math.min(60, Math.max(0, Number(state.halfmoveClock) || 0)) / 60) * materialDelta / 4900;

  return values;
}

export function linearLeafWeightVector(weights = {}) {
  const weight = (name, fallback = 1) => {
    const value = Number(weights?.[name]);
    return Number.isFinite(value) ? value : fallback;
  };
  return Float32Array.from([
    900,
    600,
    300,
    300,
    300,
    100,
    18 * weight("kingChasePressure"),
    30 * weight("valueMap", 0.055) / 0.055,
    24 * weight("valueMap", 0.055) / 0.055,
    20 * weight("developmentTempo"),
    22 * weight("developmentTempo"),
    18 * weight("developmentTempo"),
    12 * weight("pawnAdvanceValue"),
    36 * weight("control", 2.2) / 2.2,
    32 * weight("threat", 0.08) / 0.08,
    88 * weight("safeThreat", 0.18) / 0.18,
    30 * weight("defended", 0.04) / 0.04,
    -72 * weight("hanging", 0.28) / 0.28,
    64 * weight("pawnAdvanceValue"),
    34 * weight("connectedPawnBonus"),
    -38 * weight("isolatedPawnPenalty"),
    58 * weight("passedPawnValue"),
    42 * weight("kingShelter", 5) / 5,
    -20,
    -80 * weight("kingDanger", 20) / 20,
    50 * weight("developmentTempo"),
    10,
    38,
    900,
    32 * weight("castlingReadiness"),
    18,
    24 * weight("repetitionVariety")
  ]);
}

export function scoreLinearLeafCpu(features, weights) {
  if (features.length !== LINEAR_LEAF_FEATURE_COUNT || weights.length !== LINEAR_LEAF_FEATURE_COUNT) {
    throw new Error(`Linear leaf vector must contain ${LINEAR_LEAF_FEATURE_COUNT} values`);
  }
  let score = 0;
  for (let index = 0; index < LINEAR_LEAF_FEATURE_COUNT; index += 1) score += features[index] * weights[index];
  return score;
}

function collectSideFeatures(state, side) {
  const pieces = state.pieces.filter((piece) => piece.side === side);
  const enemies = state.pieces.filter((piece) => piece.side !== side);
  const counts = Object.fromEntries(LINEAR_LEAF_PIECE_ORDER.map((type) => [type, 0]));
  const center = Object.fromEntries(LINEAR_LEAF_PIECE_ORDER.map((type) => [type, 0]));
  const attackedOwnIds = new Set();
  const attackedEnemyIds = new Set();
  let mobility = 0;
  let captureValue = 0;
  let pawnProgress = 0;
  let hiddenMaterial = 0;
  let development = 0;
  let material = 0;

  for (const piece of pieces) {
    const type = effectivePieceType(piece);
    counts[type] = (counts[type] ?? 0) + 1;
    center[type] = (center[type] ?? 0) + centerScore(piece);
    material += LINEAR_LEAF_PIECE_VALUES[type] ?? 0;
    if (piece.hidden) hiddenMaterial += LINEAR_LEAF_PIECE_VALUES[type] ?? 0;
    if (["bishop", "knight", "advisor"].includes(type) && piece.moved) development += 1;
    if (type === "pawn") pawnProgress += pawnAdvance(piece);

    const moves = getPseudoMoves(piece, state, { attackOnly: false, ignoreId: piece.id });
    mobility += moves.length;
    for (const move of moves) {
      const victimId = move.captureId ?? move.enPassantCaptureId;
      if (!victimId) continue;
      const victim = enemies.find((candidate) => candidate.id === victimId);
      if (!victim) continue;
      attackedEnemyIds.add(victim.id);
      captureValue += LINEAR_LEAF_PIECE_VALUES[effectivePieceType(victim)] ?? 0;
    }

    for (const attack of getPseudoMoves(piece, state, { attackOnly: true, ignoreId: piece.id })) {
      const ally = pieces.find((candidate) => candidate.id !== piece.id && candidate.c === attack.to.c && candidate.r === attack.to.r);
      if (ally) attackedOwnIds.add(ally.id);
    }
    // Keep the visible movement type part of the feature contract. Hidden true
    // identities never alter mobility/capture geometry here.
    if (piece.hidden && type !== piece.type) development += 0;
  }

  const nonKingPieces = pieces.filter((piece) => effectivePieceType(piece) !== "king");
  const defendedPieces = nonKingPieces.filter((piece) => attackedOwnIds.has(piece.id)).length;
  const loosePieces = Math.max(0, nonKingPieces.length - defendedPieces);
  const pawns = pieces.filter((piece) => effectivePieceType(piece) === "pawn");
  const connectedPawns = pawns.filter((pawn) => pawns.some((other) =>
    other.id !== pawn.id && Math.abs(other.c - pawn.c) <= 1 && hexDistance(other, pawn) <= 2
  )).length;
  const isolatedPawns = pawns.filter((pawn) => !pawns.some((other) =>
    other.id !== pawn.id && Math.abs(other.c - pawn.c) <= 1
  )).length;
  const passedPawns = pawns.filter((pawn) => !enemies.some((enemyPiece) =>
    effectivePieceType(enemyPiece) === "pawn" &&
    Math.abs(enemyPiece.c - pawn.c) <= 1 &&
    (side === "red" ? enemyPiece.r > pawn.r : enemyPiece.r < pawn.r)
  )).length;
  const king = pieces.find((piece) => effectivePieceType(piece) === "king");
  const enemyKing = enemies.find((piece) => effectivePieceType(piece) === "king");
  const kingShelter = king ? pieces.filter((piece) => effectivePieceType(piece) === "pawn" && hexDistance(piece, king) <= 2).length : 0;
  const kingProximity = enemyKing ? pieces
    .filter((piece) => effectivePieceType(piece) !== "king")
    .reduce((sum, piece) => sum + Math.max(0, BOARD_SIZE - hexDistance(piece, enemyKing)), 0) / Math.max(1, pieces.length - 1) : 0;
  const kingAttackers = enemyKing ? pieces.filter((piece) =>
    getPseudoMoves(piece, state, { attackOnly: true, ignoreId: piece.id })
      .some((move) => move.to.c === enemyKing.c && move.to.r === enemyKing.r)
  ).length : 0;
  const darkRoyalAlive = state.variant === "dark-reveal"
    ? (state.darkReveal?.royal?.[side]?.darkKingCaptured ? 0 : 1)
    : 0;
  const unmovedKing = pieces.some((piece) => effectivePieceType(piece) === "king" && !piece.moved);
  const unmovedRooks = pieces.filter((piece) => effectivePieceType(piece) === "rook" && !piece.moved).length;

  return {
    counts,
    center,
    mobility,
    captureTargets: attackedEnemyIds.size,
    captureValue,
    defendedPieces,
    loosePieces,
    pawnProgress,
    connectedPawns,
    isolatedPawns,
    passedPawns,
    kingShelter,
    kingProximity,
    kingAttackers,
    development,
    hiddenMaterial,
    darkRoyalAlive,
    castlingRights: unmovedKing ? Math.min(2, unmovedRooks) : 0,
    material
  };
}

function centerScore(piece) {
  const centers = [
    { c: 5, r: 5 },
    { c: 6, r: 5 },
    { c: 5, r: 6 },
    { c: 6, r: 6 }
  ];
  const distance = Math.min(...centers.map((cell) => hexDistance(piece, cell)));
  return Math.max(0, 1 - distance / 8);
}

function pawnAdvance(piece) {
  return piece.side === "red" ? Math.max(0, piece.r - 2) : Math.max(0, 9 - piece.r);
}

function enPassantFeature(state, perspective) {
  if (!state.enPassant) return 0;
  const beneficiary = opponent(state.enPassant.moverSide);
  return beneficiary === perspective ? 1 : -1;
}
