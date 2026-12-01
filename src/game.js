export const BOARD_SIZE = 10;
export const NO_PROGRESS_PLIES = 120;
const noProgressMessage = `连续 ${NO_PROGRESS_PLIES} 个半回合未动兵或吃子，和棋`;

export function tileTone(c, r) {
  // Odd and even columns are offset by half a hex.
  return (BOARD_SIZE - r + (c % 2 ? 2 : 0)) % 3;
}

export const SIDES = {
  red: {
    name: "\u7ea2\u65b9",
    short: "\u7ea2",
    dir: 1,
    homeRow: 1,
    pawnRow: 2,
    enemyRows: [6, 10],
    color: "#df433f"
  },
  green: {
    name: "\u7eff\u65b9",
    short: "\u7eff",
    dir: -1,
    homeRow: 10,
    pawnRow: 9,
    enemyRows: [1, 5],
    color: "#55a947"
  }
};

export const PIECES = {
  king: "\u738b",
  queen: "\u540e",
  rook: "\u8f66",
  knight: "\u9a6c",
  bishop: "\u8c61",
  advisor: "\u58eb",
  pawn: "\u5175"
};

const BACK_RANK = [
  "rook",
  "advisor",
  "knight",
  "bishop",
  "queen",
  "king",
  "bishop",
  "knight",
  "advisor",
  "rook"
];

export const VARIANTS = {
  classic: "classic",
  darkReveal: "dark-reveal"
};

export function effectivePieceType(piece) {
  return piece?.hidden ? (piece.moveType ?? piece.type) : piece?.type;
}

export const ROOK_DIRS = [
  [0, 2],
  [1, 1],
  [1, -1],
  [0, -2],
  [-1, -1],
  [-1, 1]
];

export const BISHOP_DIRS = ROOK_DIRS.map((dir, index) => {
  const next = ROOK_DIRS[(index + 1) % ROOK_DIRS.length];
  return {
    vector: [dir[0] + next[0], dir[1] + next[1]],
    sideA: dir,
    sideB: next
  };
});

export const KNIGHT_VECTORS = uniqueVectors(
  ROOK_DIRS.flatMap((dir, index) => {
    const prev = ROOK_DIRS[(index + ROOK_DIRS.length - 1) % ROOK_DIRS.length];
    const next = ROOK_DIRS[(index + 1) % ROOK_DIRS.length];
    return [
      [dir[0] * 2 + prev[0], dir[1] * 2 + prev[1]],
      [dir[0] * 2 + next[0], dir[1] * 2 + next[1]]
    ];
  })
);

const pieceAtCache = new WeakMap();
const positionKeyCache = new WeakMap();
const advisorTargetCache = new Map();
const pseudoMoveCache = new WeakMap();
const baseLegalMoveCache = new WeakMap();
const squareAttackCache = new WeakMap();

export function createInitialState() {
  let id = 1;
  const pieces = [];

  for (const side of ["red", "green"]) {
    const homeRow = SIDES[side].homeRow;
    const pawnRow = SIDES[side].pawnRow;
    for (let c = 1; c <= BOARD_SIZE; c += 1) {
      pieces.push({
        id: `${side}-${BACK_RANK[c - 1]}-${id++}`,
        side,
        type: BACK_RANK[c - 1],
        c,
        r: homeRow,
        moved: false
      });
      pieces.push({
        id: `${side}-pawn-${id++}`,
        side,
        type: "pawn",
        c,
        r: pawnRow,
        moved: false,
        generated: false
      });
    }
  }

  const state = {
    pieces,
    variant: VARIANTS.classic,
    turn: "red",
    selectedId: null,
    moveLog: [],
    captured: [],
    enPassant: null,
    pendingPromotion: null,
    winner: null,
    halfmoveClock: 0,
    repetition: {},
    status: "红方先行"
  };
  recordPosition(state);
  return state;
}

export function createDarkRevealState(options = {}) {
  const random = typeof options.random === "function" ? options.random : Math.random;
  let id = 1;
  const pieces = [];

  for (const side of ["red", "green"]) {
    const homeRow = SIDES[side].homeRow;
    const pawnRow = SIDES[side].pawnRow;
    const realTypes = shuffleTypes([...BACK_RANK, ...Array(BOARD_SIZE).fill("pawn")], random);
    let realIndex = 0;

    for (let c = 1; c <= BOARD_SIZE; c += 1) {
      const backMoveType = BACK_RANK[c - 1];
      pieces.push({
        id: `${side}-dark-${id++}`,
        side,
        type: realTypes[realIndex++],
        moveType: backMoveType,
        royalRole: backMoveType === "king" ? "darkKing" : null,
        hidden: true,
        c,
        r: homeRow,
        moved: false,
        generated: false
      });
      pieces.push({
        id: `${side}-dark-${id++}`,
        side,
        type: realTypes[realIndex++],
        moveType: "pawn",
        hidden: true,
        c,
        r: pawnRow,
        moved: false,
        generated: false
      });
    }
  }

  const state = {
    pieces,
    variant: VARIANTS.darkReveal,
    darkReveal: createDarkRevealMeta(),
    turn: "red",
    selectedId: null,
    moveLog: [],
    captured: [],
    enPassant: null,
    pendingPromotion: null,
    winner: null,
    halfmoveClock: 0,
    repetition: {},
    status: "\u63ed\u68cb\u6a21\u5f0f\uff1a\u7ea2\u65b9\u5148\u884c"
  };
  recordPosition(state);
  return state;
}

export function createStateFromPieces(pieces, turn = "red", status = null) {
  const state = {
    pieces: pieces.map((piece) => ({ ...piece })),
    variant: pieces.some((piece) => piece.hidden || piece.moveType) ? VARIANTS.darkReveal : VARIANTS.classic,
    darkReveal: pieces.some((piece) => piece.hidden || piece.moveType) ? createDarkRevealMeta() : null,
    turn,
    selectedId: null,
    moveLog: [],
    captured: [],
    enPassant: null,
    pendingPromotion: null,
    winner: null,
    halfmoveClock: 0,
    repetition: {},
    status: status ?? `${SIDES[turn].name}行棋`
  };
  recordPosition(state);
  return state;
}

export function cloneState(state) {
  return {
    ...state,
    pieces: state.pieces.map((piece) => ({ ...piece })),
    moveLog: state.moveLog.map((move) => ({ ...move })),
    captured: state.captured.map((piece) => ({ ...piece })),
    enPassant: state.enPassant ? { ...state.enPassant } : null,
    pendingPromotion: state.pendingPromotion ? { ...state.pendingPromotion } : null,
    halfmoveClock: state.halfmoveClock ?? 0,
    repetition: state.repetition ? { ...state.repetition } : {},
    darkReveal: state.darkReveal ? cloneDarkRevealMeta(state.darkReveal) : null
  };
}

function cloneSearchState(state) {
  const moveLog = state.moveLog.slice();
  if (moveLog.length) moveLog[moveLog.length - 1] = { ...moveLog[moveLog.length - 1] };
  return {
    ...state,
    pieces: state.pieces.map((piece) => ({ ...piece })),
    moveLog,
    captured: state.captured.slice(),
    enPassant: state.enPassant ? { ...state.enPassant } : null,
    pendingPromotion: state.pendingPromotion ? { ...state.pendingPromotion } : null,
    halfmoveClock: state.halfmoveClock ?? 0,
    repetition: state.repetition ?? {},
    darkReveal: state.darkReveal ? cloneDarkRevealMeta(state.darkReveal) : null
  };
}

export function coordKey(c, r) {
  return `${c},${r}`;
}

export function inside(c, r) {
  return c >= 1 && c <= BOARD_SIZE && r >= 1 && r <= BOARD_SIZE;
}

export function toDoubled(c, r) {
  return { q: c, v: 2 * r + (c % 2 === 0 ? 1 : 0) };
}

export function fromDoubled(q, v) {
  if (q < 1 || q > BOARD_SIZE) return null;
  const offset = q % 2 === 0 ? 1 : 0;
  const raw = v - offset;
  if (raw % 2 !== 0) return null;
  const r = raw / 2;
  if (!inside(q, r)) return null;
  return { c: q, r };
}

export function addVector(cell, vector, scale = 1) {
  const d = toDoubled(cell.c, cell.r);
  return fromDoubled(d.q + vector[0] * scale, d.v + vector[1] * scale);
}

export function neighbors(cell) {
  return ROOK_DIRS.map((dir) => addVector(cell, dir)).filter(Boolean);
}

export function hexDistance(a, b) {
  const ad = toDoubled(a.c, a.r);
  const bd = toDoubled(b.c, b.r);
  const dq = Math.abs(ad.q - bd.q);
  const dv = Math.abs(ad.v - bd.v);
  return dq + Math.max(0, (dv - dq) / 2);
}

export function getPieceAt(pieces, c, r, ignoreId = null) {
  const searchLayout = pieces?.__searchLayout;
  if (searchLayout) {
    const slot = searchLayout.occupancy[r * (BOARD_SIZE + 1) + c];
    const piece = slot >= 0 ? searchLayout.slots[slot] ?? null : null;
    return piece?.id === ignoreId ? null : piece;
  }
  let byCell = pieceAtCache.get(pieces);
  if (!byCell) {
    byCell = Array((BOARD_SIZE + 1) * (BOARD_SIZE + 1)).fill(null);
    for (const piece of pieces) byCell[piece.r * (BOARD_SIZE + 1) + piece.c] = piece;
    pieceAtCache.set(pieces, byCell);
  }
  const piece = byCell[r * (BOARD_SIZE + 1) + c] ?? null;
  return piece?.id === ignoreId ? null : piece;
}

export function getPieceById(pieces, id) {
  const searchLayout = pieces?.__searchLayout;
  if (searchLayout) return searchLayout.byId.get(id) ?? null;
  return pieces.find((piece) => piece.id === id) ?? null;
}

export function opponent(side) {
  return side === "red" ? "green" : "red";
}

export function isEnemyHalf(piece) {
  const [min, max] = SIDES[piece.side].enemyRows;
  return piece.r >= min && piece.r <= max;
}

export function getForwardCell(piece, steps = 1) {
  const side = SIDES[piece.side];
  const target = { c: piece.c, r: piece.r + side.dir * steps };
  return inside(target.c, target.r) ? target : null;
}

export function getBasicPawnAttackCells(pieceLike) {
  return getPawnAttackCellsFrom(pieceLike);
}

export function getEnhancedPawnAttackCells(piece) {
  const forward = getForwardCell(piece);
  if (!forward) return [];
  return getPawnAttackCellsFrom({ ...piece, c: forward.c, r: forward.r });
}

function getPawnAttackPatterns(piece) {
  const patterns = getBasicPawnAttackCells(piece).map((target) => ({ target, mode: "basic" }));
  if (isEnemyHalf(piece)) {
    patterns.push(...getEnhancedPawnAttackCells(piece).map((target) => ({ target, mode: "enhanced" })));
  }
  return uniquePawnAttackPatterns(patterns);
}

function getPawnAttackCellsFrom(pieceLike) {
  const targetRow =
    pieceLike.side === "red"
      ? pieceLike.r + (pieceLike.c % 2 === 0 ? 1 : 0)
      : pieceLike.r - (pieceLike.c % 2 === 1 ? 1 : 0);
  return [
    { c: pieceLike.c - 1, r: targetRow },
    { c: pieceLike.c + 1, r: targetRow }
  ].filter((cell) => inside(cell.c, cell.r));
}

export function getPseudoMoves(piece, state, options = {}) {
  const attackOnly = options.attackOnly ?? false;
  const ignoreId = options.ignoreId ?? null;
  const pieces = state.pieces;
  const pieceType = effectivePieceType(piece);
  const cacheKey = `${piece.id ?? "virtual"}|${piece.side}|${pieceType}|${piece.c},${piece.r}|${attackOnly ? 1 : 0}|${ignoreId ?? "-"}`;
  const cache = weakStateMap(pseudoMoveCache, state);
  if (cache.has(cacheKey)) return cache.get(cacheKey);

  let moves;
  switch (pieceType) {
    case "rook":
      moves = lineMoves(piece, pieces, ROOK_DIRS.map((vector) => ({ vector })), "rook", attackOnly, ignoreId);
      break;
    case "bishop":
      moves = [
        ...lineMoves(piece, pieces, BISHOP_DIRS, "bishop", attackOnly, ignoreId),
        ...bishopColorShiftMoves(piece, pieces, attackOnly, ignoreId)
      ];
      break;
    case "queen":
      moves = [
        ...lineMoves(piece, pieces, ROOK_DIRS.map((vector) => ({ vector })), "rook", attackOnly, ignoreId),
        ...lineMoves(piece, pieces, BISHOP_DIRS, "bishop", attackOnly, ignoreId)
      ];
      break;
    case "knight":
      moves = jumpMoves(piece, pieces, KNIGHT_VECTORS, attackOnly, ignoreId);
      break;
    case "advisor":
      moves = advisorMoves(piece, pieces, attackOnly, ignoreId);
      break;
    case "king":
      moves = kingAttackCells(piece, pieces, attackOnly, ignoreId);
      break;
    case "pawn":
      moves = pawnMoves(piece, state, attackOnly, ignoreId);
      break;
    default:
      moves = [];
  }
  cache.set(cacheKey, moves);
  return moves;
}

export function getLegalMoves(piece, state, options = {}) {
  if (!piece || piece.side !== state.turn || state.pendingPromotion || state.winner) return [];
  const allowEmergencyKingMove = options.allowEmergencyKingMove ?? true;
  const legal = getBaseLegalMoves(piece, state);
  if (state.variant === VARIANTS.darkReveal) return legal;
  if (
    allowEmergencyKingMove &&
    piece.type === "king" &&
    legal.length === 0 &&
    !hasAnyBaseLegalMove(piece.side, state) &&
    !isKingInCheck(piece.side, state)
  ) {
    return prioritizeSameTargetMoves(getEmergencyKingDiagonalMoves(piece, state));
  }
  return legal;
}

function getBaseLegalMoves(piece, state) {
  const cacheKey = `${piece.id}|${piece.side}|${effectivePieceType(piece)}|${piece.c},${piece.r}`;
  const cache = weakStateMap(baseLegalMoveCache, state);
  if (cache.has(cacheKey)) return cache.get(cacheKey);
  const pieceType = effectivePieceType(piece);
  let pseudo = getPseudoMoves(piece, state, { attackOnly: false, ignoreId: piece.id });
  if (pieceType === "king") {
    pseudo = pseudo.filter((move) => hexDistance(piece, move.to) !== 2 || kingDiagonalAllowed(piece, move.to, state));
  }
  const withCastles = pieceType === "king" ? [...pseudo, ...castleMoves(piece, state)] : pseudo;
  if (state.variant === VARIANTS.darkReveal) {
    if (pieceType !== "king") {
      const result = prioritizeSameTargetMoves(withCastles);
      cache.set(cacheKey, result);
      return result;
    }
    const result = prioritizeSameTargetMoves(withCastles.filter((move) => {
      const next = applyMoveToState(state, piece, move, { dryRun: true, skipStatus: true });
      return isEffectiveKingMoveSafe(piece, move, next);
    }));
    cache.set(cacheKey, result);
    return result;
  }
  const legal = withCastles.filter((move) => {
    const next = applyMoveToState(state, piece, move, { dryRun: true, skipStatus: true });
    return !isKingInCheck(piece.side, next) && isEffectiveKingMoveSafe(piece, move, next);
  });
  const result = prioritizeSameTargetMoves(legal);
  cache.set(cacheKey, result);
  return result;
}

function isEffectiveKingMoveSafe(piece, move, next) {
  if (effectivePieceType(piece) !== "king") return true;
  const moved = getPieceById(next.pieces, piece.id);
  if (!moved) return true;
  return !isSquareAttacked(moved.c, moved.r, opponent(piece.side), next, {
    ignoreId: moved.id
  });
}

export function isKingInCheck(side, state, ignoreMovingKingId = null) {
  if (state.variant === VARIANTS.darkReveal) return false;
  const king = state.pieces.find((piece) => piece.side === side && piece.type === "king");
  if (!king) return true;
  return isSquareAttacked(king.c, king.r, opponent(side), state, {
    ignoreId: ignoreMovingKingId
  });
}

export function hasAnyBaseLegalMove(side, state) {
  if (state.pendingPromotion || state.winner) return false;
  const turnState = { ...state, turn: side };
  return turnState.pieces.some((piece) => piece.side === side && getBaseLegalMoves(piece, turnState).length > 0);
}

export function hasAnyEmergencyKingMove(side, state) {
  if (state.variant === VARIANTS.darkReveal) return false;
  if (state.pendingPromotion || state.winner || hasAnyBaseLegalMove(side, state)) return false;
  // Emergency king diagonal moves are a stalemate-relief rule only. A checked
  // king must answer check with ordinary legal moves; if it cannot, it is mate.
  if (isKingInCheck(side, state)) return false;
  const turnState = { ...state, turn: side };
  const king = turnState.pieces.find((piece) => piece.side === side && piece.type === "king");
  return Boolean(king && getEmergencyKingDiagonalMoves(king, turnState).length > 0);
}

export function hasAnyLegalMove(side, state) {
  return hasAnyBaseLegalMove(side, state) || hasAnyEmergencyKingMove(side, state);
}

export function isSquareAttacked(c, r, bySide, state, options = {}) {
  const ignoreId = options.ignoreId ?? null;
  const cacheKey = `${bySide}|${c},${r}|${ignoreId ?? "-"}`;
  const cache = weakStateMap(squareAttackCache, state);
  if (cache.has(cacheKey)) return cache.get(cacheKey);
  const attacked = state.pieces.some((piece) => {
    if (piece.side !== bySide) return false;
    const attacks = getPseudoMoves(piece, state, {
      attackOnly: true,
      ignoreId
    });
    return attacks.some((move) => move.to.c === c && move.to.r === r);
  });
  cache.set(cacheKey, attacked);
  return attacked;
}

function weakStateMap(cache, state) {
  let values = cache.get(state);
  if (!values) {
    values = new Map();
    cache.set(state, values);
  }
  return values;
}

export function invalidateGameStateCaches(state) {
  if (!state || typeof state !== "object") return;
  if (Array.isArray(state.pieces)) pieceAtCache.delete(state.pieces);
  positionKeyCache.delete(state);
  pseudoMoveCache.delete(state);
  baseLegalMoveCache.delete(state);
  squareAttackCache.delete(state);
}

export function getSearchStateRevision(state) {
  return Number(state?.__searchRevision) || 0;
}

export function applyMoveToState(state, piece, move, options = {}) {
  const searchMode = Boolean(options.search);
  const next = searchMode || options.dryRun || options.skipStatus ? cloneSearchState(state) : cloneState(state);
  const moving = getPieceById(next.pieces, piece.id);
  if (!moving) return next;

  const capturedIds = [];
  const movingEffectiveType = effectivePieceType(moving);
  const isPawnMove = movingEffectiveType === "pawn";
  const wasGeneratedPawn = movingEffectiveType === "pawn" && moving.generated;
  const wasHidden = Boolean(moving.hidden);
  if (move.castle) {
    const rook = getPieceById(next.pieces, move.rookId);
    moving.c = move.to.c;
    moving.r = move.to.r;
    moving.moved = true;
    revealMovedDarkPiece(next, moving);
    if (rook) {
      rook.c = move.rookTo.c;
      rook.r = move.rookTo.r;
      rook.moved = true;
      revealMovedDarkPiece(next, rook);
    }
  } else {
    if (move.captureId) capturedIds.push(move.captureId);
    if (move.enPassantCaptureId) capturedIds.push(move.enPassantCaptureId);
    const uniqueCapturedIds = [...new Set(capturedIds)];
    for (const id of uniqueCapturedIds) {
      const victim = getPieceById(next.pieces, id);
      if (victim) {
        markDarkRevealRoyalCaptured(next, victim);
        next.captured.push({
          ...victim,
          hiddenAtCapture: Boolean(victim.hidden),
          capturedBy: moving.side,
          capturedOn: next.moveLog.length + 1
        });
      }
    }
    next.pieces = next.pieces.filter((candidate) => !uniqueCapturedIds.includes(candidate.id));
    moving.c = move.to.c;
    moving.r = move.to.r;
    moving.moved = true;
    moving.generated = false;
    revealMovedDarkPiece(next, moving, wasHidden);
  }

  next.selectedId = null;
  next.enPassant = null;

  if (!options.dryRun) {
    next.halfmoveClock = isPawnMove || capturedIds.length > 0 ? 0 : (state.halfmoveClock ?? 0) + 1;
  }

  if (!move.castle && moving.type === "pawn" && canCreateEnPassantRight(move)) {
    const rowDelta = Math.abs(move.from.r - move.to.r);
    if (rowDelta >= 2) {
      next.enPassant = {
        moverSide: moving.side,
        capturedId: moving.id,
        fromC: move.from.c,
        fromR: move.from.r,
        toC: move.to.c,
        toR: move.to.r,
        generated: wasGeneratedPawn
      };
    }
  }

  if (!options.dryRun) {
    const logEntry = makeMoveLogEntry(piece, move, state);
    next.moveLog.push(logEntry);
  }

  if (!options.dryRun && moving.type === "pawn" && moving.r === SIDES[moving.side].homeRow + SIDES[moving.side].dir * 9) {
    next.pendingPromotion = {
      pieceId: moving.id,
      side: moving.side,
      via: move.special ?? null,
      capturedIds: [...new Set(capturedIds)]
    };
    next.status = move.enPassantCaptureId
      ? `${SIDES[moving.side].name}吃过路兵并到达底线，请选择升变`
      : `${SIDES[moving.side].name}兵到达底线，请选择升变`;
    return next;
  }

  if (!options.dryRun) {
    next.turn = opponent(state.turn);
    if (searchMode || options.skipStatus) {
      recordPosition(next);
      updateSearchOutcome(next);
    } else {
      recordPosition(next);
      updateStatus(next);
    }
  }

  return next;
}

export function promotePawn(state, choice, options = {}) {
  const searchMode = Boolean(options.search);
  const next = searchMode ? cloneSearchState(state) : cloneState(state);
  if (!next.pendingPromotion) return next;
  const piece = getPieceById(next.pieces, next.pendingPromotion.pieceId);
  if (!piece) return next;
  const moverSide = next.pendingPromotion.side;
  const promotion = typeof choice === "string" ? { side: moverSide, type: choice } : choice;
  piece.side = promotion.side;
  piece.type = promotion.type;
  piece.hidden = false;
  piece.moveType = null;
  piece.moved = promotion.type === "pawn" ? false : true;
  piece.generated = promotion.type === "pawn";
  next.enPassant = null;
  const lastMove = next.moveLog[next.moveLog.length - 1];
  if (lastMove) {
    lastMove.text += `，升变为${SIDES[promotion.side].short}${PIECES[promotion.type]}`;
  }
  next.pendingPromotion = null;
  next.turn = opponent(moverSide);
  if (searchMode || options.skipStatus) {
    recordPosition(next);
    updateSearchOutcome(next);
  } else {
    recordPosition(next);
    updateStatus(next);
  }
  return next;
}

// Search-only reversible move path. It deliberately mutates one private search
// state and restores it in a finally block at the caller. The public game/UI
// path remains immutable through applyMoveToState/promotePawn.
export function makeSearchMoveInPlace(state, piece, move, options = {}) {
  const searchLayout = ensureSearchPieceLayout(state?.pieces ?? []);
  const moving = getPieceById(state?.pieces ?? [], piece?.id);
  if (!moving || !move?.to) return null;

  const undo = {
    state,
    selectedId: state.selectedId,
    enPassant: state.enPassant,
    pendingPromotion: state.pendingPromotion,
    winner: state.winner,
    halfmoveClock: state.halfmoveClock,
    status: state.status,
    turn: state.turn,
    repetition: state.repetition,
    darkReveal: state.darkReveal ? cloneDarkRevealMeta(state.darkReveal) : null,
    capturedLength: state.captured?.length ?? 0,
    moveLogLength: state.moveLog?.length ?? 0,
    pieceSnapshots: [],
    removedPieces: [],
    repetitionRecord: null,
    gameCaches: captureGameStateCaches(state),
    searchLayout,
    layoutChanges: [],
    layoutChangedCells: new Set()
  };
  const setLayoutCell = (c, r, slot) => {
    const index = r * (BOARD_SIZE + 1) + c;
    if (!undo.layoutChangedCells.has(index)) {
      undo.layoutChangedCells.add(index);
      undo.layoutChanges.push({ index, previous: searchLayout.occupancy[index] });
    }
    searchLayout.occupancy[index] = slot;
  };
  const movingSlot = searchLayout.slotById.get(moving.id);
  const rememberedIds = new Set();
  const rememberPiece = (target) => {
    if (!target || rememberedIds.has(target.id)) return;
    rememberedIds.add(target.id);
    undo.pieceSnapshots.push({ piece: target, snapshot: { ...target } });
  };
  rememberPiece(moving);

  const capturedIds = [];
  const movingEffectiveType = effectivePieceType(moving);
  const isPawnMove = movingEffectiveType === "pawn";
  const wasGeneratedPawn = isPawnMove && moving.generated;
  const wasHidden = Boolean(moving.hidden);
  const logEntry = makeMoveLogEntry(piece, move, state);

  if (move.castle) {
    const rook = getPieceById(state.pieces, move.rookId);
    rememberPiece(rook);
    setLayoutCell(moving.c, moving.r, -1);
    if (rook) setLayoutCell(rook.c, rook.r, -1);
    moving.c = move.to.c;
    moving.r = move.to.r;
    moving.moved = true;
    revealMovedDarkPiece(state, moving);
    setLayoutCell(moving.c, moving.r, movingSlot);
    if (rook) {
      const rookSlot = searchLayout.slotById.get(rook.id);
      rook.c = move.rookTo.c;
      rook.r = move.rookTo.r;
      rook.moved = true;
      revealMovedDarkPiece(state, rook);
      setLayoutCell(rook.c, rook.r, rookSlot);
    }
  } else {
    if (move.captureId) capturedIds.push(move.captureId);
    if (move.enPassantCaptureId) capturedIds.push(move.enPassantCaptureId);
    const uniqueCapturedIds = [...new Set(capturedIds)];
    for (const id of uniqueCapturedIds) {
      const index = state.pieces.findIndex((candidate) => candidate.id === id);
      if (index < 0) continue;
      const victim = state.pieces[index];
      markDarkRevealRoyalCaptured(state, victim);
      state.captured.push({
        ...victim,
        hiddenAtCapture: Boolean(victim.hidden),
        capturedBy: moving.side,
        capturedOn: state.moveLog.length + 1
      });
      undo.removedPieces.push({ piece: victim, index });
      setLayoutCell(victim.c, victim.r, -1);
      searchLayout.byId.delete(victim.id);
    }
    for (const removed of undo.removedPieces.slice().sort((a, b) => b.index - a.index)) {
      state.pieces.splice(removed.index, 1);
    }
    setLayoutCell(moving.c, moving.r, -1);
    moving.c = move.to.c;
    moving.r = move.to.r;
    moving.moved = true;
    moving.generated = false;
    revealMovedDarkPiece(state, moving, wasHidden);
    setLayoutCell(moving.c, moving.r, movingSlot);
  }

  state.selectedId = null;
  state.enPassant = null;
  state.halfmoveClock = isPawnMove || capturedIds.length > 0 ? 0 : (undo.halfmoveClock ?? 0) + 1;

  if (!move.castle && moving.type === "pawn" && canCreateEnPassantRight(move)) {
    const rowDelta = Math.abs(move.from.r - move.to.r);
    if (rowDelta >= 2) {
      state.enPassant = {
        moverSide: moving.side,
        capturedId: moving.id,
        fromC: move.from.c,
        fromR: move.from.r,
        toC: move.to.c,
        toR: move.to.r,
        generated: wasGeneratedPawn
      };
    }
  }

  state.moveLog.push(logEntry);
  invalidateGameStateCaches(state);
  const promotionRow = SIDES[moving.side].homeRow + SIDES[moving.side].dir * 9;
  if (moving.type === "pawn" && moving.r === promotionRow) {
    state.pendingPromotion = {
      pieceId: moving.id,
      side: moving.side,
      via: move.special ?? null,
      capturedIds: [...new Set(capturedIds)]
    };
    state.status = move.enPassantCaptureId
      ? `${SIDES[moving.side].name}吃过路兵并到达底线，请选择升变`
      : `${SIDES[moving.side].name}兵到达底线，请选择升变`;
    if (options.autoPromote !== false) {
      const promotion = typeof options.autoPromote === "object"
        ? options.autoPromote
        : { side: moving.side, type: typeof options.autoPromote === "string" ? options.autoPromote : "queen" };
      moving.side = promotion.side ?? moving.side;
      moving.type = promotion.type ?? "queen";
      moving.hidden = false;
      moving.moveType = null;
      moving.moved = moving.type === "pawn" ? false : true;
      moving.generated = moving.type === "pawn";
      state.enPassant = null;
      logEntry.text += `，升变为${SIDES[moving.side].short}${PIECES[moving.type]}`;
      state.pendingPromotion = null;
      state.turn = opponent(undo.turn);
      undo.repetitionRecord = recordPositionInPlace(state);
      updateSearchOutcome(state);
    }
  } else {
    state.turn = opponent(undo.turn);
    undo.repetitionRecord = recordPositionInPlace(state);
    updateSearchOutcome(state);
  }

  bumpSearchStateRevision(state);
  return undo;
}

export function unmakeSearchMoveInPlace(state, undo) {
  if (!undo || undo.state !== state) {
    throw new Error("Search undo record does not belong to this state");
  }

  if (undo.repetitionRecord && state.repetition) {
    const { key, previous } = undo.repetitionRecord;
    if (previous > 0) state.repetition[key] = previous;
    else delete state.repetition[key];
  }

  for (const entry of undo.pieceSnapshots) restoreObject(entry.piece, entry.snapshot);
  for (const removed of undo.removedPieces.slice().sort((a, b) => a.index - b.index)) {
    state.pieces.splice(removed.index, 0, removed.piece);
  }
  if (Array.isArray(state.captured)) state.captured.length = undo.capturedLength;
  if (Array.isArray(state.moveLog)) state.moveLog.length = undo.moveLogLength;

  state.selectedId = undo.selectedId;
  state.enPassant = undo.enPassant;
  state.pendingPromotion = undo.pendingPromotion;
  state.winner = undo.winner;
  state.halfmoveClock = undo.halfmoveClock;
  state.status = undo.status;
  state.turn = undo.turn;
  state.repetition = undo.repetition;
  state.darkReveal = undo.darkReveal;

  for (const removed of undo.removedPieces) undo.searchLayout.byId.set(removed.piece.id, removed.piece);
  for (const change of undo.layoutChanges) undo.searchLayout.occupancy[change.index] = change.previous;

  bumpSearchStateRevision(state);
  invalidateGameStateCaches(state);
  restoreGameStateCaches(state, undo.gameCaches);
}

function restoreObject(target, snapshot) {
  for (const key of Object.keys(target)) {
    if (!(key in snapshot)) delete target[key];
  }
  Object.assign(target, snapshot);
}

function bumpSearchStateRevision(state) {
  const next = getSearchStateRevision(state) + 1;
  if (Object.prototype.hasOwnProperty.call(state, "__searchRevision")) {
    state.__searchRevision = next;
    return;
  }
  Object.defineProperty(state, "__searchRevision", {
    value: next,
    writable: true,
    configurable: true,
    enumerable: false
  });
}

function captureGameStateCaches(state) {
  return {
    pieceAt: pieceAtCache.get(state.pieces),
    positionKey: positionKeyCache.get(state),
    pseudoMoves: pseudoMoveCache.get(state),
    baseLegalMoves: baseLegalMoveCache.get(state),
    squareAttacks: squareAttackCache.get(state)
  };
}

function restoreGameStateCaches(state, snapshot) {
  if (!snapshot) return;
  if (snapshot.pieceAt) pieceAtCache.set(state.pieces, snapshot.pieceAt);
  if (snapshot.positionKey) positionKeyCache.set(state, snapshot.positionKey);
  if (snapshot.pseudoMoves) pseudoMoveCache.set(state, snapshot.pseudoMoves);
  if (snapshot.baseLegalMoves) baseLegalMoveCache.set(state, snapshot.baseLegalMoves);
  if (snapshot.squareAttacks) squareAttackCache.set(state, snapshot.squareAttacks);
}

function ensureSearchPieceLayout(pieces) {
  if (pieces.__searchLayout) return pieces.__searchLayout;
  const occupancy = new Int16Array((BOARD_SIZE + 1) * (BOARD_SIZE + 1));
  occupancy.fill(-1);
  const slots = [];
  const slotById = new Map();
  const byId = new Map();
  for (const piece of pieces) {
    const slot = slots.length;
    slots.push(piece);
    slotById.set(piece.id, slot);
    byId.set(piece.id, piece);
    occupancy[piece.r * (BOARD_SIZE + 1) + piece.c] = slot;
  }
  const layout = { occupancy, slots, slotById, byId };
  Object.defineProperty(pieces, "__searchLayout", {
    value: layout,
    writable: false,
    configurable: true,
    enumerable: false
  });
  return layout;
}

function updateSearchOutcome(state) {
  state.winner = null;
  if (state.variant === VARIANTS.darkReveal) {
    state.winner = darkRevealWinner(state) ?? (state.halfmoveClock >= NO_PROGRESS_PLIES ? "draw" : null);
    return;
  }
  const redKing = state.pieces.some((piece) => piece.side === "red" && piece.type === "king");
  const greenKing = state.pieces.some((piece) => piece.side === "green" && piece.type === "king");
  if (!redKing || !greenKing) {
    state.winner = redKing ? "red" : greenKing ? "green" : "draw";
  } else if (state.halfmoveClock >= NO_PROGRESS_PLIES) {
    // A mating move on the last quiet ply still wins.
    updateStatus(state);
  } else if (isBareKingsDraw(state) || isThreefoldRepetition(state)) {
    state.winner = "draw";
  }
}

export function updateStatus(state) {
  if (state.variant === VARIANTS.darkReveal) {
    const darkWinner = darkRevealWinner(state);
    if (darkWinner) {
      state.winner = darkWinner;
      state.status = `${SIDES[darkWinner].name}\u80dc\u5229\uff1a\u5bf9\u65b9\u660e\u738b\u4e0e\u6697\u738b\u5747\u5df2\u635f\u5931`;
      return;
    }
    if (!hasAnyBaseLegalMove(state.turn, state)) {
      state.winner = "draw";
      state.status = "\u63ed\u68cb\u6a21\u5f0f\uff1a\u65e0\u5408\u6cd5\u8d70\u6cd5\uff0c\u548c\u68cb";
      return;
    }
    if (state.halfmoveClock >= NO_PROGRESS_PLIES) {
      state.winner = "draw";
      state.status = noProgressMessage;
      return;
    }
    state.status = `${SIDES[state.turn].name}\u884c\u68cb`;
    return;
  }

  if (isBareKingsDraw(state)) {
    state.winner = "draw";
    state.status = "\u4ec5\u5269\u53cc\u738b\uff0c\u548c\u68cb";
    return;
  }

  const inCheck = isKingInCheck(state.turn, state);
  const hasBaseMove = hasAnyBaseLegalMove(state.turn, state);
  const hasEmergencyMove = !hasBaseMove && hasAnyEmergencyKingMove(state.turn, state);
  const hasMove = hasBaseMove || hasEmergencyMove;
  if (!hasMove && inCheck) {
    state.winner = opponent(state.turn);
    state.status = `${SIDES[opponent(state.turn)].name}胜利，将死`;
  } else if (!hasMove) {
    state.winner = "draw";
    state.status = "无合法走法，和棋";
  } else if (state.halfmoveClock >= NO_PROGRESS_PLIES) {
    state.winner = "draw";
    state.status = noProgressMessage;
  } else if (hasEmergencyMove && inCheck) {
    state.status = `${SIDES[state.turn].name}被将军，王应急斜走激活`;
  } else if (hasEmergencyMove) {
    state.status = `${SIDES[state.turn].name}无普通合法走法，王应急斜走激活`;
  } else if (isThreefoldRepetition(state)) {
    state.winner = "draw";
    state.status = "\u4e09\u6b21\u91cd\u590d\u5c40\u9762\uff0c\u548c\u68cb";
  } else if (inCheck) {
    state.status = `${SIDES[state.turn].name}被将军`;
  } else {
    state.status = `${SIDES[state.turn].name}行棋`;
  }
}

function isBareKingsDraw(state) {
  if (state.variant === VARIANTS.darkReveal) return false;
  const active = state.pieces.filter((piece) => piece.type !== "captured");
  return active.length === 2 && active.every((piece) => piece.type === "king");
}

function recordPosition(state) {
  const key = positionKey(state);
  state.repetition = state.repetition ? { ...state.repetition } : {};
  state.repetition[key] = (state.repetition[key] ?? 0) + 1;
}

function recordPositionInPlace(state) {
  const key = positionKey(state);
  if (!state.repetition) state.repetition = {};
  const previous = state.repetition[key] ?? 0;
  state.repetition[key] = previous + 1;
  return { key, previous };
}

function isThreefoldRepetition(state) {
  return (state.repetition?.[positionKey(state)] ?? 0) >= 3;
}

function positionKey(state) {
  const cached = positionKeyCache.get(state);
  if (cached) return cached;
  const pieces = state.pieces
    .map((piece) => [
      piece.side,
      piece.type,
      piece.hidden ? 1 : 0,
      piece.moveType ?? "-",
      piece.royalRole ?? "-",
      piece.c,
      piece.r,
      piece.moved ? 1 : 0,
      piece.generated ? 1 : 0
    ].join(":"))
    .sort()
    .join("|");
  const ep = state.enPassant
    ? [
      state.enPassant.moverSide,
      state.enPassant.capturedId,
      state.enPassant.fromC,
      state.enPassant.fromR,
      state.enPassant.toC,
      state.enPassant.toR,
      state.enPassant.generated ? 1 : 0
    ].join(":")
    : "-";
  const dark = state.darkReveal
    ? ["red", "green"].map((side) => `${side}:${state.darkReveal.royal?.[side]?.darkKingCaptured ? 1 : 0}`).join("|")
    : "-";
  const key = [state.variant ?? VARIANTS.classic, state.turn, pieces, ep, dark].join(";");
  positionKeyCache.set(state, key);
  return key;
}

function lineMoves(piece, pieces, dirs, mode, attackOnly, ignoreId) {
  const moves = [];
  for (const dir of dirs) {
    let current = { c: piece.c, r: piece.r };
    while (true) {
      if (mode === "bishop" && bishopSegmentBlocked(current, dir, pieces, ignoreId)) break;
      const next = addVector(current, dir.vector);
      if (!next) break;
      const occupant = getPieceAt(pieces, next.c, next.r, ignoreId);
      if (!occupant) {
        moves.push(makeMove(piece, next));
        current = next;
        continue;
      }
      if (attackOnly || occupant.side !== piece.side) {
        moves.push(makeMove(piece, next, { captureId: occupant.side !== piece.side ? occupant.id : null }));
      }
      break;
    }
  }
  return moves;
}

function bishopColorShiftMoves(piece, pieces, attackOnly, ignoreId) {
  if (attackOnly) return [];
  return [
    { c: piece.c, r: piece.r + 1 },
    { c: piece.c, r: piece.r - 1 }
  ]
    .filter((target) => inside(target.c, target.r))
    .filter((target) => !getPieceAt(pieces, target.c, target.r, ignoreId))
    .map((target) => makeMove(piece, target, { special: "换色" }));
}

function bishopSegmentBlocked(current, dir, pieces, ignoreId) {
  const sideA = addVector(current, dir.sideA);
  const sideB = addVector(current, dir.sideB);
  const aBlocked = !sideA || Boolean(getPieceAt(pieces, sideA.c, sideA.r, ignoreId));
  const bBlocked = !sideB || Boolean(getPieceAt(pieces, sideB.c, sideB.r, ignoreId));
  return aBlocked && bBlocked;
}

function jumpMoves(piece, pieces, vectors, attackOnly, ignoreId) {
  return vectors.flatMap((vector) => {
    const target = addVector(piece, vector);
    if (!target) return [];
    const occupant = getPieceAt(pieces, target.c, target.r, ignoreId);
    if (!occupant) return [makeMove(piece, target)];
    if (attackOnly || occupant.side !== piece.side) {
      return [makeMove(piece, target, { captureId: occupant.side !== piece.side ? occupant.id : null })];
    }
    return [];
  });
}

function advisorMoves(piece, pieces, attackOnly, ignoreId) {
  const moves = [];
  for (const target of advisorTargets(piece)) {
    const occupant = getPieceAt(pieces, target.c, target.r, ignoreId);
    if (!occupant || attackOnly || occupant.side !== piece.side) {
      moves.push(makeMove(piece, target, { captureId: occupant && occupant.side !== piece.side ? occupant.id : null }));
    }
  }
  return moves;
}

function advisorTargets(piece) {
  const key = coordKey(piece.c, piece.r);
  if (advisorTargetCache.has(key)) return advisorTargetCache.get(key);
  const targets = [];
  for (let c = 1; c <= BOARD_SIZE; c += 1) {
    for (let r = 1; r <= BOARD_SIZE; r += 1) {
      if (hexDistance(piece, { c, r }) === 2) targets.push({ c, r });
    }
  }
  advisorTargetCache.set(key, targets);
  return targets;
}

function kingAttackCells(piece, pieces, attackOnly, ignoreId) {
  const moves = [];
  const basicTargets = [
    ...ROOK_DIRS.map((vector) => addVector(piece, vector)).filter(Boolean),
    ...BISHOP_DIRS.map((dir) => addVector(piece, dir.vector)).filter(Boolean)
  ];
  for (const target of basicTargets) {
    const occupant = getPieceAt(pieces, target.c, target.r, ignoreId);
    if (!occupant || attackOnly || occupant.side !== piece.side) {
      moves.push(makeMove(piece, target, { captureId: occupant && occupant.side !== piece.side ? occupant.id : null }));
    }
  }
  return moves;
}

function pawnMoves(piece, state, attackOnly, ignoreId) {
  if (attackOnly) return pawnAttackMoves(piece, state.pieces, ignoreId);
  const moves = [];
  const maxSteps = piece.moved ? 1 : 3;

  for (let step = 1; step <= maxSteps; step += 1) {
    const target = getForwardCell(piece, step);
    if (!target) break;
    if (getPieceAt(state.pieces, target.c, target.r, ignoreId)) break;
    moves.push(makeMove(piece, target));
  }

  moves.push(...pawnAttackMoves(piece, state.pieces, ignoreId).filter((move) => move.captureId));
  moves.push(...enPassantMoves(piece, state));
  return moves;
}

function pawnAttackMoves(piece, pieces, ignoreId) {
  return getPawnAttackPatterns(piece).flatMap(({ target, mode }) => {
    const occupant = getPieceAt(pieces, target.c, target.r, ignoreId);
    const extra = { pawnAttackMode: mode };
    if (!occupant) return [makeMove(piece, target, extra)];
    if (occupant.side !== piece.side) return [makeMove(piece, target, { ...extra, captureId: occupant.id })];
    return [];
  });
}

function enPassantMoves(piece, state) {
  if (!state.enPassant || state.enPassant.moverSide === piece.side || piece.type !== "pawn") return [];
  const ep = state.enPassant;
  const candidates = getBasicPawnAttackCells(piece).map((target) => ({ target, mode: "basic" }));

  return candidates
    .filter(({ target }) => target.c === ep.fromC && enPassantRowWasTraversed(ep, target.r))
    .flatMap(({ target, mode }) => {
      const occupant = getPieceAt(state.pieces, target.c, target.r);
      if (occupant?.side === piece.side) return [];
      return [
        makeMove(piece, target, {
          captureId: occupant ? occupant.id : null,
          enPassantCaptureId: ep.capturedId,
          enPassantMode: mode,
          special: "吃过路兵"
        })
      ];
    });
}

function canCreateEnPassantRight(move) {
  return (
    move.from.c === move.to.c &&
    !move.captureId &&
    !move.enPassantCaptureId &&
    !move.pawnAttackMode
  );
}

function uniquePawnAttackPatterns(candidates) {
  const byTarget = new Map();
  for (const candidate of candidates) {
    const key = coordKey(candidate.target.c, candidate.target.r);
    const current = byTarget.get(key);
    if (!current || pawnAttackModePriority(candidate.mode) >= pawnAttackModePriority(current.mode)) {
      byTarget.set(key, candidate);
    }
  }
  return [...byTarget.values()];
}

function pawnAttackModePriority(mode) {
  if (mode === "enhanced") return 3;
  if (mode === "generated") return 2;
  return 1;
}

function enPassantRowWasTraversed(ep, targetR) {
  if (ep.toR > ep.fromR) return targetR >= ep.fromR && targetR < ep.toR;
  return targetR <= ep.fromR && targetR > ep.toR;
}

function castleMoves(piece, state) {
  if (effectivePieceType(piece) !== "king" || piece.moved || piece.c !== 6 || piece.r !== SIDES[piece.side].homeRow) return [];
  const darkRevealCastling = state.variant === VARIANTS.darkReveal;
  if (darkRevealCastling && (!piece.hidden || piece.royalRole !== "darkKing")) return [];
  if (state.variant !== VARIANTS.darkReveal && isKingInCheck(piece.side, state)) return [];
  const row = SIDES[piece.side].homeRow;
  const enemy = opponent(piece.side);
  const result = [];
  const useCheckPath = true;
  if (isSquareAttacked(piece.c, piece.r, enemy, state, { ignoreId: piece.id })) return [];

  const shortRook = getPieceAt(state.pieces, 10, row);
  if (
    effectivePieceType(shortRook) === "rook" &&
    shortRook.side === piece.side &&
    (!darkRevealCastling || shortRook.hidden) &&
    !shortRook.moved &&
    [7, 8, 9].every((c) => !getPieceAt(state.pieces, c, row)) &&
    (!useCheckPath || [7, 8].every((c) => !isSquareAttacked(c, row, enemy, state, { ignoreId: piece.id })))
  ) {
    result.push(makeMove(piece, { c: 8, r: row }, {
      castle: "\u77ed\u6613\u4f4d",
      rookId: shortRook.id,
      rookFrom: { c: shortRook.c, r: shortRook.r },
      rookTo: { c: 7, r: row }
    }));
  }

  const longRook = getPieceAt(state.pieces, 1, row);
  if (
    effectivePieceType(longRook) === "rook" &&
    longRook.side === piece.side &&
    (!darkRevealCastling || longRook.hidden) &&
    !longRook.moved &&
    [2, 3, 4, 5].every((c) => !getPieceAt(state.pieces, c, row)) &&
    (!useCheckPath || [5, 4].every((c) => !isSquareAttacked(c, row, enemy, state, { ignoreId: piece.id })))
  ) {
    result.push(makeMove(piece, { c: 4, r: row }, {
      castle: "\u957f\u6613\u4f4d",
      rookId: longRook.id,
      rookFrom: { c: longRook.c, r: longRook.r },
      rookTo: { c: 5, r: row }
    }));
  }

  return result;
}

function getEmergencyKingDiagonalMoves(piece, state) {
  if (effectivePieceType(piece) !== "king") return [];
  return BISHOP_DIRS
    .map((dir) => addVector(piece, dir.vector))
    .filter(Boolean)
    .flatMap((target) => {
      const occupant = getPieceAt(state.pieces, target.c, target.r, piece.id);
      if (occupant?.side === piece.side) return [];
      const move = makeMove(piece, target, {
        captureId: occupant && occupant.side !== piece.side ? occupant.id : null,
        rescue: true
      });
      const next = applyMoveToState(state, piece, move, { dryRun: true, skipStatus: true });
      return isKingInCheck(piece.side, next) ? [] : [move];
    });
}

export function getSafeKingMoves(piece, state) {
  return getLegalMoves(piece, state);
}

export function kingDiagonalAllowed(piece, target, state) {
  const dirIndex = BISHOP_DIRS.findIndex((dir) => {
    const cell = addVector(piece, dir.vector);
    return cell?.c === target.c && cell?.r === target.r;
  });
  if (dirIndex < 0) return true;
  const dir = BISHOP_DIRS[dirIndex];
  const forks = [addVector(piece, dir.sideA), addVector(piece, dir.sideB)].filter(Boolean);
  const enemy = opponent(piece.side);
  return forks.some((fork) => {
    const occupant = getPieceAt(state.pieces, fork.c, fork.r, piece.id);
    if (occupant?.side === enemy) return false;
    return !isSquareAttacked(fork.c, fork.r, enemy, state, { ignoreId: piece.id });
  });
}

export function getLegalKingMoves(piece, state) {
  return getLegalMoves(piece, state);
}

function makeMove(piece, to, extra = {}) {
  return {
    from: { c: piece.c, r: piece.r },
    to,
    ...extra
  };
}

function prioritizeSameTargetMoves(moves) {
  const byTarget = new Map();
  for (const move of moves) {
    const key = move.castle && move.rookId ? `castle:${move.rookId}` : coordKey(move.to.c, move.to.r);
    const current = byTarget.get(key);
    if (!current || movePriority(move) >= movePriority(current)) {
      byTarget.set(key, move);
    }
  }
  return [...byTarget.values()];
}

function movePriority(move) {
  if (move.enPassantCaptureId) return 4;
  if (move.castle) return 3;
  if (move.captureId) return 2;
  if (move.rescue) return 2;
  if (move.special) return 1;
  return 0;
}

function makeMoveLogEntry(piece, move, state) {
  const effectiveType = effectivePieceType(piece);
  const hiddenPrefix = piece.hidden ? "\u6697" : "";
  const name = `${SIDES[piece.side].short}${hiddenPrefix}${PIECES[piece.type]}`;
  const action = move.castle ?? (move.captureId || move.enPassantCaptureId ? "\u5403" : move.rescue ? "\u5e94\u6025\u659c\u8d70" : move.special ?? "\u81f3");
  const reveal = piece.hidden
    ? `\uff08${PIECES[effectiveType]}\u4f4d\u63ed\u51fa${PIECES[piece.type]}\uff09`
    : "";
  const captureReveal = describeCapturedForLog(move, state);
  return {
    side: piece.side,
    piece: piece.type,
    pieceId: piece.id,
    from: { ...move.from },
    to: { ...move.to },
    castle: Boolean(move.castle),
    text: `${state.moveLog.length + 1}. ${name} (${move.from.c},${move.from.r}) ${action} (${move.to.c},${move.to.r})${captureReveal}${reveal}`
  };
}

function describeCapturedForLog(move, state) {
  const captureIds = [...new Set([move.captureId, move.enPassantCaptureId].filter(Boolean))];
  if (!captureIds.length) return "";
  const names = captureIds
    .map((id) => getPieceById(state.pieces, id))
    .filter(Boolean)
    .map((victim) => `${SIDES[victim.side].short}${victim.hidden ? "\u6697" : ""}${PIECES[victim.type]}`);
  return names.length ? `\uff0c\u5403\u5230${names.join("/")}` : "";
}

function revealMovedDarkPiece(state, piece, wasHidden = Boolean(piece.hidden)) {
  if (!wasHidden || !piece.hidden) return;
  if (state.variant === VARIANTS.darkReveal && piece.royalRole === "darkKing") {
    ensureDarkRevealMeta(state).royal[piece.side].darkKingCaptured = true;
    piece.royalRole = null;
  }
  piece.hidden = false;
  piece.moveType = null;
  if (piece.type === "pawn") {
    piece.moved = false;
  }
}

function markDarkRevealRoyalCaptured(state, victim) {
  if (state.variant !== VARIANTS.darkReveal) return;
  const royal = ensureDarkRevealMeta(state).royal[victim.side];
  if (victim.royalRole === "darkKing" || effectivePieceType(victim) === "king") {
    royal.darkKingCaptured = true;
  }
}

function darkRevealWinner(state) {
  const meta = ensureDarkRevealMeta(state);
  for (const side of ["red", "green"]) {
    const hasLivingKing = state.pieces.some((piece) => piece.side === side && piece.type === "king");
    if (!hasLivingKing && meta.royal[side].darkKingCaptured) return opponent(side);
  }
  return null;
}

function createDarkRevealMeta() {
  return {
    royal: {
      red: { darkKingCaptured: false },
      green: { darkKingCaptured: false }
    }
  };
}

function cloneDarkRevealMeta(meta) {
  return {
    royal: {
      red: { darkKingCaptured: Boolean(meta?.royal?.red?.darkKingCaptured) },
      green: { darkKingCaptured: Boolean(meta?.royal?.green?.darkKingCaptured) }
    }
  };
}

function ensureDarkRevealMeta(state) {
  if (!state.darkReveal) state.darkReveal = createDarkRevealMeta();
  if (!state.darkReveal.royal) state.darkReveal.royal = createDarkRevealMeta().royal;
  for (const side of ["red", "green"]) {
    if (!state.darkReveal.royal[side]) state.darkReveal.royal[side] = { darkKingCaptured: false };
    state.darkReveal.royal[side].darkKingCaptured = Boolean(state.darkReveal.royal[side].darkKingCaptured);
  }
  return state.darkReveal;
}

function shuffleTypes(types, random = Math.random) {
  const result = [...types];
  for (let i = result.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

function uniqueCells(cells) {
  const seen = new Set();
  return cells.filter((cell) => {
    const key = coordKey(cell.c, cell.r);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function uniqueVectors(vectors) {
  const seen = new Set();
  return vectors.filter((vector) => {
    const key = vector.join(",");
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}
