import assert from "node:assert/strict";
import {
  BOARD_SIZE,
  VARIANTS,
  applyMoveToState,
  createDarkRevealState,
  createInitialState,
  getLegalMoves,
  getPieceAt,
  getPieceById,
  promotePawn
} from "../src/game.js";

for (const variant of [VARIANTS.classic, VARIANTS.darkReveal]) {
  const random = seededRandom(variant === VARIANTS.classic ? 1103 : 2207);
  let state = variant === VARIANTS.classic ? createInitialState() : createDarkRevealState({ random });
  for (let ply = 0; ply < 24 && !state.winner; ply += 1) {
    verifyIndexes(state);
    const candidates = state.pieces
      .filter((piece) => piece.side === state.turn)
      .flatMap((piece) => getLegalMoves(piece, state).map((move) => ({ piece, move })));
    if (!candidates.length) break;
    const candidate = candidates[Math.floor(random() * candidates.length)];
    const original = JSON.stringify(state);
    let full = applyMoveToState(state, candidate.piece, candidate.move);
    let search = applyMoveToState(state, candidate.piece, candidate.move, { search: true, skipStatus: true });
    assert.equal(JSON.stringify(state), original, "move application mutated its input");
    if (full.pendingPromotion) {
      full = promotePawn(full, { side: candidate.piece.side, type: "queen" });
      search = promotePawn(search, { side: candidate.piece.side, type: "queen" }, { search: true, skipStatus: true });
    }
    assert.deepEqual(search.pieces, full.pieces);
    assert.deepEqual(search.captured, full.captured);
    assert.deepEqual(search.enPassant, full.enPassant);
    assert.deepEqual(search.repetition, full.repetition);
    assert.equal(search.turn, full.turn);
    assert.equal(search.halfmoveClock, full.halfmoveClock);
    verifyIndexes(search);
    state = full;
  }
}

console.log("game state fast path: ok");

function verifyIndexes(state) {
  for (let c = 1; c <= BOARD_SIZE; c += 1) {
    for (let r = 1; r <= BOARD_SIZE; r += 1) {
      const expected = state.pieces.find((piece) => piece.c === c && piece.r === r) ?? null;
      assert.equal(getPieceAt(state.pieces, c, r)?.id ?? null, expected?.id ?? null);
    }
  }
  for (const piece of state.pieces) {
    assert.equal(getPieceById(state.pieces, piece.id), piece);
    assert.equal(getPieceAt(state.pieces, piece.c, piece.r, piece.id), null);
  }
}

function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 0x100000000;
  };
}
