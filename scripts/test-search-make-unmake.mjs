import assert from "node:assert/strict";
import {
  applyMoveToState,
  cloneState,
  createInitialState,
  createStateFromPieces,
  getLegalMoves,
  getPieceById,
  makeSearchMoveInPlace,
  promotePawn,
  unmakeSearchMoveInPlace
} from "../src/game.js?v=20260828-evolution-v24";
import { analyzeTableEngineMoves } from "../src/tableEngine.js?v=20260828-evolution-v24";

function publicSnapshot(state) {
  return JSON.parse(JSON.stringify(state));
}

function simulateImmutable(state, piece, move) {
  let next = applyMoveToState(state, piece, move, { search: true, skipStatus: true });
  if (next.pendingPromotion) {
    next = promotePawn(next, { side: piece.side, type: "queen" }, { search: true, skipStatus: true });
  }
  return next;
}

function assertEquivalentCase(label, source, pieceId, move) {
  const expected = simulateImmutable(source, getPieceById(source.pieces, pieceId), move);
  const working = cloneState(source);
  const before = publicSnapshot(working);
  const undo = makeSearchMoveInPlace(working, getPieceById(working.pieces, pieceId), move, {
    autoPromote: { side: getPieceById(working.pieces, pieceId).side, type: "queen" }
  });
  assert.ok(undo, `${label}: make returned no undo record`);
  assert.deepEqual(publicSnapshot(working), publicSnapshot(expected), `${label}: made state differs from immutable engine`);
  unmakeSearchMoveInPlace(working, undo);
  assert.deepEqual(publicSnapshot(working), before, `${label}: unmake did not restore the exact public state`);
}

function basePieces(extra = []) {
  return [
    { id: "red-king", side: "red", type: "king", c: 5, r: 1, moved: false },
    { id: "green-king", side: "green", type: "king", c: 6, r: 10, moved: false },
    ...extra
  ];
}

assertEquivalentCase(
  "capture",
  createStateFromPieces(basePieces([
    { id: "red-rook", side: "red", type: "rook", c: 2, r: 3, moved: false },
    { id: "green-bishop", side: "green", type: "bishop", c: 2, r: 6, moved: false }
  ])),
  "red-rook",
  { from: { c: 2, r: 3 }, to: { c: 2, r: 6 }, captureId: "green-bishop" }
);

assertEquivalentCase(
  "castle",
  createStateFromPieces(basePieces([
    { id: "red-rook", side: "red", type: "rook", c: 1, r: 1, moved: false }
  ])),
  "red-king",
  {
    from: { c: 5, r: 1 },
    to: { c: 3, r: 1 },
    castle: true,
    rookId: "red-rook",
    rookTo: { c: 4, r: 1 }
  }
);

const enPassant = createStateFromPieces(basePieces([
  { id: "red-pawn", side: "red", type: "pawn", c: 4, r: 5, moved: true },
  { id: "green-pawn", side: "green", type: "pawn", c: 5, r: 5, moved: true }
]));
enPassant.enPassant = {
  moverSide: "green",
  capturedId: "green-pawn",
  fromC: 5,
  fromR: 7,
  toC: 5,
  toR: 5,
  generated: false
};
assertEquivalentCase(
  "en-passant",
  enPassant,
  "red-pawn",
  {
    from: { c: 4, r: 5 },
    to: { c: 5, r: 6 },
    enPassantCaptureId: "green-pawn",
    special: "en-passant"
  }
);

assertEquivalentCase(
  "promotion",
  createStateFromPieces(basePieces([
    { id: "red-pawn", side: "red", type: "pawn", c: 4, r: 9, moved: true }
  ])),
  "red-pawn",
  { from: { c: 4, r: 9 }, to: { c: 4, r: 10 } }
);

assertEquivalentCase(
  "dark-reveal",
  createStateFromPieces(basePieces([
    {
      id: "red-hidden-royal",
      side: "red",
      type: "queen",
      moveType: "rook",
      royalRole: "darkKing",
      hidden: true,
      c: 2,
      r: 3,
      moved: false
    }
  ])),
  "red-hidden-royal",
  { from: { c: 2, r: 3 }, to: { c: 2, r: 4 } }
);

const quietPosition = createStateFromPieces(basePieces([
  { id: "red-rook", side: "red", type: "rook", c: 2, r: 3, moved: true },
  { id: "green-rook", side: "green", type: "rook", c: 9, r: 8, moved: true }
]));
const quietMove = { from: { c: 2, r: 3 }, to: { c: 2, r: 4 } };
for (const variant of ["classic", "dark-reveal"]) {
  const position = cloneState(quietPosition);
  position.variant = variant;
  if (variant === "dark-reveal") position.darkReveal = { royal: { red: {}, green: {} } };
  for (const [before, winner] of [[59, null], [118, null], [119, "draw"]]) {
    position.halfmoveClock = before;
    const rook = getPieceById(position.pieces, "red-rook");
    const next = applyMoveToState(position, rook, quietMove);
    assert.equal(next.halfmoveClock, before + 1);
    assert.equal(next.winner, winner);
    if (winner) assert.match(next.status, /120 个半回合/);
    assert.equal(simulateImmutable(position, rook, quietMove).winner, winner);
    assertEquivalentCase(variant + "-quiet-" + before, position, rook.id, quietMove);
  }
  for (const capture of [false, true]) {
    const extra = capture
      ? [{id:"target", side:"green", type:"bishop", c:2, r:4, moved:true}]
      : [{id:"pawn", side:"red", type:"pawn", c:4, r:3, moved:true}];
    const reset = createStateFromPieces([...position.pieces, ...extra]);
    reset.variant = variant;
    reset.darkReveal = position.darkReveal;
    reset.halfmoveClock = 119;
    const piece = getPieceById(reset.pieces, capture ? "red-rook" : "pawn");
    const move = getLegalMoves(piece, reset).find(m => capture ? m.captureId === "target" : !m.captureId);
    assert.ok(move);
    const next = applyMoveToState(reset, piece, move);
    assert.equal(next.halfmoveClock, 0);
    assert.equal(next.winner, null);
    assertEquivalentCase(variant + "-reset-" + piece.id, reset, piece.id, move);
  }
}

function moveSignatures(state) {
  return state.pieces
    .filter((piece) => piece.side === state.turn)
    .flatMap((piece) => getLegalMoves(piece, state).map((move) =>
      `${piece.id}:${move.from.c},${move.from.r}>${move.to.c},${move.to.r}:${move.captureId ?? "-"}:${move.enPassantCaptureId ?? "-"}`
    ))
    .sort();
}

function verifyNestedRestoration(state, depth) {
  if (depth <= 0 || state.winner) return;
  const before = publicSnapshot(state);
  const signaturesBefore = moveSignatures(state);
  const candidates = state.pieces
    .filter((piece) => piece.side === state.turn)
    .flatMap((piece) => getLegalMoves(piece, state).map((move) => ({ piece, move })))
    .slice(0, 3);
  for (const candidate of candidates) {
    const expected = simulateImmutable(state, candidate.piece, candidate.move);
    const undo = makeSearchMoveInPlace(state, candidate.piece, candidate.move, {
      autoPromote: { side: candidate.piece.side, type: "queen" }
    });
    assert.deepEqual(publicSnapshot(state), publicSnapshot(expected), `nested depth ${depth}: made state mismatch`);
    verifyNestedRestoration(state, depth - 1);
    unmakeSearchMoveInPlace(state, undo);
    assert.deepEqual(publicSnapshot(state), before, `nested depth ${depth}: state did not unwind`);
    assert.deepEqual(moveSignatures(state), signaturesBefore, `nested depth ${depth}: legal move cache was stale after unwind`);
  }
}

verifyNestedRestoration(cloneState(createInitialState()), 3);

const searchFixture = createStateFromPieces(basePieces([
  { id: "red-rook", side: "red", type: "rook", c: 3, r: 3, moved: true },
  { id: "green-rook", side: "green", type: "rook", c: 8, r: 8, moved: true },
  { id: "red-pawn", side: "red", type: "pawn", c: 4, r: 4, moved: true },
  { id: "green-pawn", side: "green", type: "pawn", c: 7, r: 7, moved: true }
]));
const searchOptions = {
  maxDepth: 2,
  timeMs: 30000,
  nodeBudget: 300000,
  qDepth: 0,
  rootStaticLimit: 8,
  rootStaticTimeMs: 10000,
  rootSearchLimit: 8,
  searchBranchLimit: 8
};
const clonedSearch = analyzeTableEngineMoves(cloneState(searchFixture), {
  ...searchOptions,
  searchStateMode: "clone",
  transpositionNamespace: "make-unmake-equivalence-clone"
});
const reversibleSearch = analyzeTableEngineMoves(cloneState(searchFixture), {
  ...searchOptions,
  searchStateMode: "make-unmake",
  transpositionNamespace: "make-unmake-equivalence-reversible"
});
const summarizeSearch = (moves) => moves.slice(0, 8).map((candidate) => ({
  move: `${candidate.piece.id}:${candidate.move.from.c},${candidate.move.from.r}>${candidate.move.to.c},${candidate.move.to.r}`,
  score: candidate.searchScore,
  depth: candidate.engine?.depth
}));
assert.deepEqual(summarizeSearch(reversibleSearch), summarizeSearch(clonedSearch), "Alpha-Beta clone and make/unmake search diverged");
assert.ok(reversibleSearch[0]?.engine?.madeMoves > 0, "reversible Alpha-Beta did not make any in-place moves");
assert.equal(
  reversibleSearch[0]?.engine?.madeMoves,
  reversibleSearch[0]?.engine?.unmadeMoves,
  "reversible Alpha-Beta did not unwind every made move"
);

console.log("search make/unmake equivalence: ok");
