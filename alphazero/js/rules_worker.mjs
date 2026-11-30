import readline from "node:readline";
import {
  applyMoveToState,
  createInitialState,
  getLegalMoves,
  getPieceAt,
  promotePawn
} from "../../src/game.js";

const BOARD_SIZE = 10;
const ACTION_SIZE = BOARD_SIZE * BOARD_SIZE * BOARD_SIZE * BOARD_SIZE;

function cellIndex(c, r) {
  return (r - 1) * BOARD_SIZE + (c - 1);
}

function actionId(from, to) {
  return cellIndex(from.c, from.r) * BOARD_SIZE * BOARD_SIZE + cellIndex(to.c, to.r);
}

function legalActions(state) {
  if (state.pendingPromotion || state.winner) return [];
  const seen = new Set();
  const actions = [];
  for (const piece of state.pieces) {
    if (piece.side !== state.turn) continue;
    for (const move of getLegalMoves(piece, state)) {
      const id = actionId(move.from, move.to);
      if (seen.has(id)) continue;
      seen.add(id);
      actions.push({
        action: id,
        pieceId: piece.id,
        from: move.from,
        to: move.to,
        captureId: move.captureId ?? null,
        enPassantCaptureId: move.enPassantCaptureId ?? null,
        castle: move.castle ?? null,
        special: move.special ?? null
      });
    }
  }
  return actions;
}

function applyAction(state, action) {
  const fromIndex = Math.floor(action / (BOARD_SIZE * BOARD_SIZE));
  const toIndex = action % (BOARD_SIZE * BOARD_SIZE);
  const from = {
    c: (fromIndex % BOARD_SIZE) + 1,
    r: Math.floor(fromIndex / BOARD_SIZE) + 1
  };
  const to = {
    c: (toIndex % BOARD_SIZE) + 1,
    r: Math.floor(toIndex / BOARD_SIZE) + 1
  };
  const piece = getPieceAt(state.pieces, from.c, from.r);
  if (!piece || piece.side !== state.turn) {
    throw new Error(`Illegal action ${action}: no ${state.turn} piece at ${from.c},${from.r}`);
  }
  const move = getLegalMoves(piece, state).find((candidate) => candidate.to.c === to.c && candidate.to.r === to.r);
  if (!move) {
    throw new Error(`Illegal action ${action}: ${piece.type} cannot move to ${to.c},${to.r}`);
  }
  let next = applyMoveToState(state, piece, move);
  if (next.pendingPromotion) {
    next = promotePawn(next, {
      side: next.pendingPromotion.side,
      type: "queen"
    });
  }
  return next;
}

function compactState(state) {
  return {
    pieces: state.pieces,
    turn: state.turn,
    selectedId: null,
    moveLog: state.moveLog,
    captured: state.captured,
    enPassant: state.enPassant,
    pendingPromotion: state.pendingPromotion,
    winner: state.winner,
    halfmoveClock: state.halfmoveClock,
    repetition: state.repetition,
    status: state.status
  };
}

function handle(message) {
  switch (message.cmd) {
    case "info":
      return {
        boardSize: BOARD_SIZE,
        actionSize: ACTION_SIZE
      };
    case "init":
      return {
        state: compactState(createInitialState())
      };
    case "legal":
      return {
        actions: legalActions(message.state)
      };
    case "step":
      return {
        state: compactState(applyAction(message.state, message.action))
      };
    case "batchStep":
      return {
        states: message.items.map((item) => compactState(applyAction(item.state, item.action)))
      };
    default:
      throw new Error(`Unknown command: ${message.cmd}`);
  }
}

const rl = readline.createInterface({
  input: process.stdin,
  output: process.stdout,
  terminal: false
});

rl.on("line", (line) => {
  try {
    const message = JSON.parse(line);
    const result = handle(message);
    process.stdout.write(`${JSON.stringify({ ok: true, id: message.id, ...result })}\n`);
  } catch (error) {
    process.stdout.write(`${JSON.stringify({ ok: false, error: String(error?.message ?? error) })}\n`);
  }
});
