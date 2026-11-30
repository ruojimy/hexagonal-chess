import fs from "node:fs";
import {
  applyMoveToState,
  cloneState,
  createInitialState,
  getLegalMoves,
  promotePawn
} from "../../src/game.js";
import { chooseAiMove, loadEvolutionModel } from "../../src/ai.js";

const BOARD_SIZE = 10;
const DEFAULT_TEACHER_HANDICAP = "none";

function parseArgs(argv) {
  const args = {};
  for (let index = 2; index < argv.length; index += 1) {
    const token = argv[index];
    if (!token.startsWith("--")) continue;
    const key = token.slice(2);
    const next = argv[index + 1];
    if (!next || next.startsWith("--")) {
      args[key] = true;
    } else {
      args[key] = next;
      index += 1;
    }
  }
  return args;
}

function cellIndex(cell) {
  return (cell.r - 1) * BOARD_SIZE + (cell.c - 1);
}

function actionId(from, to) {
  return cellIndex(from) * BOARD_SIZE * BOARD_SIZE + cellIndex(to);
}

function loadModel(path) {
  if (!path || !fs.existsSync(path)) return loadEvolutionModel(null);
  return JSON.parse(fs.readFileSync(path, "utf-8"));
}

function parseTeacherHandicap(value) {
  const raw = String(value ?? DEFAULT_TEACHER_HANDICAP).trim().toLowerCase();
  if (!raw || raw === "none" || raw === "0" || raw === "false") return [];
  return raw
    .split(/[,+\s]+/)
    .map((token) => token.trim())
    .filter(Boolean);
}

function normalizeOptionalUrl(value, fallback) {
  const raw = String(value ?? fallback).trim();
  if (!raw || raw.toLowerCase() === "none" || raw.toLowerCase() === "false") return "";
  return raw;
}

function removeOneTeacherPiece(state, teacherSide, type) {
  const candidates = state.pieces
    .map((piece, index) => ({ piece, index }))
    .filter(({ piece }) => piece.side === teacherSide && piece.type === type && piece.type !== "king");
  if (candidates.length === 0) return null;
  const preferred =
    candidates.find(({ piece }) => piece.type === "queen") ??
    candidates.find(({ piece }) => piece.c >= 5 && piece.c <= 6) ??
    candidates[Math.floor(candidates.length / 2)];
  const [removed] = state.pieces.splice(preferred.index, 1);
  return {
    id: removed.id,
    side: removed.side,
    type: removed.type,
    c: removed.c,
    r: removed.r
  };
}

function applyTeacherHandicap(state, teacherSide, handicapTokens) {
  const removed = [];
  for (const token of handicapTokens) {
    if (token === "queen") {
      const piece = removeOneTeacherPiece(state, teacherSide, "queen");
      if (piece) removed.push(piece);
    } else if (token === "rooks" || token === "double-rook" || token === "double-rooks") {
      for (let count = 0; count < 2; count += 1) {
        const piece = removeOneTeacherPiece(state, teacherSide, "rook");
        if (piece) removed.push(piece);
      }
    } else if (token === "rook") {
      const piece = removeOneTeacherPiece(state, teacherSide, "rook");
      if (piece) removed.push(piece);
    } else if (token === "bishop") {
      const piece = removeOneTeacherPiece(state, teacherSide, "bishop");
      if (piece) removed.push(piece);
    } else if (token === "knight") {
      const piece = removeOneTeacherPiece(state, teacherSide, "knight");
      if (piece) removed.push(piece);
    } else if (token === "advisor") {
      const piece = removeOneTeacherPiece(state, teacherSide, "advisor");
      if (piece) removed.push(piece);
    } else if (token === "pawn") {
      const piece = removeOneTeacherPiece(state, teacherSide, "pawn");
      if (piece) removed.push(piece);
    }
  }
  return removed;
}

function resolveEngineMove(state, engineMove) {
  for (const piece of state.pieces) {
    if (piece.side !== state.turn) continue;
    if (engineMove.pieceId && piece.id !== engineMove.pieceId) continue;
    if (engineMove.from && (piece.c !== engineMove.from.c || piece.r !== engineMove.from.r)) continue;
    const move = getLegalMoves(piece, state).find(
      (candidate) => candidate.to.c === engineMove.to?.c && candidate.to.r === engineMove.to?.r
    );
    if (move) return { piece, move };
  }
  throw new Error(`AlphaZero move is illegal in arena state: ${JSON.stringify(engineMove)}`);
}

function applyCandidate(state, candidate) {
  let next = applyMoveToState(state, candidate.piece, candidate.move);
  if (next.pendingPromotion) {
    next = promotePawn(next, {
      side: next.pendingPromotion.side,
      type: "queen"
    });
  }
  return next;
}

async function chooseAlphaZeroMove(state, engineUrl, temperature) {
  let result = null;
  let lastError = null;
  for (let attempt = 0; attempt < 5; attempt += 1) {
    try {
      const response = await fetch(`${engineUrl}/move`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          state,
          temperature,
          includePolicy: true
        })
      });
      if (!response.ok) throw new Error(`AlphaZero service HTTP ${response.status}`);
      result = await response.json();
      break;
    } catch (error) {
      lastError = error;
      await new Promise((resolve) => setTimeout(resolve, 400 * (attempt + 1)));
    }
  }
  if (!result) throw lastError ?? new Error("AlphaZero service request failed");
  if (!result.ok || !result.move) throw new Error(result.error || "AlphaZero returned no move");
  const candidate = resolveEngineMove(state, result.move);
  const target = result.policyTarget ?? { actions: [result.move.action], probs: [1] };
  const engineIteration = Number(result.engine?.iteration ?? 0) || 0;
  return {
    candidate,
    record: {
      source: "alphazero",
      state: cloneState(state),
      side: state.turn,
      action: Number(result.move.action),
      actions: target.actions.map(Number),
      probs: target.probs.map(Number),
      engineIteration
    },
    engineIteration
  };
}

function chooseEvolutionMove(state, model, teacherMode, teacherRandomRate) {
  // Temporary arena-only speed knob: the browser teacher can keep using its
  // full evolving search in the app, while long AlphaZero sparring runs may use
  // the lighter built-in level to produce more games per hour. This should be
  // easy to remove when AlphaZero no longer needs accelerated teacher data.
  // The "mixed" mode is a curriculum scaffold for producing actual win/loss
  // conversions instead of only max-ply draws: most moves use fast teacher
  // search, while a controlled fraction are random legal moves.
  let level = teacherMode === "fast" || teacherMode === "random" ? teacherMode : "evolve";
  if (teacherMode === "mixed") {
    level = Math.random() < teacherRandomRate ? "random" : "fast";
  }
  const candidate = chooseAiMove(state, {
    level,
    model
  });
  if (!candidate) return null;
  const action = actionId(candidate.move.from, candidate.move.to);
  return {
    candidate,
    record: {
      source: level === "random" ? "evolution-random" : level === "fast" ? "evolution-fast" : "evolution",
      state: cloneState(state),
      side: state.turn,
      action,
      actions: [action],
      probs: [1]
    }
  };
}

async function postGame(receiverUrl, payload) {
  const body = JSON.stringify(payload);
  for (let attempt = 0; attempt < 8; attempt += 1) {
    const response = await fetch(`${receiverUrl}/arena-game`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body
    });
    if (response.ok) return response.json();
    if (response.status !== 429 || attempt === 7) {
      throw new Error(`arena receiver HTTP ${response.status}`);
    }
    await new Promise((resolve) => setTimeout(resolve, 250 * (attempt + 1)));
  }
  throw new Error("arena receiver retry exhausted");
}

async function playGame(options, gameIndex, model) {
  let state = createInitialState();
  const alphaZeroSide = gameIndex % 2 === 0 ? "red" : "green";
  const teacherSide = alphaZeroSide === "red" ? "green" : "red";
  // Temporary training scaffold: this handicap only weakens the browser teacher
  // inside AlphaZero arena games. It does not change the browser model, app UI,
  // self-training data, or the real game rules, so it can be removed later when
  // AlphaZero no longer needs easier teacher targets.
  const teacherHandicapRemoved = applyTeacherHandicap(state, teacherSide, options.teacherHandicap);
  const records = [];
  const engineIterations = new Set();
  for (let ply = 0; ply < options.maxPlies && !state.winner; ply += 1) {
    const temperature = ply < 16 ? options.openingTemperature : options.temperature;
    const chosen =
      state.turn === alphaZeroSide
        ? await chooseAlphaZeroMove(state, options.engineUrl, temperature)
        : chooseEvolutionMove(state, model, options.teacherMode, options.teacherRandomRate);
    if (!chosen) {
      state.winner = "draw";
      break;
    }
    if (chosen.engineIteration) engineIterations.add(chosen.engineIteration);
    records.push(chosen.record);
    state = applyCandidate(state, chosen.candidate);
  }
  const winner = state.winner ?? "draw";
  const payload = {
    id: `${Date.now()}-${gameIndex}`,
    gameIndex,
    alphaZeroSide,
    teacherHandicap: options.teacherHandicapLabel,
    teacherHandicapRemoved,
    winner,
    plies: state.moveLog?.length ?? records.length,
    engineIterations: [...engineIterations].sort((a, b) => a - b),
    records
  };
  if (options.receiverUrl) {
    await postGame(options.receiverUrl, payload);
  }
  return payload;
}

async function main() {
  const args = parseArgs(process.argv);
  const options = {
    engineUrl: args.engineUrl ?? "http://127.0.0.1:8765",
    receiverUrl: normalizeOptionalUrl(args.receiverUrl, "http://127.0.0.1:8792"),
    modelPath: args.model ?? "alphazero/live_evolution_model.json",
    minutes: Number(args.minutes ?? 240),
    maxGames: Number(args.games ?? 1000000),
    maxPlies: Number(args.maxPlies ?? 720),
    temperature: Number(args.temperature ?? 0.04),
    openingTemperature: Number(args.openingTemperature ?? 0.25),
    modelRefreshGames: Number(args.modelRefreshGames ?? args["model-refresh-games"] ?? 8),
    parallelGames: Math.max(1, Number(args.parallelGames ?? args["parallel-games"] ?? args.parallel ?? 1)),
    teacherMode: String(args.teacherMode ?? args["teacher-mode"] ?? "evolve").trim().toLowerCase(),
    teacherRandomRate: Math.max(0, Math.min(1, Number(args.teacherRandomRate ?? args["teacher-random-rate"] ?? 0.35))),
    teacherHandicap: parseTeacherHandicap(args.teacherHandicap ?? args["teacher-handicap"]),
    teacherHandicapLabel: String(args.teacherHandicap ?? args["teacher-handicap"] ?? DEFAULT_TEACHER_HANDICAP)
  };
  const deadline = Date.now() + options.minutes * 60 * 1000;
  let redWins = 0;
  let greenWins = 0;
  let draws = 0;
  let completed = 0;
  let nextGameIndex = 0;

  function takeGameIndex() {
    if (nextGameIndex >= options.maxGames || Date.now() >= deadline) return null;
    const gameIndex = nextGameIndex;
    nextGameIndex += 1;
    return gameIndex;
  }

  async function runWorker(workerIndex) {
    let model = loadModel(options.modelPath);
    while (Date.now() < deadline) {
      const gameIndex = takeGameIndex();
      if (gameIndex === null) break;
      if (gameIndex % options.modelRefreshGames === 0) {
        model = loadModel(options.modelPath);
      }
      const game = await playGame(options, gameIndex, model);
      if (game.winner === "red") redWins += 1;
      else if (game.winner === "green") greenWins += 1;
      else draws += 1;
      completed += 1;
      console.log(JSON.stringify({
        game: completed,
        gameIndex,
        worker: workerIndex,
        parallelGames: options.parallelGames,
        alphaZeroSide: game.alphaZeroSide,
        teacherMode: options.teacherMode,
        teacherRandomRate: options.teacherRandomRate,
        teacherHandicap: game.teacherHandicap,
        teacherHandicapRemoved: game.teacherHandicapRemoved,
        winner: game.winner,
        plies: game.plies,
        records: game.records.length,
        engineIterations: game.engineIterations,
        redWins,
        greenWins,
        draws
      }));
    }
  }

  await Promise.all(Array.from({ length: options.parallelGames }, (_, index) => runWorker(index + 1)));
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
