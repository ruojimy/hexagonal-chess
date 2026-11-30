import fs from "node:fs";
import {
  applyMoveToState,
  cloneState,
  createInitialState,
  getLegalMoves,
  isKingInCheck,
  promotePawn
} from "../../src/game.js";
import { analyzeAiMoves, chooseAiMove, loadEvolutionModel } from "../../src/ai.js";

const BOARD_SIZE = 10;
const PIECE_VALUES = {
  king: 0,
  queen: 9,
  rook: 6,
  bishop: 3,
  knight: 3,
  advisor: 3,
  pawn: 1
};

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

function randomLegalCandidate(state) {
  const candidates = [];
  for (const piece of state.pieces) {
    if (piece.side !== state.turn) continue;
    for (const move of getLegalMoves(piece, state)) {
      candidates.push({ piece, move });
    }
  }
  if (candidates.length === 0) return null;
  return candidates[Math.floor(Math.random() * candidates.length)];
}

function legalCandidates(state) {
  const candidates = [];
  for (const piece of state.pieces) {
    if (piece.side !== state.turn) continue;
    for (const move of getLegalMoves(piece, state)) {
      candidates.push({ piece, move });
    }
  }
  return candidates;
}

function pieceById(state, id) {
  return state.pieces.find((piece) => piece.id === id) ?? null;
}

function centerScore(cell) {
  return 1 - Math.min(1, (Math.abs(cell.c - 5.5) + Math.abs(cell.r - 5.5)) / 9);
}

function chooseHeuristicMove(state) {
  const candidates = legalCandidates(state);
  if (candidates.length === 0) return null;
  let best = null;
  let bestScore = -Infinity;
  for (const candidate of candidates) {
    const movingValue = PIECE_VALUES[candidate.piece.type] ?? 0;
    const captured =
      pieceById(state, candidate.move.captureId) ??
      pieceById(state, candidate.move.enPassantCaptureId);
    let score = Math.random() * 0.08;
    if (captured) {
      score += (PIECE_VALUES[captured.type] ?? 0) * 2.2 - movingValue * 0.12;
    }
    if (candidate.move.castle) score += 0.8;
    if (candidate.move.rescue) score += 0.7;
    if (candidate.move.special) score += 0.25;
    if (candidate.piece.type === "pawn") {
      const dir = candidate.piece.side === "red" ? 1 : -1;
      score += (candidate.move.to.r - candidate.move.from.r) * dir * 0.18;
      if ((candidate.piece.side === "red" && candidate.move.to.r >= 6) ||
          (candidate.piece.side === "green" && candidate.move.to.r <= 5)) {
        score += 0.35;
      }
      if ((candidate.piece.side === "red" && candidate.move.to.r === 10) ||
          (candidate.piece.side === "green" && candidate.move.to.r === 1)) {
        score += 8;
      }
    }
    score += centerScore(candidate.move.to) * 0.35;
    if (candidate.piece.type === "king" && !candidate.move.castle && !candidate.move.rescue) {
      score -= 0.4;
    }
    try {
      const next = applyCandidate(state, candidate);
      if (next.winner === candidate.piece.side) score += 100;
      if (!next.winner && isKingInCheck(next.turn, next)) score += 1.5;
    } catch {
      score -= 100;
    }
    if (score > bestScore) {
      bestScore = score;
      best = candidate;
    }
  }
  return best;
}

function chooseTeacherMove(state, model, options) {
  if (options.randomOpeningPlies > 0 && (state.moveLog?.length ?? 0) < options.randomOpeningPlies) {
    return randomLegalCandidate(state);
  }
  if (options.teacherMode === "heuristic") {
    return chooseHeuristicMove(state);
  }
  if (options.analysisTimeMs > 0) {
    const analysis = analyzeAiMoves(state, {
      level: options.level,
      model,
      limit: 1,
      maxDepth: options.analysisDepth,
      nodeBudget: options.analysisNodeBudget,
      timeMs: options.analysisTimeMs,
      qDepth: 1,
      rootSearchLimit: options.analysisRootLimit,
      searchBranchLimit: options.analysisBranchLimit
    });
    if (analysis[0]) return analysis[0];
  }
  const level = Math.random() < options.randomRate ? "random" : options.level;
  return chooseAiMove(state, {
    level,
    model
  });
}

function writeRecord(fd, record) {
  fs.writeSync(fd, `${JSON.stringify(record)}\n`, null, "utf-8");
}

async function main() {
  const args = parseArgs(process.argv);
  const options = {
    games: Math.max(1, Number(args.games ?? 100)),
    maxPlies: Math.max(1, Number(args.maxPlies ?? args["max-plies"] ?? 140)),
    level: String(args.level ?? "fast").trim(),
    teacherMode: String(args.teacherMode ?? args["teacher-mode"] ?? "analysis").trim().toLowerCase(),
    modelPath: String(args.model ?? "alphazero/live_evolution_model.json"),
    outPath: String(args.out ?? "alphazero/teacher_data/teacher_policy.jsonl"),
    randomRate: Math.max(0, Math.min(1, Number(args.randomRate ?? args["random-rate"] ?? 0))),
    randomOpeningPlies: Math.max(0, Number(args.randomOpeningPlies ?? args["random-opening-plies"] ?? 0)),
    analysisTimeMs: Math.max(0, Number(args.analysisTimeMs ?? args["analysis-time-ms"] ?? 0)),
    analysisDepth: Math.max(1, Number(args.analysisDepth ?? args["analysis-depth"] ?? 1)),
    analysisNodeBudget: Math.max(500, Number(args.analysisNodeBudget ?? args["analysis-node-budget"] ?? 2000)),
    analysisRootLimit: Math.max(6, Number(args.analysisRootLimit ?? args["analysis-root-limit"] ?? 10)),
    analysisBranchLimit: Math.max(4, Number(args.analysisBranchLimit ?? args["analysis-branch-limit"] ?? 8)),
    append: Boolean(args.append)
  };
  fs.mkdirSync(options.outPath.split(/[\\/]/).slice(0, -1).join("/") || ".", { recursive: true });
  const fd = fs.openSync(options.outPath, options.append ? "a" : "w");
  const model = loadModel(options.modelPath);
  let samples = 0;
  let redWins = 0;
  let greenWins = 0;
  let draws = 0;

  for (let gameIndex = 0; gameIndex < options.games; gameIndex += 1) {
    let state = createInitialState();
    let plies = 0;
    while (!state.winner && plies < options.maxPlies) {
      const candidate = chooseTeacherMove(state, model, options);
      if (!candidate) {
        state.winner = "draw";
        break;
      }
      const action = actionId(candidate.move.from, candidate.move.to);
      writeRecord(fd, {
        source: "teacher-distill",
        gameIndex,
        ply: plies,
        side: state.turn,
        action,
        state: cloneState(state)
      });
      samples += 1;
      state = applyCandidate(state, candidate);
      plies += 1;
    }
    const winner = state.winner ?? "draw";
    if (winner === "red") redWins += 1;
    else if (winner === "green") greenWins += 1;
    else draws += 1;
    console.log(JSON.stringify({
      game: gameIndex + 1,
      samples,
      plies,
      winner,
      redWins,
      greenWins,
      draws
    }));
  }

  fs.closeSync(fd);
  console.log(JSON.stringify({
    done: true,
    out: options.outPath,
    games: options.games,
    samples,
    redWins,
    greenWins,
    draws
  }));
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
