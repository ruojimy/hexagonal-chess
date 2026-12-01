import {
  BOARD_SIZE,
  PIECES,
  SIDES,
  VARIANTS,
  applyMoveToState,
  cloneState,
  coordKey,
  createDarkRevealState,
  createInitialState,
  createStateFromPieces,
  effectivePieceType,
  getLegalMoves,
  getPieceAt,
  getPieceById,
  isKingInCheck,
  promotePawn
} from "./game.js?v=20260828-evolution-v24";
import {
  applyTuningTournamentResults,
  analyzeAiMoves,
  chooseAiMove,
  clearEvolutionModel,
  getEvolutionSummary,
  getEvolutionTrainingConfig,
  getLegalCandidates,
  capturedPiece,
  loadEvolutionModel,
  saveEvolutionModel
} from "./ai.js?v=20260828-evolution-v24";
const EVOLUTION_TRAINING_CONFIG = getEvolutionTrainingConfig();
const HEX_SIZE = 31;
const HEX_H = Math.sqrt(3) * HEX_SIZE;
const BOARD_PAD = 10;
const BOARD_W = HEX_SIZE * 15.55;
const BOARD_H = HEX_H * 10.7;
const PROMOTION_TYPES = ["queen", "rook", "bishop", "knight", "advisor"];
const ENEMY_PROMOTION_TYPES = [...PROMOTION_TYPES, "pawn"];
const SETUP_TYPES = ["king", "queen", "rook", "bishop", "knight", "advisor", "pawn"];
const RULE_VERSION = "dark-reveal-a11-20260615";
const DEBUG_STATE_ID = "hex-debug-state";
const GAME_SESSION_STORAGE_KEY = "hex-chess-session-v1";
const DEFAULT_EVOLUTION_PARALLEL_GAMES = 6;
const MIN_EVOLUTION_PARALLEL_GAMES = 1;
const MAX_EVOLUTION_PARALLEL_GAMES = 24;
const DEBUG_SELECT_ID = "hex-debug-select";
const ALPHAZERO_ENGINE_URL = "http://127.0.0.1:8765";
const EVOLUTION_TEACHER_LOCAL_URL = "/api/evolution-teacher";
const EVOLUTION_TEACHER_RECEIVER_URL = "http://127.0.0.1:8791/evolution-teacher";
const EVOLUTION_BACKGROUND_URL = "/api/evolution-background";

const startupSession = createStartupSession();
let state = startupSession.state;
let snapshots = startupSession.snapshots;
let timeline = startupSession.timeline;
let appMode = startupSession.appMode;
let reviewIndex = startupSession.reviewIndex;
let setupTool = {
  side: "red",
  type: "pawn",
  erase: false,
  pawnCanTriple: true
};
let setupId = 1;
let showCoords = Boolean(startupSession.showCoords);
let aiConfig = startupSession.aiConfig ?? {
  red: false,
  green: false,
  level: "fast",
  paused: false,
  training: false
};
let aiThinking = false;
let aiTimer = null;
let aiEpoch = 0;
function playingModel(variant) {
  const model = loadEvolutionModel(undefined, variant);
  const champion = window.hexClub?.champion(variant);
  if (champion) {
    model.champion = champion;
    model.weights = champion.weights;
    model.tuning.generation = champion.generation;
  }
  return model;
}
let evolutionModel = playingModel(state.variant ?? VARIANTS.classic);
if (window.hexClub) aiConfig.training = false;
let evolutionParallelGames = startupSession.evolutionParallelGames;
let evolutionWorkers = window.hexClub ? [] : createEvolutionWorkerPool(evolutionParallelGames);
let evolutionJobId = 1;
let evolutionActiveJobs = 0;
let evolutionTimer = null;
let evolutionWatchdogTimer = null;
let evolutionLastProgressAt = Date.now();
let evolutionExportStatus = "";
let serverEvolution = {
  enabled: false,
  unavailable: false,
  polling: false,
  timer: null,
  status: null
};
let tuningTournamentId = 1;
let activeTuningTournament = null;
let reviewAiAnalysisCache = {
  key: "",
  moves: [],
  error: ""
};

const root = document.getElementById("root");

function hexCenter(c, r) {
  return {
    x: HEX_SIZE + (c - 1) * HEX_SIZE * 1.5,
    y: HEX_H * 0.95 + (BOARD_SIZE - r) * HEX_H + (c % 2 === 0 ? -HEX_H / 2 : 0)
  };
}

function hexPoints(x, y) {
  const points = [];
  for (let i = 0; i < 6; i += 1) {
    const angle = (Math.PI / 180) * (60 * i);
    points.push(`${x + HEX_SIZE * Math.cos(angle)},${y + HEX_SIZE * Math.sin(angle)}`);
  }
  return points.join(" ");
}

function tileTone(c, r) {
  const cycle = r % 3;
  if (c % 2 === 1) {
    if (cycle === 1) return 2;
    if (cycle === 2) return 1;
    return 0;
  }
  if (cycle === 1) return 0;
  if (cycle === 2) return 2;
  return 1;
}

function getSelection() {
  const boardState = getBoardState();
  const selected =
    appMode === "play" && !isAiControlled(boardState.turn) && boardState.selectedId
      ? getPieceById(boardState.pieces, boardState.selectedId)
      : null;
  const legalMoves = selected ? getLegalMoves(selected, boardState) : [];
  const legalByKey = new Map(
    legalMoves
      .filter((move) => !move.castle)
      .map((move) => [coordKey(move.to.c, move.to.r), move])
  );
  for (const move of legalMoves) {
    if (!move.castle || !move.rookId) continue;
    const rook = getPieceById(boardState.pieces, move.rookId);
    if (rook) legalByKey.set(coordKey(rook.c, rook.r), move);
  }
  return { selected, legalMoves, legalByKey };
}

function getBoardState() {
  return appMode === "review" ? timeline[reviewIndex] ?? state : state;
}

function createStartupState() {
  const debugState = new URLSearchParams(window.location.search).get("debugState");
  const variant = new URLSearchParams(window.location.search).get("variant");
  if (!debugState) return variant === VARIANTS.darkReveal ? createDarkRevealState() : createInitialState();
  try {
    return JSON.parse(decodeURIComponent(debugState));
  } catch {
    return variant === VARIANTS.darkReveal ? createDarkRevealState() : createInitialState();
  }
}

function createStartupSession() {
  const explicitState = new URLSearchParams(window.location.search).get("debugState");
  const explicitVariant = new URLSearchParams(window.location.search).get("variant");
  if (explicitState || explicitVariant === VARIANTS.darkReveal) {
    const nextState = createStartupState();
    return {
      state: nextState,
      snapshots: [],
      timeline: [cloneState(nextState)],
      appMode: "play",
      reviewIndex: 0,
      aiConfig: null,
      evolutionParallelGames: DEFAULT_EVOLUTION_PARALLEL_GAMES,
      showCoords: false
    };
  }
  const saved = loadGameSession();
  if (saved) return saved;
  const nextState = createInitialState();
  return {
    state: nextState,
    snapshots: [],
    timeline: [cloneState(nextState)],
    appMode: "play",
    reviewIndex: 0,
    aiConfig: null,
    evolutionParallelGames: DEFAULT_EVOLUTION_PARALLEL_GAMES,
    showCoords: false
  };
}

function loadGameSession() {
  try {
    const raw = localStorage.getItem(GAME_SESSION_STORAGE_KEY);
    if (!raw) return null;
    const saved = JSON.parse(raw);
    if (saved?.version !== 1 || !saved.state?.pieces?.length) return null;
    const savedTimeline = Array.isArray(saved.timeline) && saved.timeline.length
      ? saved.timeline.filter((item) => item?.pieces?.length)
      : [cloneState(saved.state)];
    const savedSnapshots = Array.isArray(saved.snapshots)
      ? saved.snapshots.filter((item) => item?.pieces?.length)
      : [];
    const nextReviewIndex = Math.max(0, Math.min(savedTimeline.length - 1, Math.trunc(Number(saved.reviewIndex) || 0)));
    return {
      state: saved.state,
      snapshots: savedSnapshots.slice(-80),
      timeline: savedTimeline.slice(-160),
      appMode: ["play", "setup", "review"].includes(saved.appMode) ? saved.appMode : "play",
      reviewIndex: nextReviewIndex,
      aiConfig: normalizeSavedAiConfig(saved.aiConfig),
      evolutionParallelGames: Math.max(
        MIN_EVOLUTION_PARALLEL_GAMES,
        Math.min(MAX_EVOLUTION_PARALLEL_GAMES, Math.trunc(Number(saved.evolutionParallelGames) || DEFAULT_EVOLUTION_PARALLEL_GAMES))
      ),
      showCoords: Boolean(saved.showCoords)
    };
  } catch {
    return null;
  }
}

function normalizeSavedAiConfig(saved = {}) {
  return {
    red: Boolean(saved.red),
    green: Boolean(saved.green),
    level: ["random", "fast", "strong", "evolve", "alphazero"].includes(saved.level) ? saved.level : "fast",
    paused: Boolean(saved.paused),
    training: Boolean(saved.training)
  };
}

function saveGameSession() {
  const currentState = compactSessionState(state, { keepRepetition: true });
  const attempts = [
    { timelineLimit: 120, snapshotsLimit: 40, keepTimelineRepetition: false },
    { timelineLimit: 60, snapshotsLimit: 20, keepTimelineRepetition: false },
    { timelineLimit: 24, snapshotsLimit: 8, keepTimelineRepetition: false },
    { timelineLimit: 1, snapshotsLimit: 0, keepTimelineRepetition: false }
  ];

  for (const attempt of attempts) {
    try {
      const safeTimeline = timeline
        .slice(-attempt.timelineLimit)
        .map((item) => compactSessionState(item, { keepRepetition: attempt.keepTimelineRepetition }));
      const safeSnapshots = snapshots
        .slice(-attempt.snapshotsLimit)
        .map((item) => compactSessionState(item, { keepRepetition: false }));
      localStorage.setItem(GAME_SESSION_STORAGE_KEY, JSON.stringify({
        version: 1,
        savedAt: new Date().toISOString(),
        ruleVersion: RULE_VERSION,
        state: currentState,
        snapshots: safeSnapshots,
        timeline: safeTimeline.length ? safeTimeline : [compactSessionState(currentState, { keepRepetition: false })],
        appMode,
        reviewIndex: Math.max(0, Math.min(safeTimeline.length - 1, reviewIndex)),
        aiConfig,
        evolutionParallelGames,
        showCoords,
        compact: true
      }));
      return;
    } catch {
      // Try a smaller session payload below.
    }
  }
}

function compactSessionState(source, options = {}) {
  const keepRepetition = Boolean(options.keepRepetition);
  return {
    ...source,
    pieces: source.pieces.map((piece) => ({ ...piece })),
    moveLog: (source.moveLog ?? []).map((move) => ({
      ...move,
      from: move.from ? { ...move.from } : move.from,
      to: move.to ? { ...move.to } : move.to
    })),
    captured: (source.captured ?? []).map((piece) => ({ ...piece })),
    enPassant: source.enPassant ? { ...source.enPassant } : null,
    pendingPromotion: source.pendingPromotion ? { ...source.pendingPromotion } : null,
    halfmoveClock: source.halfmoveClock ?? 0,
    repetition: keepRepetition && source.repetition ? { ...source.repetition } : {},
    variant: source.variant ?? VARIANTS.classic,
    darkReveal: source.darkReveal
      ? {
          royal: {
            red: { darkKingCaptured: Boolean(source.darkReveal?.royal?.red?.darkKingCaptured) },
            green: { darkKingCaptured: Boolean(source.darkReveal?.royal?.green?.darkKingCaptured) }
          }
        }
      : null
  };
}

function render() {
  const boardState = getBoardState();
  const { selected, legalMoves, legalByKey } = getSelection();
  const checked = appMode === "play" && isKingInCheck(boardState.turn, boardState);
  root.innerHTML = `
    <main class="app-shell">
      <section class="game-stage">
        <div class="topbar">
          <div>
            <h1>\u516d\u8fb9\u5f62\u56fd\u9645\u8c61\u68cb</h1>
            <p>${escapeHtml(boardState.status)} \u00b7 ${variantLabel(boardState)}<span class="rule-version"> \u00b7 \u89c4\u5219\u7248\u672c ${RULE_VERSION}</span></p>
          </div>
          <div class="turn-chip ${boardState.turn}">
            <span class="icon">&#9679;</span>
            ${renderModeLabel(boardState)}
          </div>
        </div>

        <div class="board-shell">
          <svg class="board" viewBox="${-BOARD_PAD} ${-BOARD_PAD} ${BOARD_W + BOARD_PAD * 2} ${BOARD_H + BOARD_PAD * 2}" role="img" aria-label="\u516d\u8fb9\u5f62\u56fd\u9645\u8c61\u68cb\u68cb\u76d8">
            ${renderBoard(boardState, selected, legalByKey, checked)}
          </svg>
        </div>
      </section>

      <aside class="side-panel">
        <section class="panel-section status-section">
          <div class="section-title">\u5bf9\u5c40\u72b6\u6001</div>
          <div class="status-card ${checked ? "danger" : ""}">
            <span class="icon">${checked ? "!" : "i"}</span>
            <span>${escapeHtml(boardState.status)}</span>
          </div>
          <div class="selection-line">
            ${
              selected
                ? `\u5df2\u9009\uff1a${renderPiecePlainName(selected)} (${selected.c},${selected.r})\uff0c\u5408\u6cd5\u8d70\u6cd5 ${legalMoves.length}`
                : "\u70b9\u51fb\u5df1\u65b9\u68cb\u5b50\u67e5\u770b\u5408\u6cd5\u8d70\u6cd5"
            }
          </div>
          ${selected ? renderLegalMoveList(legalMoves) : ""}
        </section>

        ${renderModeControls()}

        <section class="panel-section controls">
          ${renderActiveControls()}
        </section>

        ${appMode === "review" ? renderReviewAiAnalysis(boardState) : ""}

        <section class="panel-section">
          <div class="section-title">\u88ab\u5403\u68cb\u5b50</div>
          ${renderCaptured(boardState)}
        </section>

        <section class="panel-section history">
          <div class="section-title">\u884c\u68cb\u8bb0\u5f55</div>
          <div class="move-list">
            ${renderMoveLog(boardState)}
          </div>
        </section>

      </aside>

      ${appMode === "play" && state.pendingPromotion && !isAiControlled(state.pendingPromotion.side) ? renderPromotion() : ""}
    </main>
  `;
  publishDebugState();
  saveGameSession();
  queueAiTurn();
  queueEvolutionTraining();
}

function renderModeLabel(boardState) {
  if (appMode === "setup") return "\u6446\u5b50\u6a21\u5f0f";
  if (appMode === "review") return `\u590d\u76d8 ${reviewIndex + 1}/${timeline.length}`;
  if (aiThinking && isAiControlled(boardState.turn)) return `${SIDES[boardState.turn].name}AI`;
  if (isAiControlled(boardState.turn)) return `${SIDES[boardState.turn].name}AI`;
  return SIDES[boardState.turn].name;
}

function renderModeControls() {
  return `
    <section class="panel-section mode-controls">
      <div class="section-title">\u6a21\u5f0f</div>
      <div class="segmented">
        <button data-action="mode-play" class="${appMode === "play" ? "active" : ""}">\u5bf9\u5c40</button>
        <button data-action="mode-setup" class="${appMode === "setup" ? "active" : ""}">\u6446\u5b50</button>
        <button data-action="mode-review" class="${appMode === "review" ? "active" : ""}" ${timeline.length <= 1 ? "disabled" : ""}>\u590d\u76d8</button>
      </div>
    </section>
  `;
}

function renderActiveControls() {
  if (appMode === "setup") return renderSetupControls();
  if (appMode === "review") return renderReviewControls();
  return renderPlayControls();
}

function renderPlayControls() {
  return `
    <button data-action="undo" ${snapshots.length === 0 ? "disabled" : ""}>
      <span class="icon">&#8630;</span>
      \u6094\u4e00\u6b65
    </button>
    <button data-action="reset">
      <span class="icon">&#8635;</span>
      \u91cd\u65b0\u5f00\u59cb
    </button>
    <button data-action="classic-new" class="${state.variant !== VARIANTS.darkReveal ? "active" : ""}">
      \u666e\u901a\u65b0\u5c40
    </button>
    <button data-action="dark-reveal-new" class="${state.variant === VARIANTS.darkReveal ? "active" : ""}">
      \u63ed\u68cb\u65b0\u5c40
    </button>
    <button data-action="coords">
      <span class="icon">#</span>
      ${showCoords ? "\u9690\u85cf\u5750\u6807" : "\u663e\u793a\u5750\u6807"}
    </button>
    ${renderAiControls()}
  `;
}

function renderAiControls() {
  return `
    <div class="ai-tools">
      <div class="section-title">AI \u6a21\u5f0f</div>
      ${renderAiSideRow("red")}
      ${renderAiSideRow("green")}
      <div class="ai-level-row">
        <span class="ai-label">\u68cb\u529b</span>
        ${[
          ["random", "\u968f\u673a"],
          ["fast", "\u5feb\u901f"],
          ["strong", "\u8f83\u5f3a"],
          ["evolve", "\u81ea\u8fdb\u5316"],
          ["alphazero", "AlphaZero"]
        ].map(([level, label]) => `<button data-action="ai-level" data-level="${level}" class="${aiConfig.level === level ? "active" : ""}">${label}</button>`).join("")}
      </div>
      <div class="tool-row">
        <button data-action="ai-both" class="${aiConfig.red && aiConfig.green ? "active" : ""}">\u53cc AI</button>
        <button data-action="ai-human" class="${!aiConfig.red && !aiConfig.green ? "active" : ""}">\u53cc\u73a9\u5bb6</button>
        <button data-action="ai-pause" class="${aiConfig.paused ? "active" : ""}">${aiConfig.paused ? "\u7ee7\u7eed AI" : "\u6682\u505c AI"}</button>
      </div>
      <div class="tool-row evolution-action-row">
        <button data-action="evolve-toggle" class="${aiConfig.training ? "active" : ""}">${aiConfig.training ? "\u505c\u6b62\u81ea\u8bad+\u8c03\u53c2" : "\u5f00\u59cb\u81ea\u8bad+\u8c03\u53c2"}</button>
        <button data-action="evolve-probe-backend">\u68c0\u6d4b CPU/RTX</button>
        <button data-action="evolve-export-teacher" ${aiConfig.training || evolutionActiveJobs ? "disabled" : ""}>\u5bfc\u51faAZ\u6559\u5e08</button>
        <button data-action="evolve-clear">\u6e05\u7a7a\u5b66\u4e60</button>
      </div>
      <div class="evolution-parallel-row">
        <span class="ai-label">\u5e76\u884c\u5c40</span>
        <button data-action="evolve-parallel-step" data-delta="-1" ${evolutionActiveJobs || evolutionParallelGames <= MIN_EVOLUTION_PARALLEL_GAMES ? "disabled" : ""}>-</button>
        <input
          type="number"
          min="${MIN_EVOLUTION_PARALLEL_GAMES}"
          max="${MAX_EVOLUTION_PARALLEL_GAMES}"
          step="1"
          value="${evolutionParallelGames}"
          data-evolve-parallel-input="true"
          aria-label="\u81ea\u8bad\u5e76\u884c\u5c40\u6570"
          ${evolutionActiveJobs ? "disabled" : ""}
        />
        <button data-action="evolve-parallel-step" data-delta="1" ${evolutionActiveJobs || evolutionParallelGames >= MAX_EVOLUTION_PARALLEL_GAMES ? "disabled" : ""}>+</button>
      </div>
      <div class="ai-status-line">${escapeHtml(getAiStatusText())}</div>
      <div class="ai-status-line">${escapeHtml(getEvolutionStatusText())}</div>
      <div class="ai-status-line">${escapeHtml(getTuningStatusText())}</div>
      ${evolutionExportStatus ? `<div class="ai-status-line">${escapeHtml(evolutionExportStatus)}</div>` : ""}
    </div>
  `;
}

function renderAiSideRow(side) {
  return `
    <div class="ai-side-row">
      <span class="ai-label">${SIDES[side].name}</span>
      <button data-action="ai-side" data-side="${side}" data-role="human" class="${!aiConfig[side] ? "active" : ""}">\u73a9\u5bb6</button>
      <button data-action="ai-side" data-side="${side}" data-role="ai" class="${aiConfig[side] ? `active ${side}` : ""}">AI</button>
    </div>
  `;
}

function renderSetupControls() {
  return `
    <div class="setup-tools">
      <div class="tool-row">
        <button data-action="setup-side" data-side="red" class="${setupTool.side === "red" ? "active red" : ""}">\u7ea2\u65b9</button>
        <button data-action="setup-side" data-side="green" class="${setupTool.side === "green" ? "active green" : ""}">\u7eff\u65b9</button>
        <button data-action="setup-erase" class="${setupTool.erase ? "active" : ""}">\u79fb\u9664</button>
      </div>
      <div class="piece-picker">
        ${SETUP_TYPES.map((type) => `<button data-action="setup-type" data-type="${type}" class="${!setupTool.erase && setupTool.type === type ? `active ${setupTool.side}` : ""}" title="${PIECES[type]}">${PIECES[type]}</button>`).join("")}
      </div>
      <label class="setup-toggle">
        <input type="checkbox" data-action="setup-pawn-triple" ${setupTool.pawnCanTriple ? "checked" : ""} />
        \u65b0\u6446\u7684\u5175\u9996\u6b65\u53ef\u8d70 1 \u5230 3 \u683c
      </label>
      <div class="tool-row">
        <button data-action="setup-clear">\u6e05\u7a7a\u6446\u76d8</button>
        <button data-action="setup-start">\u5e94\u7528\u4e3a\u5bf9\u5c40</button>
        <button data-action="coords">
          <span class="icon">#</span>
          ${showCoords ? "\u9690\u85cf\u5750\u6807" : "\u663e\u793a\u5750\u6807"}
        </button>
      </div>
    </div>
  `;
}

function renderReviewControls() {
  return `
    <button data-action="review-first" ${reviewIndex <= 0 ? "disabled" : ""}>\u5f00\u5c40</button>
    <button data-action="review-prev" ${reviewIndex <= 0 ? "disabled" : ""}>\u4e0a\u4e00\u6b65</button>
    <button data-action="review-next" ${reviewIndex >= timeline.length - 1 ? "disabled" : ""}>\u4e0b\u4e00\u6b65</button>
    <button data-action="review-last" ${reviewIndex >= timeline.length - 1 ? "disabled" : ""}>\u6700\u65b0</button>
    <button data-action="review-exit">\u56de\u5230\u5bf9\u5c40</button>
    <button data-action="coords">
      <span class="icon">#</span>
      ${showCoords ? "\u9690\u85cf\u5750\u6807" : "\u663e\u793a\u5750\u6807"}
    </button>
  `;
}

function renderReviewAiAnalysis(boardState) {
  const summary = getEvolutionSummary(evolutionModel);
  const cacheKey = `${playableStateSignature(boardState)}|${summary.champion?.generation ?? 0}|${summary.champion?.updatedAt ?? ""}`;
  if (reviewAiAnalysisCache.key !== cacheKey) {
    try {
      reviewAiAnalysisCache = {
        key: cacheKey,
        moves: analyzeAiMoves(boardState, {
          level: "evolve",
          model: evolutionModel,
          limit: 10,
          maxDepth: 2,
          nodeBudget: 120000,
          timeMs: 8000,
          qDepth: 0,
          qBranchLimit: 4,
          rootStaticTimeMs: 150,
          rootStaticLimit: 8,
          rootSearchLimit: 6,
          searchBranchLimit: 4
        }),
        error: ""
      };
    } catch (error) {
      reviewAiAnalysisCache = {
        key: cacheKey,
        moves: [],
        error: error?.message ?? "\u5206\u6790\u5931\u8d25"
      };
    }
  }

  const moves = reviewAiAnalysisCache.moves;
  return `
    <section class="panel-section review-ai-panel">
      <div class="section-title">\u81ea\u8badAI\u63a8\u8350</div>
      <div class="review-ai-meta">
        ${SIDES[boardState.turn].name}\u884c\u68cb \u00b7 \u51a0\u519b\u7b2c ${summary.champion?.generation ?? summary.tuning?.generation ?? 0} \u4ee3
      </div>
      ${
        reviewAiAnalysisCache.error
          ? `<div class="empty">${escapeHtml(reviewAiAnalysisCache.error)}</div>`
          : moves.length
            ? `<div class="review-ai-list">${moves.map((candidate, index) => renderReviewAiMove(candidate, index)).join("")}</div>`
            : `<div class="empty">${boardState.winner ? "\u5bf9\u5c40\u5df2\u7ed3\u675f" : "\u65e0\u5408\u6cd5\u8d70\u6cd5"}</div>`
      }
    </section>
  `;
}

function renderReviewAiMove(candidate, index) {
  const piece = candidate.piece;
  const move = candidate.move;
  const tags = [];
  if (candidate.recommended) tags.push("\u9996\u9009");
  if (move.captureId || move.enPassantCaptureId) tags.push("\u5403\u5b50");
  if (move.castle) tags.push("\u6613\u4f4d");
  if (move.special) tags.push(move.special);
  if (piece.type === "pawn" && (move.to.r === 1 || move.to.r === 10)) tags.push("\u5347\u53d8");
  if (candidate.engine?.shallowFallback) tags.push("\u6d45\u641c\u56de\u9000");
  if (candidate.engine?.partialDepth && candidate.engine?.searched) tags.push(`\u672a\u6df1${candidate.engine?.requiredDepth ?? 2}`);
  if (candidate.engine?.checkThreatDepthBoost) tags.push("\u5c06\u519b\u52a0\u65f6");
  if (candidate.engine?.checkThreatExtended && candidate.engine?.searched && Number(candidate.engine?.depth ?? 0) >= 3) {
    tags.push("\u5c06\u519b\u5ef6\u4f38");
  }
  if (candidate.engine?.repetitionVariation?.avoided) tags.push("\u907f\u514d\u91cd\u590d");
  const staticReference = Boolean(candidate.engine && !candidate.engine.searched);
  const gap = Number(candidate.scoreGap) || 0;
  const gapText = staticReference ? "\u53c2\u8003" : index === 0 || gap === 0 ? "\u6700\u4f18" : `-${Math.abs(gap)}`;
  const staticDelta = Number(candidate.staticDelta ?? candidate.engine?.staticDelta ?? 0);
  const rootOrder = Number(candidate.rootOrderScore ?? candidate.engine?.rootOrderScore ?? candidate.orderScore ?? 0);
  const depth = Number(candidate.engine?.depth ?? 0);
  const depthText = staticReference ? "\u9759\u8bc4" : `\u6df1${depth}`;
  return `
    <div class="review-ai-move ${candidate.recommended ? "best" : ""}">
      <div class="review-ai-rank">${index + 1}</div>
      <div class="review-ai-main">
        <div class="review-ai-line">
          <span class="review-ai-piece ${piece.side}">${piece.hidden ? "\u6697" : PIECES[piece.type]}</span>
          <span>${renderPiecePlainName(piece)} (${piece.c},${piece.r}) \u2192 (${move.to.c},${move.to.r})</span>
        </div>
        <div class="review-ai-tags">${tags.map((tag) => `<span>${escapeHtml(tag)}</span>`).join("")}</div>
        <div class="review-ai-breakdown">
          <span>${depthText}</span>
          <span>\u9759${formatSignedScore(staticDelta)}</span>
          <span>\u6392${formatSignedScore(Math.round(rootOrder))}</span>
        </div>
      </div>
      <div class="review-ai-score">
        <strong>${formatSignedScore(candidate.searchScore)}</strong>
        <span>${gapText}</span>
      </div>
    </div>
  `;
}

function renderBoard(boardState, selected, legalByKey, checked) {
  let html = "";
  for (let c = 1; c <= BOARD_SIZE; c += 1) {
    for (let r = 1; r <= BOARD_SIZE; r += 1) {
      const center = hexCenter(c, r);
      const key = coordKey(c, r);
      const move = legalByKey.get(key);
      const piece = getPieceAt(boardState.pieces, c, r);
      const selectedHere = selected?.c === c && selected?.r === r;
      const tone = tileTone(c, r);
      const isKingCheck = piece?.type === "king" && !piece.hidden && piece.side === boardState.turn && checked;
      const points = hexPoints(center.x, center.y);
      html += `
        <g class="cell-group" data-cell="${c},${r}">
          <polygon
            points="${points}"
            class="hex tone-${tone} ${selectedHere ? "selected" : ""} ${move ? "legal" : ""} ${move?.captureId || move?.enPassantCaptureId ? "capture" : ""} ${isKingCheck ? "check" : ""}"
          ></polygon>
          ${selectedHere ? `<polygon class="selection-ring" points="${points}"></polygon>` : ""}
          ${showCoords ? `<text class="coord-label" x="${center.x}" y="${center.y + 20}">${c},${r}</text>` : ""}
          ${move && !move.captureId && !move.enPassantCaptureId ? `<circle class="move-dot" cx="${center.x}" cy="${center.y}" r="5"></circle>` : ""}
          ${move?.captureId || move?.enPassantCaptureId ? `<circle class="capture-ring" cx="${center.x}" cy="${center.y}" r="19"></circle>` : ""}
          ${piece ? renderPiece(piece, center) : ""}
        </g>
      `;
    }
  }
  return html;
}

function renderPiece(piece, center) {
  const label = piece.hidden ? "\u6697" : PIECES[piece.type];
  return `
    <g class="piece-token ${piece.side} ${piece.hidden ? "hidden" : ""}">
      <circle cx="${center.x}" cy="${center.y}" r="20"></circle>
      <text x="${center.x}" y="${center.y + 7}">${label}</text>
    </g>
  `;
}

function renderCaptured(boardState) {
  if (boardState.captured.length === 0) return `<div class="empty">\u6682\u65e0</div>`;
  if (boardState.variant === VARIANTS.darkReveal) {
    return `
      <div class="known-captures">
        ${renderKnownCapturedFor(boardState, "red")}
        ${renderKnownCapturedFor(boardState, "green")}
      </div>
    `;
  }
  return `
    <div class="captured-grid">
      ${boardState.captured.map((piece) => `<span class="${piece.side}">${PIECES[piece.type]}</span>`).join("")}
    </div>
  `;
}

function renderKnownCapturedFor(boardState, viewerSide) {
  const taken = boardState.captured.filter((piece) => piece.capturedBy === viewerSide);
  const lost = boardState.captured.filter((piece) => piece.side === viewerSide);
  return `
    <div class="known-capture-side">
      <div class="known-capture-title">${SIDES[viewerSide].name}\u5403\u5230</div>
      <div class="captured-grid">
        ${
          taken.length
            ? taken.map((piece) => renderTakenCapturedPiece(piece)).join("")
            : `<span class="empty-token">-</span>`
        }
      </div>
      <div class="known-capture-title muted">${SIDES[viewerSide].name}\u635f\u5931</div>
      <div class="captured-grid">
        ${
          lost.length
            ? lost.map((piece) => renderLostCapturedPiece(piece, viewerSide)).join("")
            : `<span class="empty-token">-</span>`
        }
      </div>
    </div>
  `;
}

function renderTakenCapturedPiece(piece) {
  const wasHidden = Boolean(piece.hiddenAtCapture);
  const label = PIECES[piece.type];
  return `<span class="${piece.side}" title="${escapeHtml(`${SIDES[piece.capturedBy].name}\u5403\u5230${SIDES[piece.side].name}${wasHidden ? "\u6697" : ""}${PIECES[piece.type]}`)}">${label}</span>`;
}

function renderLostCapturedPiece(piece, viewerSide) {
  const canSeeType = !piece.hiddenAtCapture;
  const label = canSeeType ? PIECES[piece.type] : "\u6697";
  return `<span class="${piece.side} ${canSeeType ? "" : "hidden-capture"}" title="${escapeHtml(captureKnowledgeTitle(piece, viewerSide, canSeeType))}">${label}</span>`;
}

function captureKnowledgeTitle(piece, viewerSide, canSeeType) {
  if (canSeeType) return `${SIDES[viewerSide].name}\u635f\u5931${PIECES[piece.type]}`;
  return `${SIDES[viewerSide].name}\u53ea\u77e5\u9053\u5df1\u65b9\u6697\u5b50\u88ab\u5403`;
}

function renderLegalMoveList(legalMoves) {
  if (legalMoves.length === 0) return `<div class="legal-move-list empty">\u65e0\u5408\u6cd5\u8d70\u6cd5</div>`;
  return `
    <div class="legal-move-list">
      ${legalMoves.map((move) => {
        const tags = [];
        if (move.enPassantCaptureId) tags.push("\u5403\u8fc7\u8def\u5175");
        if (move.captureId) tags.push("\u5403\u5b50");
        if (move.rescue) tags.push("\u5e94\u6025\u659c\u8d70");
        if (move.castle) tags.push(move.castle);
        if (move.special && !tags.includes(move.special)) tags.push(move.special);
        const promotionHint = move.to.r === 1 || move.to.r === 10 ? "\u5230\u8fbe\u5e95\u7ebf" : "";
        if (promotionHint) tags.push(promotionHint);
        return `<span class="${move.enPassantCaptureId ? "ep" : ""}">(${move.to.c},${move.to.r})${tags.length ? ` ${tags.join("/")}` : ""}</span>`;
      }).join("")}
    </div>
  `;
}

function renderPiecePlainName(piece) {
  if (!piece) return "";
  if (!piece.hidden) return `${SIDES[piece.side].name}${PIECES[piece.type]}`;
  return `${SIDES[piece.side].name}\u6697\u5b50\uff08${PIECES[effectivePieceType(piece)]}\u4f4d\uff09`;
}

function variantLabel(boardState) {
  return boardState.variant === VARIANTS.darkReveal ? "\u63ed\u68cb\u6a21\u5f0f" : "\u666e\u901a\u6a21\u5f0f";
}

function renderMoveLog(boardState) {
  if (boardState.moveLog.length === 0) return `<span class="empty">\u5c1a\u672a\u884c\u68cb</span>`;
  return boardState.moveLog.map((move) => `<div class="${move.side}">${escapeHtml(move.text)}</div>`).join("");
}

function renderPromotion() {
  const ownSide = state.pendingPromotion.side;
  const enemySide = ownSide === "red" ? "green" : "red";
  return `
    <div class="promotion-backdrop">
      <div class="promotion-dialog">
        <h2>\u9009\u62e9\u5347\u53d8</h2>
        <p>${state.pendingPromotion.via ? `${SIDES[state.pendingPromotion.side].name}${state.pendingPromotion.via}\u5e76\u5230\u8fbe\u5e95\u7ebf` : `${SIDES[state.pendingPromotion.side].name}\u5175\u5230\u8fbe\u5e95\u7ebf`}</p>
        <div class="promotion-section-title">\u5df1\u65b9\u975e\u738b\u68cb\u5b50</div>
        <div class="promotion-grid">
          ${PROMOTION_TYPES.map((type) => `<button class="${ownSide}" data-promote-side="${ownSide}" data-promote-type="${type}" title="${SIDES[ownSide].name}${PIECES[type]}">${PIECES[type]}</button>`).join("")}
        </div>
        <div class="promotion-section-title">\u654c\u65b9\u68cb\u5b50</div>
        <div class="promotion-grid enemy">
          ${ENEMY_PROMOTION_TYPES.map((type) => `<button class="${enemySide}" data-promote-side="${enemySide}" data-promote-type="${type}" title="${SIDES[enemySide].name}${PIECES[type]}">${PIECES[type]}</button>`).join("")}
        </div>
      </div>
    </div>
  `;
}

function selectCell(c, r) {
  if (appMode === "review") return;
  if (appMode === "setup") {
    setupCell(c, r);
    return;
  }
  if (state.pendingPromotion || state.winner || isAiControlled(state.turn) || aiThinking) return;
  const { selected, legalByKey } = getSelection();
  const move = legalByKey.get(coordKey(c, r));
  const piece = getPieceAt(state.pieces, c, r);

  if (selected && move) {
    snapshots.push(cloneState(state));
    state = applyMoveToState(state, selected, move);
    if (!state.pendingPromotion) appendTimeline();
    render();
    return;
  }

  if (piece?.side === state.turn) {
    state = { ...state, selectedId: piece.id };
  } else {
    state = { ...state, selectedId: null };
  }
  render();
}

function resetGame() {
  cancelAiTimer();
  state = state.variant === VARIANTS.darkReveal ? createDarkRevealState() : createInitialState();
  evolutionModel = playingModel(state.variant ?? VARIANTS.classic);
  if (state.variant !== VARIANTS.darkReveal) state = maybeApplyAiOpeningVariety(state);
  snapshots = [];
  timeline = [cloneState(state)];
  reviewIndex = 0;
  appMode = "play";
  render();
}

function startClassicGame() {
  cancelAiTimer();
  state = maybeApplyAiOpeningVariety(createInitialState());
  evolutionModel = playingModel(VARIANTS.classic);
  snapshots = [];
  timeline = [cloneState(state)];
  reviewIndex = 0;
  appMode = "play";
  replaceVariantUrl(VARIANTS.classic);
  render();
}

function startDarkRevealGame() {
  cancelAiTimer();
  state = createDarkRevealState();
  evolutionModel = playingModel(VARIANTS.darkReveal);
  snapshots = [];
  timeline = [cloneState(state)];
  reviewIndex = 0;
  appMode = "play";
  replaceVariantUrl(VARIANTS.darkReveal);
  render();
}

function replaceVariantUrl(variant) {
  if (!window.history?.replaceState) return;
  const url = new URL(window.location.href);
  url.searchParams.delete("debugState");
  if (variant === VARIANTS.darkReveal) {
    url.searchParams.set("variant", VARIANTS.darkReveal);
  } else {
    url.searchParams.delete("variant");
  }
  window.history.replaceState(null, "", `${url.pathname}${url.search}${url.hash}`);
}

function maybeApplyAiOpeningVariety(initialState) {
  if (!aiConfig.red || !aiConfig.green || aiConfig.level === "alphazero") return initialState;
  const centerCols = new Set([4, 5, 6, 7]);
  const candidates = getLegalCandidates(initialState, "red")
    .filter((candidate) => !capturedPiece(candidate, initialState) && ["pawn", "knight", "advisor"].includes(candidate.piece.type))
    .filter((candidate) => candidate.piece.type !== "pawn" || (centerCols.has(candidate.piece.c) && centerCols.has(candidate.move.to.c)));
  if (!candidates.length) return initialState;
  const pick = candidates[Math.floor(Math.random() * candidates.length)];
  let next = applyMoveToState(initialState, pick.piece, pick.move);
  if (next.pendingPromotion) {
    next = promotePawn(next, { side: "red", type: "queen" });
  }
  return next;
}

function isFreshOpeningState() {
  return appMode === "play" && !state.pendingPromotion && !state.winner && (state.moveLog?.length ?? 0) === 0;
}

function maybeResetForFreshAiDuel(previousConfig) {
  const becameAiDuel = aiConfig.red && aiConfig.green && (!previousConfig.red || !previousConfig.green);
  if (becameAiDuel && isFreshOpeningState()) resetGame();
}

function undo() {
  cancelAiTimer();
  const previous = snapshots.pop();
  if (!previous) return;
  state = previous;
  if (timeline.length > 1) timeline.pop();
  reviewIndex = Math.max(0, timeline.length - 1);
  appMode = "play";
  render();
}

function choosePromotion(side, type) {
  cancelAiTimer();
  state = promotePawn(state, { side, type });
  appendTimeline();
  render();
}

function appendTimeline() {
  timeline.push(cloneState(state));
  reviewIndex = timeline.length - 1;
}

function isAiControlled(side) {
  return Boolean(aiConfig[side]);
}

function shouldRunAi() {
  return !aiThinking && canContinueAiAction();
}

function canContinueAiAction() {
  if (appMode !== "play" || aiConfig.paused || state.winner) return false;
  if (state.pendingPromotion) return isAiControlled(state.pendingPromotion.side);
  return isAiControlled(state.turn);
}

function queueAiTurn() {
  if (!shouldRunAi() || aiTimer) return;
  aiTimer = window.setTimeout(runAiTurn, state.pendingPromotion ? 120 : 420);
}

function cancelAiTimer() {
  aiEpoch += 1;
  aiThinking = false;
  if (!aiTimer) return;
  window.clearTimeout(aiTimer);
  aiTimer = null;
}

function runAiTurn() {
  aiTimer = null;
  if (!shouldRunAi()) return;

  const epoch = aiEpoch;
  aiThinking = true;
  render();

  window.setTimeout(async () => {
    try {
      if (epoch !== aiEpoch || !canContinueAiAction()) return;
      if (state.pendingPromotion) {
        promoteAiPawn();
      } else {
        await makeAiMove(epoch);
      }
    } catch (error) {
      console.error(error);
      if (window.hexClub && epoch === aiEpoch) {
        aiConfig.paused = true;
        evolutionExportStatus = 'AI 已暂停 · ' + error.message;
      }
    } finally {
      if (epoch === aiEpoch) {
        aiThinking = false;
        render();
      }
    }
  }, 20);
}

async function makeAiMove(epoch) {
  const boardState = cloneState(state);
  const beforeKey = playableStateSignature(boardState);
  const candidate =
    aiConfig.level === "alphazero"
      ? await chooseLocalAlphaZeroMove(boardState)
      : aiConfig.level === "evolve"
        ? await chooseServerEvolutionMove(boardState)
      : chooseAiMove(boardState, {
          level: aiConfig.level,
          model: evolutionModel
        });
  if (!candidate || epoch !== aiEpoch || playableStateSignature(state) !== beforeKey) return;

  const livePiece = getPieceById(state.pieces, candidate.piece.id);
  const liveMove = livePiece
    ? getLegalMoves(livePiece, state).find((move) => sameMoveTarget(move, candidate.move))
    : null;
  if (!livePiece || !liveMove) return;

  snapshots.push(cloneState(state));
  state = applyMoveToState(state, livePiece, liveMove);
  if (state.pendingPromotion) {
    promoteAiPawn();
  } else {
    appendTimeline();
  }
}

function playableStateSignature(boardState) {
  const pieces = boardState.pieces
    .map((piece) => `${piece.id}:${piece.side}:${piece.type}:${piece.hidden ? 1 : 0}:${piece.moveType ?? "-"}:${piece.c}:${piece.r}:${piece.moved ? 1 : 0}:${piece.generated ? 1 : 0}`)
    .sort()
    .join("|");
  const promotion = boardState.pendingPromotion
    ? `${boardState.pendingPromotion.side}:${boardState.pendingPromotion.pieceId}`
    : "";
  return `${boardState.variant ?? VARIANTS.classic}|${boardState.turn}|${promotion}|${boardState.moveLog?.length ?? 0}|${pieces}`;
}

function sameMoveTarget(a, b) {
  if (!a || !b) return false;
  return (
    a.to?.c === b.to?.c &&
    a.to?.r === b.to?.r &&
    (a.captureId ?? null) === (b.captureId ?? null) &&
    (a.enPassantCaptureId ?? null) === (b.enPassantCaptureId ?? null) &&
    JSON.stringify(a.castle ?? null) === JSON.stringify(b.castle ?? null)
  );
}

async function chooseServerEvolutionMove(boardState) {
  if (window.hexClub) return resolveEngineMove(boardState, await window.hexClub.move('evolve', boardState, evolutionModel.champion.weights));
  const response = await window.fetch("/game/engine-move", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      state: boardState,
      weights: evolutionModel?.champion?.weights ?? evolutionModel?.weights,
      maxDepth: 4,
      timeMs: 2400,
      nodeBudget: 30000,
      qDepth: 3,
      qBranchLimit: 14,
      rootSearchLimit: 28,
      searchBranchLimit: 18,
      rootStaticLimit: 24,
      rootStaticTimeMs: 900
    })
  });
  if (!response.ok) throw new Error(`Evolution Alpha-Beta HTTP ${response.status}`);
  const result = await response.json();
  if (!result.move) throw new Error(result.error || "Evolution Alpha-Beta returned no move");
  return resolveEngineMove(boardState, result.move);
}

async function chooseLocalAlphaZeroMove(boardState) {
  if (window.hexClub) return resolveEngineMove(boardState, await window.hexClub.move('alphazero', boardState));
  const ply = boardState.moveLog?.length ?? 0;
  const temperature = ply < 16 ? 0.45 : ply < 40 ? 0.18 : 0.04;
  const response = await window.fetch(`${ALPHAZERO_ENGINE_URL}/move`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      state: boardState,
      temperature
    })
  });
  if (!response.ok) throw new Error(`AlphaZero engine HTTP ${response.status}`);
  const result = await response.json();
  if (!result.ok || !result.move) throw new Error(result.error || "AlphaZero engine returned no move");
  return resolveEngineMove(boardState, result.move);
}

function resolveEngineMove(boardState, engineMove) {
  const side = boardState.turn;
  for (const piece of boardState.pieces) {
    if (piece.side !== side) continue;
    if (engineMove.pieceId && piece.id !== engineMove.pieceId) continue;
    if (engineMove.from && (piece.c !== engineMove.from.c || piece.r !== engineMove.from.r)) continue;
    const move = getLegalMoves(piece, boardState).find(
      (candidate) => candidate.to.c === engineMove.to?.c && candidate.to.r === engineMove.to?.r
    );
    if (move) return { piece, move };
  }
  throw new Error("AlphaZero engine move is not legal in the browser state");
}

function promoteAiPawn() {
  if (!state.pendingPromotion) return;
  state = promotePawn(state, {
    side: state.pendingPromotion.side,
    type: "queen"
  });
  appendTimeline();
}

function getAiStatusText() {
  if (!aiConfig.red && !aiConfig.green) return "\u53cc\u65b9\u73a9\u5bb6";
  if (aiConfig.paused) return "AI \u5df2\u6682\u505c";
  if (aiThinking && (isAiControlled(state.turn) || isAiControlled(state.pendingPromotion?.side))) {
    const side = state.pendingPromotion?.side ?? state.turn;
    return `${SIDES[side].name} AI \u601d\u8003\u4e2d`;
  }
  const redRole = aiConfig.red ? "AI" : "\u73a9\u5bb6";
  const greenRole = aiConfig.green ? "AI" : "\u73a9\u5bb6";
  return `\u7ea2\u65b9 ${redRole} / \u7eff\u65b9 ${greenRole}`;
}

function getEvolutionStatusText() {
  const summary = getEvolutionSummary(evolutionModel);
  const training = aiConfig.training
    ? serverEvolution.enabled
      ? "\u670d\u52a1\u7aef\u81ea\u8bad+\u8c03\u53c2\u4e2d"
      : "\u81ea\u8bad+\u8c03\u53c2\u4e2d"
    : "\u81ea\u8bad\u505c\u6b62";
  const serverRunning = serverEvolution.enabled && serverEvolution.status
    ? ` / \u670d\u52a1\u7aef${serverEvolution.status.active ? "\u8fd0\u884c" : serverEvolution.status.queued ? "\u6392\u961f" : "\u5f85\u547d"} / \u6279\u6b21${serverEvolution.status.batches ?? 0}`
    : "";
  const running = evolutionActiveJobs ? ` / ${evolutionActiveJobs} \u7ebf\u7a0b\u8fd0\u884c` : serverRunning;
  const quality = summary.trainingStats?.samples
    ? ` / \u6837\u672c\u8d28 ${formatPercent((summary.trainingStats.qualitySum || 0) / Math.max(1, summary.trainingStats.samples))}`
    : "";
  const compute = getEvolutionComputeBackendText();
  return `${training} \u00b7 ${evolutionParallelGames} \u76d8\u5e76\u884c${running}${compute} / \u6bcf\u7ebf\u7a0b${getEvolutionTrainingSteps()}\u624b / ${summary.games} \u5c40 / ${summary.plies} \u624b / ${summary.states} \u5c40\u9762 / ${summary.moves} \u8d70\u6cd5${quality}`;
}

function getEvolutionComputeBackendText() {
  const backend = serverEvolution.status?.computeBackend;
  if (!serverEvolution.enabled || !backend) return " / \u6d4f\u89c8\u5668 CPU \u56de\u9000";
  if (backend.state === "probing") return " / \u6b63\u5728\u6821\u9a8c RTX \u53f6\u8282\u6838";
  const gpu = backend.gpuLeafBatch;
  const search = backend.searchState;
  const searchSpeedup = Number(search?.speedup);
  const searchText = search?.makeUnmakeEnabled
    ? ` / make/unmake 已启用${Number.isFinite(searchSpeedup) ? ` x${searchSpeedup.toFixed(2)}` : ""}`
    : search?.makeUnmakeAvailable
      ? ` / clone 搜索（make/unmake${search?.equivalent ? "等价但未过吞吐门" : "守门未过"}）`
      : "";
  if (gpu?.verified && gpu?.eligible) {
    const speedup = Number(gpu.speedup);
    const speed = Number.isFinite(speedup) ? ` x${speedup.toFixed(2)}` : "";
    if (gpu.active) {
      const rows = Number(gpu.replayRows) || 0;
      const pool = Number(gpu.poolSize) || 0;
      return ` / CPU Alpha-Beta + RTX ΦWᵀ预筛${speed}（${rows}叶/${pool}候选）${searchText}`;
    }
    const replay = serverEvolution.status?.leafReplay;
    const warming = gpu.reason === "warming-leaf-replay" && replay
      ? `，回放叶 ${replay.samples}/${replay.minimumForGpu}`
      : "";
    return ` / CPU Alpha-Beta / RTX ΦWᵀ已验证${speed}${warming}${searchText}`;
  }
  if (backend.state === "unavailable") return ` / CPU Alpha-Beta / RTX \u4e0d\u53ef\u7528${searchText}`;
  if (backend.state === "rejected") return ` / CPU Alpha-Beta / RTX \u6570\u503c\u95e8\u672a\u8fc7${searchText}`;
  return ` / CPU Alpha-Beta / RTX \u5f85\u6821\u9a8c${searchText}`;
}

function getTuningStatusText() {
  const summary = getEvolutionSummary(evolutionModel);
  const tuning = summary.tuning;
  const champion = summary.champion ?? { generation: tuning.generation, acceptedScore: 0 };
  const status = aiConfig.training ? "\u8c03\u53c2\u968f\u81ea\u8bad\u8fd0\u884c" : "\u8c03\u53c2\u505c\u6b62";
  const accepted = `${tuning.accepted}/${tuning.rounds}`;
  const changed = tuning.lastChanged?.length ? ` / \u6700\u8fd1\uff1a${tuning.lastChanged.join(",")}` : "";
  const hasSideScores = Number(tuning.lastRedScore) > 0 || Number(tuning.lastGreenScore) > 0 || Number(tuning.lastScore) === 0;
  const sideScores = hasSideScores
    ? ` / \u5148\u624b ${formatPercent(tuning.lastRedScore)} / \u540e\u624b ${formatPercent(tuning.lastGreenScore)}`
    : " / \u5148\u540e\u624b\u5f85\u66f4\u65b0";
  const tournament = activeTuningTournament
    ? ` / \u672c\u4ee3\u5019\u9009 ${activeTuningTournament.results.length}/${activeTuningTournament.expected}\uff0c\u5df2\u8bc4 ${Object.values(activeTuningTournament.progress).reduce((sum, item) => sum + (Number(item?.played) || 0), 0)} \u5c40`
    : "";
  return `${status} \u00b7 ${evolutionParallelGames}\u5019\u9009 x \u6bcf\u5019\u9009${getTuningArenaGames()}\u5c40\u786e\u5b9a\u6027\u914d\u5bf9\u6362\u8fb9${tournament} / \u51a0\u519b\u7b2c ${champion.generation} \u4ee3 / \u63a5\u53d7 ${accepted} / \u6700\u8fd1\u64c2\u53f0 ${formatPercent(tuning.lastScore)}${sideScores} / \u603b\u4f53\u4e0e\u7ea2\u7eff\u53cc\u8fb9\u5747\u9700 58%${changed}`;
}

async function exportEvolutionTeacher() {
  evolutionModel = saveEvolutionModel(evolutionModel, undefined, state.variant ?? VARIANTS.classic);
  const payload = JSON.stringify(evolutionModel);
  evolutionExportStatus = "\u6b63\u5728\u5199\u5165AZ\u6559\u5e08...";
  render();
  const endpoints = [EVOLUTION_TEACHER_LOCAL_URL, EVOLUTION_TEACHER_RECEIVER_URL];
  let lastError = null;
  for (const endpoint of endpoints) {
    try {
      const response = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: payload
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const result = await response.json();
      if (!result.ok) throw new Error(result.error || "\u5199\u5165\u5931\u8d25");
      evolutionExportStatus = `AZ\u6559\u5e08\u5df2\u5199\u5165 ${result.moves} \u8d70\u6cd5 / ${result.states} \u5c40\u9762`;
      render();
      return;
    } catch (error) {
      lastError = error;
    }
  }
  downloadEvolutionTeacher(payload);
  try {
    throw lastError ?? new Error("\u5199\u5165\u5931\u8d25");
  } catch {
    evolutionExportStatus = "\u672c\u5730\u5199\u5165\u5931\u8d25\uff0c\u5df2\u4e0b\u8f7dAZ\u6559\u5e08JSON";
  }
  render();
}

function downloadEvolutionTeacher(payload) {
  const blob = new Blob([payload], {
    type: "application/json"
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "evolution_teacher.json";
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function createEvolutionWorkerPool(size) {
  return Array.from({ length: size }, (_, index) => createEvolutionWorkerSlot(index));
}

function createEvolutionWorkerSlot(index) {
  const worker = createEvolutionWorker();
  const slot = {
    index,
    worker,
    busy: false,
    jobId: null,
    progress: null
  };
  worker.onmessage = (event) => handleEvolutionWorkerMessage(slot, event.data);
  worker.onerror = (event) => handleEvolutionWorkerError(slot, event.message);
  return slot;
}

function createEvolutionWorker() {
  if (globalThis.__HEX_EVOLUTION_WORKER_SOURCE__) {
    const blob = new Blob([globalThis.__HEX_EVOLUTION_WORKER_SOURCE__], {
      type: "text/javascript"
    });
    return new Worker(URL.createObjectURL(blob));
  }
  return new Worker("./src/evolution-worker.js?v=20260828-evolution-v24", {
    type: "module"
  });
}

function setEvolutionParallelGames(value) {
  const next = Math.max(
    MIN_EVOLUTION_PARALLEL_GAMES,
    Math.min(MAX_EVOLUTION_PARALLEL_GAMES, Math.trunc(Number(value) || DEFAULT_EVOLUTION_PARALLEL_GAMES))
  );
  if (next === evolutionParallelGames) return;

  evolutionParallelGames = next;
  while (evolutionWorkers.length < evolutionParallelGames) {
    evolutionWorkers.push(createEvolutionWorkerSlot(evolutionWorkers.length));
  }
  while (evolutionWorkers.length > evolutionParallelGames) {
    const slot = evolutionWorkers.pop();
    if (slot.busy) evolutionActiveJobs = Math.max(0, evolutionActiveJobs - 1);
    slot.worker.terminate();
  }
  if (aiConfig.training && serverEvolution.enabled) {
    void startServerEvolutionTraining();
  }
}

function getTuningArenaGames() {
  return EVOLUTION_TRAINING_CONFIG.arenaGames;
}

function getTuningWarmupSteps() {
  return Math.max(6, Math.min(18, evolutionParallelGames + 2));
}

function getEvolutionTrainingSteps() {
  return evolutionParallelGames >= 10 ? 2 : 3;
}

function shouldUseServerEvolution() {
  return aiConfig.training && !serverEvolution.unavailable;
}

async function startServerEvolutionTraining() {
  if (!shouldUseServerEvolution()) return false;
  serverEvolution.enabled = true;
  serverEvolution.unavailable = false;
  cancelEvolutionTraining();
  resetEvolutionWorkers();
  try {
    const response = await fetch(EVOLUTION_BACKGROUND_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        cmd: "start",
        model: evolutionModel,
        variant: state.variant ?? VARIANTS.classic,
        parallelGames: evolutionParallelGames,
        steps: getEvolutionTrainingSteps(),
        tuningGames: getTuningArenaGames(),
        tuningWarmupSteps: getTuningWarmupSteps(),
        tuningMaxPlies: 72,
        computeBackend: "auto"
      })
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    applyServerEvolutionStatus(await response.json());
    scheduleServerEvolutionPoll(900);
    return true;
  } catch (error) {
    serverEvolution.enabled = false;
    serverEvolution.unavailable = true;
    serverEvolution.status = {
      lastError: error?.message ?? String(error)
    };
    queueEvolutionTraining();
    render();
    return false;
  }
}

async function probeServerEvolutionBackend() {
  evolutionExportStatus = "\u6b63\u5728\u68c0\u6d4b CPU/RTX \u8bad\u7ec3\u540e\u7aef\uff0c\u4e0d\u4f1a\u542f\u52a8\u8bad\u7ec3...";
  render();
  try {
    const response = await fetch(EVOLUTION_BACKGROUND_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cmd: "probe" })
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    serverEvolution.enabled = true;
    serverEvolution.unavailable = false;
    applyServerEvolutionStatus(await response.json());
    const gpu = serverEvolution.status?.computeBackend?.gpuLeafBatch;
    const search = serverEvolution.status?.computeBackend?.searchState;
    const searchResult = search?.makeUnmakeEnabled
      ? "；make/unmake 已通过等价与吞吐门"
      : search?.equivalent
        ? "；make/unmake 等价但未过整轮吞吐门，继续用 clone"
        : "；make/unmake 未通过守门，继续用 clone";
    evolutionExportStatus = gpu?.verified
      ? `RTX ΦWᵀ 已通过数值校验${gpu.eligible ? "，大批量通过吞吐门；训练时先积累真实搜索叶，再自动预筛候选" : "，但大批量吞吐门未过"}${searchResult}；本次未启动训练`
      : `RTX \u53f6\u8282\u6838\u672a\u901a\u8fc7\u6821\u9a8c\uff0c\u5c06\u4fdd\u6301 CPU \u56de\u9000${searchResult}\uff1b\u672c\u6b21\u672a\u542f\u52a8\u8bad\u7ec3`;
  } catch (error) {
    serverEvolution.enabled = false;
    serverEvolution.unavailable = true;
    evolutionExportStatus = `\u672c\u5730\u8bad\u7ec3\u540e\u7aef\u4e0d\u53ef\u7528\uff0c\u4fdd\u6301\u6d4f\u89c8\u5668 CPU \u56de\u9000\uff1a${error?.message ?? String(error)}`;
  }
  render();
}

async function stopServerEvolutionTraining() {
  clearServerEvolutionPoll();
  if (!serverEvolution.enabled && serverEvolution.unavailable) return;
  const wasEnabled = serverEvolution.enabled;
  serverEvolution.enabled = false;
  serverEvolution.unavailable = false;
  if (!wasEnabled) return;
  try {
    const response = await fetch(EVOLUTION_BACKGROUND_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ cmd: "stop" })
    });
    if (response.ok) applyServerEvolutionStatus(await response.json());
  } catch {
    // The browser fallback can still be stopped locally even if the server is gone.
  }
}

function scheduleServerEvolutionPoll(delay = 3000) {
  if (!serverEvolution.enabled || serverEvolution.timer) return;
  serverEvolution.timer = window.setTimeout(pollServerEvolutionTraining, delay);
}

function clearServerEvolutionPoll() {
  if (!serverEvolution.timer) return;
  window.clearTimeout(serverEvolution.timer);
  serverEvolution.timer = null;
}

async function pollServerEvolutionTraining() {
  serverEvolution.timer = null;
  if (!serverEvolution.enabled) return;
  try {
    const response = await fetch(`${EVOLUTION_BACKGROUND_URL}?model=1`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    applyServerEvolutionStatus(await response.json());
    render();
  } catch (error) {
    serverEvolution.status = {
      ...(serverEvolution.status ?? {}),
      lastError: error?.message ?? String(error)
    };
  } finally {
    if (serverEvolution.enabled) scheduleServerEvolutionPoll(3000);
  }
}

async function syncServerEvolutionChampion() {
  try {
    const response = await fetch(`${EVOLUTION_BACKGROUND_URL}?model=1`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    applyServerEvolutionStatus(await response.json());
  } catch (error) {
    serverEvolution.status = {
      ...(serverEvolution.status ?? {}),
      lastError: error?.message ?? String(error)
    };
  }
  render();
}

function applyServerEvolutionStatus(status) {
  if (!status?.ok) return;
  const { model, ...lightStatus } = status;
  serverEvolution.status = lightStatus;
  touchEvolutionProgress();
  if (model && shouldAdoptServerEvolutionModel(model)) {
    evolutionModel = saveEvolutionModel(model, undefined, state.variant ?? VARIANTS.classic);
  }
}

function shouldAdoptServerEvolutionModel(model) {
  if (!model) return false;
  const currentGeneration = Number(evolutionModel?.champion?.generation ?? evolutionModel?.tuning?.generation ?? 0);
  const nextGeneration = Number(model?.champion?.generation ?? model?.tuning?.generation ?? 0);
  if (nextGeneration !== currentGeneration) return nextGeneration > currentGeneration;
  return (Number(model?.plies) || 0) > (Number(evolutionModel?.plies) || 0);
}

function ensureEvolutionWatchdog() {
  if (!aiConfig.training) {
    cancelEvolutionWatchdog();
    return;
  }
  if (evolutionWatchdogTimer) return;
  evolutionLastProgressAt = Date.now();
  evolutionWatchdogTimer = window.setInterval(tickEvolutionWatchdog, 2000);
}

function cancelEvolutionWatchdog() {
  if (!evolutionWatchdogTimer) return;
  window.clearInterval(evolutionWatchdogTimer);
  evolutionWatchdogTimer = null;
}

function touchEvolutionProgress() {
  evolutionLastProgressAt = Date.now();
}

function tickEvolutionWatchdog() {
  if (!aiConfig.training) {
    cancelEvolutionWatchdog();
    return;
  }
  if (evolutionActiveJobs > 0) {
    if (Date.now() - evolutionLastProgressAt > 45000) {
      resetEvolutionWorkers();
      touchEvolutionProgress();
      queueEvolutionTraining();
      render();
    }
    return;
  }
  queueEvolutionTraining();
}

function queueEvolutionTraining() {
  if (!aiConfig.training) {
    cancelEvolutionWatchdog();
    return;
  }
  if (serverEvolution.enabled) {
    scheduleServerEvolutionPoll();
    return;
  }
  if (shouldUseServerEvolution()) {
    void startServerEvolutionTraining();
    return;
  }
  ensureEvolutionWatchdog();
  if (evolutionTimer || evolutionActiveJobs) return;
  evolutionTimer = window.setTimeout(runEvolutionTraining, 80);
}

function cancelEvolutionTraining() {
  if (!evolutionTimer) return;
  window.clearTimeout(evolutionTimer);
  evolutionTimer = null;
  if (!aiConfig.training) cancelEvolutionWatchdog();
}

function resetEvolutionWorkers() {
  for (const slot of evolutionWorkers) {
    slot.worker.terminate();
  }
  evolutionActiveJobs = 0;
  activeTuningTournament = null;
  evolutionWorkers = createEvolutionWorkerPool(evolutionParallelGames);
  touchEvolutionProgress();
}

function clearEvolutionLearning() {
  const ok = window.confirm(
    "\u786e\u5b9a\u6e05\u7a7a\u81ea\u8bad\u7ec3\u5b66\u4e60\u8bb0\u5f55\uff1f\u8fd9\u53ea\u4f1a\u5220\u9664\u6d4f\u89c8\u5668\u81ea\u8bad\u7ec3\u7ecf\u9a8c\uff0c\u4e0d\u4f1a\u5f71\u54cd AlphaZero checkpoint\u3002"
  );
  if (!ok) return;
  aiConfig = { ...aiConfig, training: false };
  cancelEvolutionTraining();
  void stopServerEvolutionTraining();
  resetEvolutionWorkers();
  evolutionModel = clearEvolutionModel(undefined, state.variant ?? VARIANTS.classic);
  evolutionExportStatus = "\u81ea\u8bad\u7ec3\u5b66\u4e60\u8bb0\u5f55\u5df2\u6e05\u7a7a\uff0c\u53ef\u4ee5\u91cd\u65b0\u5f00\u59cb\u8bad\u7ec3";
}

function runEvolutionTraining() {
  evolutionTimer = null;
  if (!aiConfig.training) return;
  startEvolutionWorkerBatch(getEvolutionTrainingSteps());
}

function startEvolutionWorkerBatch(steps) {
  if (evolutionActiveJobs) return;
  ensureEvolutionWatchdog();
  touchEvolutionProgress();
  activeTuningTournament = createTuningTournament();
  for (const slot of evolutionWorkers) {
    slot.busy = true;
    slot.jobId = evolutionJobId;
    slot.worker.postMessage({
      cmd: "train-tune",
      id: evolutionJobId,
      variant: state.variant ?? VARIANTS.classic,
      steps,
      model: evolutionModel,
      tournamentId: activeTuningTournament.id,
      candidateId: slot.index,
      seed: evolutionCandidateSeed(activeTuningTournament.id, slot.index, activeTuningTournament.baseGeneration),
      tuningGames: getTuningArenaGames(),
      tuningWarmupSteps: getTuningWarmupSteps(),
      tuningMaxPlies: 72
    });
    evolutionJobId += 1;
    evolutionActiveJobs += 1;
  }
  render();
}

function createTuningTournament() {
  return {
    id: tuningTournamentId++,
    baseGeneration: Number(evolutionModel?.champion?.generation ?? evolutionModel?.tuning?.generation ?? 0),
    expected: evolutionWorkers.length,
    results: [],
    progress: {}
  };
}

function handleEvolutionWorkerMessage(slot, message) {
  if (!slot.busy || message?.id !== slot.jobId) return;
  touchEvolutionProgress();
  if (message.type === "progress") {
    slot.progress = message.progress ?? null;
    if (activeTuningTournament) activeTuningTournament.progress[slot.index] = slot.progress;
    return;
  }
  slot.busy = false;
  slot.progress = null;
  slot.jobId = null;
  evolutionActiveJobs = Math.max(0, evolutionActiveJobs - 1);

  if (message.ok && message.delta) {
    mergeEvolutionDelta(evolutionModel, message.delta);
  }
  if (message.ok && message.tuning) {
    collectTuningResult(message.tuning);
  }

  if (evolutionActiveJobs === 0) {
    finalizeTuningTournament();
    evolutionModel = saveEvolutionModel(evolutionModel, undefined, state.variant ?? VARIANTS.classic);
    render();
  }
}

function handleEvolutionWorkerError(slot) {
  if (!slot.busy) return;
  touchEvolutionProgress();
  slot.busy = false;
  slot.progress = null;
  slot.jobId = null;
  evolutionActiveJobs = Math.max(0, evolutionActiveJobs - 1);
  if (evolutionActiveJobs === 0) {
    finalizeTuningTournament();
    render();
  }
}

function mergeEvolutionDelta(model, delta) {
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

function collectTuningResult(tuning) {
  if (!activeTuningTournament || tuning.tournamentId !== activeTuningTournament.id) return;
  activeTuningTournament.results.push(tuning);
}

function finalizeTuningTournament() {
  if (!activeTuningTournament) return;
  const tournament = activeTuningTournament;
  activeTuningTournament = null;
  if (!tournament.results.length) return;
  const applied = applyTuningTournamentResults(evolutionModel, tournament.results, {
    expected: tournament.expected
  });
  evolutionModel = applied.model;
  const tuning = applied.result;
  if (!tuning) return;
  const changed = tuning.changed?.length ? tuning.changed.join(", ") : "\u53c2\u6570";
  if (tuning.accepted) {
    evolutionExportStatus = `\u51a0\u519b\u7b2c${evolutionModel.champion.generation}\u4ee3\u63a5\u53d7\uff1a${changed}\uff0c${tuning.tournamentSize}\u5019\u9009\u4f18\u80dc\u5f97\u5206 ${formatPercent(tuning.score)}\uff0c\u7ea2/\u7eff ${formatPercent(tuning.redScore)}/${formatPercent(tuning.greenScore)}\uff1b\u5019\u9009\u9884\u70ed\u6570\u636e\u5df2\u4e22\u5f03`;
  } else {
    evolutionExportStatus = tuning.staleGeneration
      ? `\u8c03\u53c2\u4e22\u5f03\u8fc7\u671f\u5019\u9009\uff1a${changed}\uff0c\u4e3b\u53c2\u6570\u5df2\u8fdb\u5316\u5230\u65b0\u4e00\u4ee3`
      : `GA\u4fdd\u7559\u539f\u53c2\u6570\uff1a${tuning.tournamentSize}\u5019\u9009\u6700\u9ad8\u5f97\u5206 ${formatPercent(tuning.score)}\uff0c\u7ea2/\u7eff ${formatPercent(tuning.redScore)}/${formatPercent(tuning.greenScore)}\uff0c\u6700\u4f73\u53d8\u5f02\uff1a${changed}`;
  }
}

function evolutionCandidateSeed(tournamentId, candidateId, generation) {
  let seed = (Number(tournamentId) ^ Math.imul(Number(candidateId) + 1, 0x9e3779b1) ^ Math.imul(Number(generation) + 1, 0x85ebca6b)) >>> 0;
  seed = Math.imul(seed ^ (seed >>> 16), 0x7feb352d);
  seed = Math.imul(seed ^ (seed >>> 15), 0x846ca68b);
  return (seed ^ (seed >>> 16)) >>> 0;
}

function mergeEvolutionTableDelta(table, delta = {}) {
  for (const [key, entry] of Object.entries(delta)) {
    const target = table[key] ?? { n: 0, w: 0, q: 0, hiN: 0, hiW: 0 };
    target.n += Number(entry?.n) || 0;
    target.w += Number(entry?.w) || 0;
    target.q = (Number(target.q) || 0) + (Number(entry?.q) || 0);
    target.hiN = (Number(target.hiN) || 0) + (Number(entry?.hiN) || 0);
    target.hiW = (Number(target.hiW) || 0) + (Number(entry?.hiW) || 0);
    table[key] = target;
  }
}

function enterSetupMode() {
  cancelAiTimer();
  appMode = "setup";
  state = {
    ...ensureSetupKings(state),
    selectedId: null,
    pendingPromotion: null,
    winner: null,
    status: "\u6446\u5b50\u6a21\u5f0f\uff1a\u9009\u62e9\u68cb\u5b50\u540e\u70b9\u51fb\u68cb\u76d8"
  };
}

function enterReviewMode() {
  cancelAiTimer();
  if (timeline.length <= 1 || state.pendingPromotion) return;
  appMode = "review";
  reviewIndex = timeline.length - 1;
}

function setupCell(c, r) {
  if (setupTool.erase) {
    const target = getPieceAt(state.pieces, c, r);
    if (!target) return render();
    if (target.type === "king") {
      state = { ...state, status: "\u53cc\u65b9\u738b\u5fc5\u987b\u5404\u4fdd\u7559\u4e00\u4e2a\uff0c\u4e0d\u80fd\u79fb\u9664\u738b" };
    } else {
      state = { ...state, pieces: state.pieces.filter((piece) => piece.id !== target.id), status: "\u5df2\u79fb\u9664\u68cb\u5b50" };
    }
    render();
    return;
  }

  if (setupTool.type === "king") {
    state = moveSetupKing(state, setupTool.side, c, r);
    render();
    return;
  }

  const occupant = getPieceAt(state.pieces, c, r);
  if (occupant?.type === "king") {
    state = { ...state, status: "\u4e0d\u80fd\u8986\u76d6\u738b\uff1b\u8bf7\u9009\u62e9\u738b\u5de5\u5177\u79fb\u52a8\u738b" };
    render();
    return;
  }

  const piece = createSetupPiece(setupTool.side, setupTool.type, c, r);
  state = {
    ...state,
    pieces: [...state.pieces.filter((candidate) => !(candidate.c === c && candidate.r === r)), piece],
    status: `${SIDES[setupTool.side].name}${PIECES[setupTool.type]}\u5df2\u6446\u5230 (${c},${r})`
  };
  render();
}

function createSetupPiece(side, type, c, r) {
  return {
    id: `setup-${side}-${type}-${setupId++}`,
    side,
    type,
    c,
    r,
    moved: type === "pawn" ? !setupTool.pawnCanTriple : false,
    generated: false
  };
}

function moveSetupKing(current, side, c, r) {
  const occupant = getPieceAt(current.pieces, c, r);
  if (occupant?.type === "king" && occupant.side !== side) {
    return { ...current, status: "\u53cc\u65b9\u738b\u5fc5\u987b\u5404\u4e00\u4e2a\uff0c\u4e0d\u80fd\u8986\u76d6\u5bf9\u65b9\u738b" };
  }
  let found = false;
  const pieces = current.pieces
    .filter((piece) => !(piece.c === c && piece.r === r && piece.type !== "king"))
    .map((piece) => {
      if (piece.side === side && piece.type === "king") {
        found = true;
        return { ...piece, c, r, moved: false };
      }
      return piece;
    });
  if (!found) pieces.push(createSetupPiece(side, "king", c, r));
  return { ...current, pieces, status: `${SIDES[side].name}\u738b\u5df2\u6446\u5230 (${c},${r})` };
}

function ensureSetupKings(current) {
  const pieces = [...current.pieces];
  for (const side of ["red", "green"]) {
    const kings = pieces.filter((piece) => piece.side === side && piece.type === "king");
    if (kings.length === 0) {
      pieces.push(createSetupPiece(side, "king", 6, SIDES[side].homeRow));
    } else if (kings.length > 1) {
      const keepId = kings[0].id;
      for (let i = pieces.length - 1; i >= 0; i -= 1) {
        if (pieces[i].side === side && pieces[i].type === "king" && pieces[i].id !== keepId) {
          pieces.splice(i, 1);
        }
      }
    }
  }
  return { ...current, pieces };
}

function clearSetupBoard() {
  const pieces = [
    createSetupPiece("red", "king", 6, SIDES.red.homeRow),
    createSetupPiece("green", "king", 6, SIDES.green.homeRow)
  ];
  state = { ...state, pieces, status: "\u6446\u76d8\u5df2\u6e05\u7a7a\uff0c\u53cc\u65b9\u738b\u5df2\u4fdd\u7559" };
}

function applySetupAsGame() {
  cancelAiTimer();
  const setupState = ensureSetupKings(state);
  state = createStateFromPieces(setupState.pieces, "red", "\u7ea2\u65b9\u884c\u68cb");
  snapshots = [];
  timeline = [cloneState(state)];
  reviewIndex = 0;
  appMode = "play";
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatPercent(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "0%";
  return `${Math.round(numeric * 100)}%`;
}

function formatSignedScore(value) {
  const numeric = Math.round(Number(value) || 0);
  return numeric > 0 ? `+${numeric}` : String(numeric);
}

root.addEventListener("click", (event) => {
  const promote = event.target.closest("[data-promote-type]");
  if (promote) {
    choosePromotion(promote.dataset.promoteSide, promote.dataset.promoteType);
    return;
  }

  const action = event.target.closest("[data-action]");
  if (action) {
    if (action.dataset.action === "mode-play") {
      if (appMode === "setup") {
        applySetupAsGame();
      } else {
        appMode = "play";
      }
    }
    if (action.dataset.action === "mode-setup") enterSetupMode();
    if (action.dataset.action === "mode-review") enterReviewMode();
    if (action.dataset.action === "undo") undo();
    if (action.dataset.action === "reset") resetGame();
    if (action.dataset.action === "classic-new") startClassicGame();
    if (action.dataset.action === "dark-reveal-new") startDarkRevealGame();
    if (action.dataset.action === "coords") {
      showCoords = !showCoords;
      render();
    }
    if (action.dataset.action === "setup-side") {
      setupTool = { ...setupTool, side: action.dataset.side, erase: false };
      render();
    }
    if (action.dataset.action === "setup-type") {
      setupTool = { ...setupTool, type: action.dataset.type, erase: false };
      render();
    }
    if (action.dataset.action === "setup-erase") {
      setupTool = { ...setupTool, erase: !setupTool.erase };
      render();
    }
    if (action.dataset.action === "setup-pawn-triple") {
      setupTool = { ...setupTool, pawnCanTriple: action.checked };
      render();
    }
    if (action.dataset.action === "setup-clear") {
      clearSetupBoard();
      render();
    }
    if (action.dataset.action === "setup-start") {
      applySetupAsGame();
      render();
    }
    if (action.dataset.action === "ai-side") {
      const previousConfig = aiConfig;
      cancelAiTimer();
      aiConfig = {
        ...aiConfig,
        [action.dataset.side]: action.dataset.role === "ai",
        paused: false
      };
      maybeResetForFreshAiDuel(previousConfig);
    }
    if (action.dataset.action === "ai-level") {
      cancelAiTimer();
      aiConfig = { ...aiConfig, level: action.dataset.level };
    }
    if (action.dataset.action === "ai-both") {
      const previousConfig = aiConfig;
      cancelAiTimer();
      aiConfig = { ...aiConfig, red: true, green: true, paused: false };
      maybeResetForFreshAiDuel(previousConfig);
    }
    if (action.dataset.action === "ai-human") {
      cancelAiTimer();
      aiConfig = { ...aiConfig, red: false, green: false, paused: false };
    }
    if (action.dataset.action === "ai-pause") {
      cancelAiTimer();
      aiConfig = { ...aiConfig, paused: !aiConfig.paused };
    }
    if (action.dataset.action === "evolve-toggle") {
      const nextTraining = !aiConfig.training;
      aiConfig = {
        ...aiConfig,
        level: "evolve",
        training: nextTraining
      };
      if (nextTraining) {
        void startServerEvolutionTraining();
      } else {
        cancelEvolutionTraining();
        void stopServerEvolutionTraining();
      }
    }
    if (action.dataset.action === "evolve-export-teacher") {
      void exportEvolutionTeacher();
    }
    if (action.dataset.action === "evolve-probe-backend") {
      void probeServerEvolutionBackend();
    }
    if (action.dataset.action === "evolve-clear") {
      clearEvolutionLearning();
    }
    if (action.dataset.action === "evolve-parallel-step") {
      setEvolutionParallelGames(evolutionParallelGames + Number(action.dataset.delta || 0));
    }
    if (action.dataset.action === "review-first") {
      reviewIndex = 0;
      render();
    }
    if (action.dataset.action === "review-prev") {
      reviewIndex = Math.max(0, reviewIndex - 1);
      render();
    }
    if (action.dataset.action === "review-next") {
      reviewIndex = Math.min(timeline.length - 1, reviewIndex + 1);
      render();
    }
    if (action.dataset.action === "review-last") {
      reviewIndex = timeline.length - 1;
      render();
    }
    if (action.dataset.action === "review-exit") {
      appMode = "play";
      render();
    }
    render();
    return;
  }

  const cell = event.target.closest("[data-cell]");
  if (cell) {
    const [c, r] = cell.dataset.cell.split(",").map(Number);
    selectCell(c, r);
  }
});

root.addEventListener("change", (event) => {
  const input = event.target.closest("[data-evolve-parallel-input]");
  if (!input) return;
  setEvolutionParallelGames(input.value);
  render();
});

window.__hexLoadState = (nextState) => {
  cancelAiTimer();
  state = nextState;
  snapshots = [];
  timeline = [cloneState(state)];
  reviewIndex = 0;
  appMode = "play";
  render();
};

window.__hexDebug = () => {
  const { selected, legalMoves } = getSelection();
  const boardState = getBoardState();
  return {
    version: RULE_VERSION,
    appMode,
    reviewIndex,
    timelineLength: timeline.length,
    state,
    boardState,
    aiConfig,
    aiThinking,
    evolutionRuntime: getEvolutionRuntimeDebug(),
    evolutionSummary: getEvolutionSummary(evolutionModel),
    selected,
    legalMoves
  };
};

window.__hexSelectCell = selectCell;

window.__hexSetAiConfig = (nextConfig) => {
  cancelAiTimer();
  aiConfig = { ...aiConfig, ...nextConfig };
  render();
};

function readDebugPayload(id) {
  const node = document.getElementById(id);
  if (!node?.textContent) return null;
  return JSON.parse(node.textContent);
}

function publishDebugState() {
  const { selected, legalMoves } = getSelection();
  const boardState = getBoardState();
  document.documentElement.dataset.hexDebug = JSON.stringify({
    version: RULE_VERSION,
    appMode,
    reviewIndex,
    timelineLength: timeline.length,
    state,
    boardState,
    aiConfig,
    aiThinking,
    evolutionRuntime: getEvolutionRuntimeDebug(),
    evolutionSummary: getEvolutionSummary(evolutionModel),
    selected,
    legalMoves
  });
}

function getEvolutionRuntimeDebug() {
  return {
    activeJobs: evolutionActiveJobs,
    queued: Boolean(evolutionTimer),
    watchdog: Boolean(evolutionWatchdogTimer),
    lastProgressMs: Date.now() - evolutionLastProgressAt,
    server: {
      enabled: serverEvolution.enabled,
      unavailable: serverEvolution.unavailable,
      polling: Boolean(serverEvolution.timer),
      status: serverEvolution.status
    }
  };
}

document.addEventListener("hex-load-state", () => {
  const nextState = readDebugPayload(DEBUG_STATE_ID);
  if (!nextState) return;
  cancelAiTimer();
  state = nextState;
  snapshots = [];
  timeline = [cloneState(state)];
  reviewIndex = 0;
  appMode = "play";
  render();
});

document.addEventListener("hex-select-cell", () => {
  const cell = readDebugPayload(DEBUG_SELECT_ID);
  if (!cell) return;
  selectCell(cell.c, cell.r);
});

render();
if (!window.hexClub) void syncServerEvolutionChampion();
