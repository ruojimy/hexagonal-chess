import { createInitialState } from "../src/game.js";
import { chooseTableEngineMove } from "../src/tableEngine.js";

const state = createInitialState();
const runs = Math.max(1, Math.min(10, Number.parseInt(process.env.BENCHMARK_RUNS ?? "3", 10) || 3));
const searchStateMode = process.env.BENCHMARK_SEARCH_STATE_MODE === "clone" ? "clone" : "make-unmake";
const options = {
  maxDepth: 3,
  rootSearchLimit: 28,
  searchBranchLimit: 18,
  qDepth: 3,
  qBranchLimit: 14,
  nodeBudget: 12000,
  timeMs: Math.max(80, Number.parseInt(process.env.BENCHMARK_TIME_MS ?? "2000", 10) || 2000),
  searchStateMode,
  transpositionNamespace: `benchmark-v23-${searchStateMode}-default-weights`
};

const samples = [];
for (let run = 1; run <= runs; run += 1) {
  const started = performance.now();
  const move = chooseTableEngineMove(state, options);
  const elapsedMs = performance.now() - started;
  samples.push({
    run,
    elapsedMs: Number(elapsedMs.toFixed(1)),
    depth: move?.engine?.depth ?? 0,
    nodes: move?.engine?.nodes ?? 0,
    nodesPerSecond: elapsedMs ? Math.round((move?.engine?.nodes ?? 0) * 1000 / elapsedMs) : 0,
    ttHits: move?.engine?.ttHits ?? 0,
    pvsResearches: move?.engine?.pvsResearches ?? 0,
    searchState: move?.engine?.searchState ?? null,
    madeMoves: move?.engine?.madeMoves ?? 0,
    unmadeMoves: move?.engine?.unmadeMoves ?? 0,
    clonedSearchStates: move?.engine?.clonedSearchStates ?? 0,
    sharedTransposition: Boolean(move?.engine?.sharedTransposition),
    hash: move?.engine?.hash ?? null
  });
}

console.log(JSON.stringify({ options, samples }, null, 2));
