import { createServer } from "node:http";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { Worker } from "node:worker_threads";
import {
  createEvolutionModel,
  getEvolutionSummary
} from "./src/ai.js?v=20260828-evolution-v24";
import { chooseTableEngineMove } from "./src/tableEngine.js?v=20260828-evolution-v24";
import { loadNnueLeafModel } from "./src/nnueLeafNet.js";

const root = process.cwd();
const port = Number(process.env.PORT || 5173);
const MAX_JSON_BODY_BYTES = 128 * 1024 * 1024;

loadNnueLeafModel(root).then(
  (model) => console.log(`[nnue-leaf] model loaded (hidden=${model.hidden?.join("x")}, bestEpoch=${model.meta?.bestEpoch ?? "?"})`),
  (error) => console.warn(`[nnue-leaf] model not loaded: ${error.message}`)
);

let evolutionWorker = null;
let evolutionWorkerRequestId = 1;
const evolutionWorkerPending = new Map();
let evolutionWorkerStatusCache = {
  ok: true,
  training: false,
  active: false,
  queued: false,
  parallelGames: 0,
  batches: 0,
  errors: 0,
  lastError: "",
  updatedAt: null,
  summary: getEvolutionSummary(createEvolutionModel())
};

const types = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".jpg": "image/jpeg",
  ".png": "image/png",
  ".svg": "image/svg+xml"
};

createServer(async (req, res) => {
  try {
    const url = new URL(req.url ?? "/", `http://127.0.0.1:${port}`);
    if (url.pathname === "/api/evolution-background") {
      if (req.method === "GET") {
        const includeModel = url.searchParams.get("model") === "1";
        writeJson(res, 200, await requestEvolutionWorkerStatus(includeModel));
        return;
      }
      if (req.method === "OPTIONS") {
        writeJson(res, 200, { ok: true });
        return;
      }
      if (req.method !== "POST") {
        writeJson(res, 405, { ok: false, error: "Use POST with { cmd: 'start'|'stop'|'probe', model? }." });
        return;
      }
      const body = await readJsonBody(req, MAX_JSON_BODY_BYTES);
      if (body?.cmd === "start") {
        writeJson(res, 200, await postEvolutionWorkerCommand({ ...body, includeModel: true }));
        return;
      }
      if (body?.cmd === "stop") {
        writeJson(res, 200, await postEvolutionWorkerCommand({ cmd: "stop", includeModel: true }));
        return;
      }
      if (body?.cmd === "probe") {
        writeJson(res, 200, await postEvolutionWorkerCommand({ cmd: "probe", includeModel: false }, 30000));
        return;
      }
      writeJson(res, 400, { ok: false, error: "Unknown evolution background command." });
      return;
    }

    if (url.pathname === "/api/evolution-teacher") {
      if (req.method === "GET") {
        writeJson(res, 200, {
          ok: true,
          target: join(root, "alphazero", "evolution_teacher.json"),
          arenaTarget: join(root, "alphazero", "live_evolution_model.json")
        });
        return;
      }
      if (req.method === "OPTIONS") {
        writeJson(res, 200, { ok: true });
        return;
      }
      if (req.method !== "POST") {
        writeJson(res, 405, { ok: false, error: "Use POST with the browser evolution model JSON." });
        return;
      }
      if (evolutionWorkerStatusCache.training || evolutionWorkerStatusCache.active) {
        writeJson(res, 409, {
          ok: false,
          error: "Stop background evolution and wait for the active arena round before exporting a teacher."
        });
        return;
      }
      const model = await readJsonBody(req, MAX_JSON_BODY_BYTES);
      const summary = validateEvolutionTeacher(model);
      const text = JSON.stringify(model);
      const targetDir = join(root, "alphazero");
      const target = join(targetDir, "evolution_teacher.json");
      const arenaTarget = join(targetDir, "live_evolution_model.json");
      await mkdir(targetDir, { recursive: true });
      await writeAtomicText(target, text);
      await writeAtomicText(arenaTarget, text);
      writeJson(res, 200, { ok: true, target, arenaTarget, ...summary });
      return;
    }

    if (url.pathname === "/game/engine-move") {
      if (req.method !== "POST") {
        writeJson(res, 405, { error: "Use POST with { state, depth?, timeMs?, nodeBudget? }." });
        return;
      }
      const body = await readJsonBody(req);
      const state = body?.state;
      if (!state?.pieces || !state?.turn) {
        writeJson(res, 400, { error: "Missing browser game state." });
        return;
      }
      const engine = chooseTableEngineMove(state, {
        maxDepth: body.depth,
        timeMs: body.timeMs,
        nodeBudget: body.nodeBudget,
        weights: body.weights,
        qDepth: body.qDepth,
        qBranchLimit: body.qBranchLimit,
        rootSearchLimit: body.rootSearchLimit,
        searchBranchLimit: body.searchBranchLimit,
        rootStaticLimit: body.rootStaticLimit,
        rootStaticTimeMs: body.rootStaticTimeMs
      });
      if (!engine) {
        writeJson(res, 409, { error: "Table engine found no legal move.", state });
        return;
      }
      writeJson(res, 200, {
        source: "table-alpha-beta",
        move: {
          pieceId: engine.piece.id,
          from: engine.move.from,
          to: engine.move.to,
          captureId: engine.move.captureId ?? null,
          enPassantCaptureId: engine.move.enPassantCaptureId ?? null,
          castle: engine.move.castle ?? null,
          special: engine.move.special ?? null
        },
        engine: engine.engine
      });
      return;
    }

    const requested = url.pathname === "/" ? "/index.html" : decodeURIComponent(url.pathname);
    const filePath = normalize(join(root, requested));
    if (!filePath.startsWith(root)) {
      res.writeHead(403);
      res.end("Forbidden");
      return;
    }
    const body = await readFile(filePath);
    res.writeHead(200, {
      "Content-Type": types[extname(filePath)] ?? "application/octet-stream",
      "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
      "Pragma": "no-cache"
    });
    res.end(body);
  } catch {
    res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("Not found");
  }
}).listen(port, "127.0.0.1", () => {
  console.log(`Hex chess running at http://127.0.0.1:${port}/`);
});

function ensureEvolutionWorker() {
  if (evolutionWorker) return evolutionWorker;
  evolutionWorker = new Worker(new URL("./src/server-evolution-worker.js", import.meta.url), {
    workerData: { root }
  });
  evolutionWorker.on("message", (message) => {
    if (message?.status) evolutionWorkerStatusCache = message.status;
    if (message?.requestId && evolutionWorkerPending.has(message.requestId)) {
      evolutionWorkerPending.get(message.requestId)(message.status ?? evolutionWorkerStatusCache);
      evolutionWorkerPending.delete(message.requestId);
    }
  });
  evolutionWorker.on("error", (error) => {
    evolutionWorkerStatusCache = {
      ...evolutionWorkerStatusCache,
      ok: false,
      training: false,
      active: false,
      queued: false,
      lastError: error?.message ?? String(error),
      updatedAt: new Date().toISOString()
    };
  });
  evolutionWorker.on("exit", (code) => {
    evolutionWorker = null;
    if (code !== 0) {
      evolutionWorkerStatusCache = {
        ...evolutionWorkerStatusCache,
        ok: false,
        training: false,
        active: false,
        queued: false,
        lastError: `worker exited ${code}`,
        updatedAt: new Date().toISOString()
      };
    }
  });
  return evolutionWorker;
}

function requestEvolutionWorkerStatus(includeModel = false) {
  return postEvolutionWorkerCommand({ cmd: "status", includeModel }, 1200);
}

function postEvolutionWorkerCommand(command, timeoutMs = 1600) {
  const worker = ensureEvolutionWorker();
  const id = evolutionWorkerRequestId++;
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      evolutionWorkerPending.delete(id);
      resolve({
        ...evolutionWorkerStatusCache,
        stale: true,
        model: command.includeModel ? evolutionWorkerStatusCache.model : undefined
      });
    }, timeoutMs);
    evolutionWorkerPending.set(id, (status) => {
      clearTimeout(timer);
      resolve(status ?? evolutionWorkerStatusCache);
    });
    worker.postMessage({ ...command, id });
  });
}

function writeJson(res, status, payload) {
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type"
  });
  res.end(JSON.stringify(payload));
}

function readJsonBody(req, maxBytes = 2_000_000) {
  return new Promise((resolve, reject) => {
    let data = "";
    let bytes = 0;
    req.setEncoding("utf8");
    req.on("data", (chunk) => {
      bytes += Buffer.byteLength(chunk, "utf8");
      data += chunk;
      if (bytes > maxBytes) {
        reject(new Error("Request body too large"));
        req.destroy();
      }
    });
    req.on("end", () => {
      try {
        resolve(data ? JSON.parse(data) : {});
      } catch (error) {
        reject(error);
      }
    });
    req.on("error", reject);
  });
}

async function writeAtomicText(target, text) {
  const tmp = `${target}.tmp`;
  await writeFile(tmp, text, "utf8");
  await rename(tmp, target);
}

function validateEvolutionTeacher(model) {
  if (!model || typeof model !== "object" || Array.isArray(model)) {
    throw new Error("model must be a JSON object");
  }
  if (!model.states || typeof model.states !== "object" || Array.isArray(model.states)) {
    throw new Error("model must contain states table");
  }
  if (!model.moves || typeof model.moves !== "object" || Array.isArray(model.moves)) {
    throw new Error("model must contain moves table");
  }
  return {
    games: Number(model.games || 0),
    plies: Number(model.plies || 0),
    states: Object.keys(model.states).length,
    moves: Object.keys(model.moves).length,
    version: Number(model.version || 0),
    generation: Number(model.champion?.generation ?? model.tuning?.generation ?? 0),
    samples: Number(model.trainingStats?.samples || 0)
  };
}

