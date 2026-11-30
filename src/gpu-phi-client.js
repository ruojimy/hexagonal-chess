import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { join, resolve } from "node:path";

const PROTOCOL_VERSION = 1;
// CUDA initialization can be slow when a previous training process has just
// released the device.  This only delays fallback; it never changes the CPU
// arena promotion path.
const DEFAULT_START_TIMEOUT_MS = 60000;
const DEFAULT_SCORE_TIMEOUT_MS = 30000;

export class PhiWtClient {
  constructor(options = {}) {
    this.root = resolve(options.root ?? process.cwd());
    // Python discovery: prefer the newest project venv, fall back to the legacy
    // one, and only then report the preferred (missing) path in errors.
    this.pythonPath = resolve(
      options.pythonPath ??
        [".venv-nnue", ".venv-az"]
          .map((venvDir) => join(this.root, venvDir, "Scripts", "python.exe"))
          .find((candidate) => existsSync(candidate)) ??
        join(this.root, ".venv-nnue", "Scripts", "python.exe")
    );
    this.scriptPath = resolve(options.scriptPath ?? join(this.root, "alphazero", "phi_wt_service.py"));
    this.device = options.device === "cpu" ? "cpu" : options.device === "cuda" ? "cuda" : "auto";
    this.process = null;
    this.frameChunks = [];
    this.frameBytes = 0;
    this.frameHeaderLength = null;
    this.frameHeader = null;
    this.pending = new Map();
    this.nextId = 1;
    this.hello = null;
    this.stderr = "";
    this.startedAt = null;
    this.requests = 0;
    this.failures = 0;
    this.lastScore = null;
    this.startPromise = null;
  }

  async start(timeoutMs = DEFAULT_START_TIMEOUT_MS) {
    if (this.hello?.ok && this.process && !this.process.killed) return this.hello;
    if (this.startPromise) return this.startPromise;
    if (!existsSync(this.pythonPath)) throw new Error(`Phi-WT Python runtime not found: ${this.pythonPath}`);
    if (!existsSync(this.scriptPath)) throw new Error(`Phi-WT service not found: ${this.scriptPath}`);

    this.startPromise = new Promise((resolveStart, rejectStart) => {
      let settled = false;
      const finish = (error, hello = null) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        this.startPromise = null;
        if (error) rejectStart(error);
        else resolveStart(hello);
      };
      const timer = setTimeout(() => {
        finish(new Error(`Phi-WT service did not become ready within ${timeoutMs} ms`));
        this.kill();
      }, timeoutMs);

      const child = spawn(this.pythonPath, ["-u", this.scriptPath, "--device", this.device], {
        cwd: this.root,
        windowsHide: true,
        stdio: ["pipe", "pipe", "pipe"]
      });
      this.process = child;
      this.startedAt = new Date().toISOString();
      child.stdout.on("data", (chunk) => this.consume(chunk, (message) => {
        if (message.type !== "hello") return;
        if (!message.ok || message.protocol !== PROTOCOL_VERSION) {
          finish(new Error(message.error || `Unsupported Phi-WT protocol ${message.protocol}`));
          this.kill();
          return;
        }
        this.hello = message;
        finish(null, message);
      }));
      child.stderr.on("data", (chunk) => {
        this.stderr = `${this.stderr}${chunk.toString("utf8")}`.slice(-16000);
      });
      child.on("error", (error) => {
        finish(error);
        this.failAll(error);
      });
      child.on("exit", (code, signal) => {
        const error = new Error(`Phi-WT service exited (${code ?? signal ?? "unknown"})`);
        if (!settled) finish(error);
        this.failAll(error);
        this.process = null;
        this.hello = null;
      });
    });
    return this.startPromise;
  }

  async score(phiInput, weightInput, rows, features, candidates, options = {}) {
    await this.start(options.startTimeoutMs);
    const phi = asFloat32Array(phiInput);
    const weights = asFloat32Array(weightInput);
    if (phi.length !== rows * features) throw new Error(`Phi length ${phi.length} != ${rows}*${features}`);
    if (weights.length !== candidates * features) throw new Error(`W length ${weights.length} != ${candidates}*${features}`);
    const id = this.nextId++;
    const phiBytes = Buffer.from(phi.buffer, phi.byteOffset, phi.byteLength);
    const weightBytes = Buffer.from(weights.buffer, weights.byteOffset, weights.byteLength);
    const payload = Buffer.concat([phiBytes, weightBytes]);
    const header = {
      cmd: "score",
      id,
      rows,
      features,
      candidates,
      payloadBytes: payload.length
    };
    this.requests += 1;
    const started = performance.now();
    return new Promise((resolveScore, rejectScore) => {
      const timeoutMs = Math.max(1000, Number(options.timeoutMs) || DEFAULT_SCORE_TIMEOUT_MS);
      const timer = setTimeout(() => {
        this.pending.delete(id);
        this.failures += 1;
        rejectScore(new Error(`Phi-WT request ${id} timed out after ${timeoutMs} ms`));
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (message) => {
          clearTimeout(timer);
          const scores = float32ArrayFromBuffer(message.payload);
          const result = {
            ...message,
            payload: undefined,
            scores,
            roundTripMs: performance.now() - started
          };
          this.lastScore = summarizeScore(result);
          resolveScore(result);
        },
        reject: (error) => {
          clearTimeout(timer);
          this.failures += 1;
          rejectScore(error);
        }
      });
      this.writeFrame(header, payload);
    });
  }

  async mlpScore(featuresInput, rows, features, options = {}) {
    await this.start(options.startTimeoutMs);
    if (!this.hello?.mlp) throw new Error("Phi-WT service has no NNUE leaf model loaded");
    const features_ = asFloat32Array(featuresInput);
    if (features_.length !== rows * features) throw new Error(`MLP features length ${features_.length} != ${rows}*${features}`);
    const id = this.nextId++;
    const payload = Buffer.from(features_.buffer, features_.byteOffset, features_.byteLength);
    const header = {
      cmd: "mlp_score",
      id,
      rows,
      features,
      payloadBytes: payload.length
    };
    this.requests += 1;
    const started = performance.now();
    return new Promise((resolveScore, rejectScore) => {
      const timeoutMs = Math.max(1000, Number(options.timeoutMs) || DEFAULT_SCORE_TIMEOUT_MS);
      const timer = setTimeout(() => {
        this.pending.delete(id);
        this.failures += 1;
        rejectScore(new Error(`Phi-WT MLP request ${id} timed out after ${timeoutMs} ms`));
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (message) => {
          clearTimeout(timer);
          const z = float32ArrayFromBuffer(message.payload);
          const result = {
            ...message,
            payload: undefined,
            z,
            roundTripMs: performance.now() - started
          };
          this.lastScore = summarizeScore(result);
          resolveScore(result);
        },
        reject: (error) => {
          clearTimeout(timer);
          this.failures += 1;
          rejectScore(error);
        }
      });
      this.writeFrame(header, payload);
    });
  }

  status() {
    return {
      available: Boolean(this.hello?.ok),
      active: Boolean(this.process && !this.process.killed),
      protocol: this.hello?.protocol ?? null,
      pid: this.hello?.pid ?? null,
      device: this.hello?.device ?? null,
      deviceName: this.hello?.deviceName ?? null,
      cuda: Boolean(this.hello?.cuda),
      mlp: Boolean(this.hello?.mlp),
      mlpMeta: this.hello?.mlpMeta ?? null,
      torch: this.hello?.torch ?? null,
      startedAt: this.startedAt,
      requests: this.requests,
      failures: this.failures,
      pending: this.pending.size,
      lastScore: this.lastScore,
      lastError: this.stderr.trim().split(/\r?\n/).at(-1) ?? ""
    };
  }

  async close(timeoutMs = 3000) {
    if (!this.process || this.process.killed) return;
    const id = this.nextId++;
    const exited = new Promise((resolveExit) => this.process?.once("exit", resolveExit));
    this.writeFrame({ cmd: "shutdown", id, payloadBytes: 0 });
    await Promise.race([
      exited,
      new Promise((resolveTimeout) => setTimeout(resolveTimeout, timeoutMs))
    ]);
    if (this.process) this.kill();
  }

  kill() {
    if (this.process && !this.process.killed) this.process.kill();
  }

  writeFrame(header, payload = Buffer.alloc(0)) {
    if (!this.process?.stdin?.writable) throw new Error("Phi-WT service stdin is not writable");
    const encoded = Buffer.from(JSON.stringify(header), "utf8");
    const prefix = Buffer.allocUnsafe(4);
    prefix.writeUInt32LE(encoded.length, 0);
    this.process.stdin.write(Buffer.concat([prefix, encoded, payload]));
  }

  consume(chunk, onHello) {
    this.frameChunks.push(chunk);
    this.frameBytes += chunk.length;
    while (true) {
      if (this.frameHeaderLength === null) {
        if (this.frameBytes < 4) return;
        this.frameHeaderLength = this.takeFrameBytes(4).readUInt32LE(0);
        if (this.frameHeaderLength < 1 || this.frameHeaderLength > 1_048_576) {
          this.kill();
          this.failAll(new Error(`Invalid Phi-WT response header length ${this.frameHeaderLength}`));
          return;
        }
      }
      if (!this.frameHeader) {
        if (this.frameBytes < this.frameHeaderLength) return;
        try {
          this.frameHeader = JSON.parse(this.takeFrameBytes(this.frameHeaderLength).toString("utf8"));
        } catch (error) {
          this.kill();
          this.failAll(error);
          return;
        }
      }
      const payloadBytes = Number(this.frameHeader.payloadBytes) || 0;
      if (this.frameBytes < payloadBytes) return;
      const message = this.frameHeader;
      message.payload = this.takeFrameBytes(payloadBytes);
      this.frameHeaderLength = null;
      this.frameHeader = null;
      if (message.type === "hello") {
        onHello(message);
        continue;
      }
      const pending = this.pending.get(message.id);
      if (!pending) continue;
      this.pending.delete(message.id);
      if (!message.ok) pending.reject(new Error(message.error || "Phi-WT service request failed"));
      else pending.resolve(message);
    }
  }

  takeFrameBytes(size) {
    if (size === 0) return Buffer.alloc(0);
    if (size > this.frameBytes) throw new Error("Phi-WT frame underflow");
    const first = this.frameChunks[0];
    if (first.length === size) {
      this.frameChunks.shift();
      this.frameBytes -= size;
      return first;
    }
    if (first.length > size) {
      const result = first.subarray(0, size);
      this.frameChunks[0] = first.subarray(size);
      this.frameBytes -= size;
      return result;
    }
    const result = Buffer.allocUnsafe(size);
    let offset = 0;
    while (offset < size) {
      const next = this.frameChunks[0];
      const take = Math.min(next.length, size - offset);
      next.copy(result, offset, 0, take);
      offset += take;
      if (take === next.length) this.frameChunks.shift();
      else this.frameChunks[0] = next.subarray(take);
    }
    this.frameBytes -= size;
    return result;
  }

  failAll(error) {
    for (const pending of this.pending.values()) pending.reject(error);
    this.pending.clear();
  }
}

export function scorePhiWtCpu(phiInput, weightInput, rows, features, candidates) {
  const phi = asFloat32Array(phiInput);
  const weights = asFloat32Array(weightInput);
  const scores = new Float32Array(rows * candidates);
  for (let row = 0; row < rows; row += 1) {
    for (let candidate = 0; candidate < candidates; candidate += 1) {
      let score = 0;
      const phiOffset = row * features;
      const weightOffset = candidate * features;
      for (let feature = 0; feature < features; feature += 1) {
        score += phi[phiOffset + feature] * weights[weightOffset + feature];
      }
      scores[row * candidates + candidate] = score;
    }
  }
  return scores;
}

export function maxAbsoluteDifference(left, right) {
  if (left.length !== right.length) return Infinity;
  let maximum = 0;
  for (let index = 0; index < left.length; index += 1) {
    maximum = Math.max(maximum, Math.abs(left[index] - right[index]));
  }
  return maximum;
}

function asFloat32Array(value) {
  if (value instanceof Float32Array) return value;
  if (ArrayBuffer.isView(value)) return new Float32Array(value.buffer, value.byteOffset, value.byteLength / 4);
  return Float32Array.from(value ?? []);
}

function float32ArrayFromBuffer(buffer) {
  const copy = Uint8Array.from(buffer);
  return new Float32Array(copy.buffer);
}

function summarizeScore(result) {
  return {
    rows: result.rows,
    features: result.features,
    candidates: result.candidates,
    kernelMs: result.kernelMs,
    transferInMs: result.transferInMs,
    transferOutMs: result.transferOutMs,
    serviceMs: result.serviceMs,
    roundTripMs: result.roundTripMs,
    at: new Date().toISOString()
  };
}
