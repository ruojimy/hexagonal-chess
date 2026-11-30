import assert from "node:assert/strict";
import { Worker } from "node:worker_threads";

const workerUrl = new URL("../src/server-evolution-job-worker.js", import.meta.url);
const workers = Array.from({ length: 3 }, () => new Worker(workerUrl));

try {
  const replies = await Promise.all(workers.map((worker, index) => ping(worker, index + 1)));
  assert.equal(replies.length, 3);
  assert.equal(new Set(replies.map((reply) => reply.threadId)).size, 3);
  assert.ok(replies.every((reply) => reply.type === "pong" && reply.threadId > 0));
  console.log(`worker pool smoke: ok (${replies.map((reply) => reply.threadId).join(", ")})`);
} finally {
  await Promise.all(workers.map((worker) => worker.terminate()));
}

const manager = new Worker(new URL("../src/server-evolution-worker.js", import.meta.url), {
  workerData: { root: process.cwd() }
});
try {
  const managerStatus = await requestManagerStatus(manager);
  assert.equal(managerStatus.training, false);
  assert.equal(managerStatus.active, false);
  assert.equal(managerStatus.workerCount, 0);
  assert.equal(managerStatus.batches, 0);
  console.log("worker manager idle smoke: ok");
} finally {
  await manager.terminate();
}

function ping(worker, id) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`worker ping ${id} timed out`));
    }, 5000);
    worker.once("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    worker.once("message", (message) => {
      clearTimeout(timer);
      resolve(message);
    });
    worker.postMessage({ cmd: "ping", id });
  });
}

function requestManagerStatus(worker) {
  return new Promise((resolve, reject) => {
    const id = 9876;
    const timer = setTimeout(() => reject(new Error("manager status timed out")), 5000);
    worker.once("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    worker.on("message", (message) => {
      if (message?.requestId !== id) return;
      clearTimeout(timer);
      resolve(message.status);
    });
    worker.postMessage({ cmd: "status", id });
  });
}
