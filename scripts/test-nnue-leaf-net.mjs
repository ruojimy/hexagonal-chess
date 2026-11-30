// NNUE 叶子网络 JS↔Python 对拍测试。
// 前置：alphazero/nnue_leaf_model.json 存在（由 train_leaf_replay_nnue.py 生成，
//       含 selfTest 输入/期望输出）。JSON 里的权重被 round 到 7 位小数，
//       因此 JS(float64) 与 Python(float32) 的前向输出允许 1e-3 绝对误差。

import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { createNnueLeafModel, createNnueLeafScorer } from "../src/nnueLeafNet.js";

const root = join(fileURLToPath(new URL(".", import.meta.url)), "..");
const modelPath = process.argv[2] ?? "nnue_leaf_model.json";
const raw = JSON.parse(await readFile(join(root, "alphazero", modelPath), "utf8"));
const model = createNnueLeafModel(raw);
const scorer = createNnueLeafScorer(model);
const tolerance = 1e-3;

if (!raw.selfTest || !Array.isArray(raw.selfTest.inputs) || !raw.selfTest.inputs.length) {
  console.error("模型 JSON 缺少 selfTest 数据，无法对拍");
  process.exit(2);
}

let maxAbsDiff = 0;
for (let index = 0; index < raw.selfTest.inputs.length; index += 1) {
  const input = raw.selfTest.inputs[index];
  const expected = raw.selfTest.outputs[index];
  const actual = scorer(input);
  const diff = Math.abs(actual.z - expected);
  maxAbsDiff = Math.max(maxAbsDiff, diff);
  const ok = diff <= tolerance ? "OK " : "FAIL";
  console.log(`${ok} case ${index}: js=${actual.z.toFixed(6)} py=${expected.toFixed(6)} diff=${diff.toExponential(2)}`);
}

console.log(`maxAbsDiff = ${maxAbsDiff.toExponential(3)} (tolerance ${tolerance})`);
if (maxAbsDiff > tolerance) {
  console.error("对拍失败：JS 与 Python 前向输出超出容差");
  process.exit(1);
}
console.log("NNUE JS 前向与 Python 训练侧一致 ✔");
