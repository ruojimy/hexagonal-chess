// NNUE 式叶子评估网络：JS 侧前向推理。
// 权重由 alphazero/train_leaf_replay_nnue.py 训练并导出为 nnue_leaf_model.json；
// 本模块只做加载与逐局面打分，不参与训练。输出语义见 JSON 的 outputSemantics：
//   z = 原始输出（量纲近似 teacherScore，厘兵级）；tanh(z) = 先手视角胜率。

// node: 模块只在 Node 入口（server.js / 两个 worker）加载时动态引入；
// 静态 import 会污染浏览器端模块图（node: 协议无法解析 → 整页白屏）。

export const DEFAULT_NNUE_MODEL_PATH = "alphazero/nnue_leaf_model.json";

export async function loadNnueLeafModel(root, modelPath = null) {
  const { readFile } = await import("node:fs/promises");
  const { join } = await import("node:path");
  const target = join(root, modelPath ?? DEFAULT_NNUE_MODEL_PATH);
  const raw = JSON.parse(await readFile(target, "utf8"));
  return createNnueLeafModel(raw);
}

export function createNnueLeafModel(payload) {
  if (!payload || payload.version !== 1) {
    throw new Error("Unsupported nnue_leaf_model.json version");
  }
  if (payload.activation !== "silu") {
    throw new Error(`Unsupported NNUE activation: ${payload.activation}`);
  }
  const layers = payload.layers.map((layer) => ({
    w: layer.w.map((row) => Float64Array.from(row)),
    b: Float64Array.from(layer.b)
  }));
  for (let index = 0; index < layers.length - 1; index += 1) {
    const inputSize = layers[index].b.length;
    for (const row of layers[index + 1].w) {
      if (row.length !== inputSize) {
        throw new Error(`NNUE layer ${index + 1} width mismatch: expected ${inputSize}`);
      }
    }
  }
  return {
    layers,
    featureCount: payload.featureCount,
    hidden: Array.isArray(payload.hidden) ? payload.hidden.slice() : null,
    featureNames: payload.featureNames,
    teacherScale: payload.teacherScale ?? 1500,
    meta: payload.meta ?? null
  };
}



function forward(model, features, output) {
  const layers = model.layers;
  let input = features;
  for (let layerIndex = 0; layerIndex < layers.length; layerIndex += 1) {
    const layer = layers[layerIndex];
    const size = layer.b.length;
    const isLast = layerIndex === layers.length - 1;
    // 每层独立输出缓冲，避免与 input 别名（复用会破坏逐神经元求和）。
    const out = new Float64Array(size);
    const weights = layer.w;
    for (let neuron = 0; neuron < size; neuron += 1) {
      const row = weights[neuron];
      let sum = layer.b[neuron];
      for (let k = 0; k < row.length; k += 1) sum += row[k] * input[k];
      out[neuron] = isLast ? sum : silu(sum);
    }
    input = out;
  }
  output.z = input[0];
  return output;
}

function silu(x) {
  return x / (1 + Math.exp(-x));
}

export function createNnueLeafScorer(model) {
  if (!Number.isInteger(model.featureCount) || model.featureCount <= 0) {
    throw new Error("Invalid NNUE feature count");
  }
  const features = new Float64Array(model.featureCount);
  const result = { z: 0, winProb: 0 };
  return (rawFeatures) => {
    if (rawFeatures.length !== model.featureCount) {
      throw new Error(`NNUE expects ${model.featureCount} features, got ${rawFeatures.length}`);
    }
    for (let index = 0; index < model.featureCount; index += 1) {
      features[index] = Number(rawFeatures[index]) || 0;
    }
    forward(model, features, result);
    result.winProb = Math.tanh(result.z);
    return result;
  };
}

// ---- 进程级单例：由各入口（server.js / evolution worker / job worker）显式注入。

// tanh(z) ∈ [-1,1] 胜率映射到厘兵尺度的系数：满胜率 ≈ 半个后的价值摆动。
export const NNUE_LEAF_SCALE = 600;

let activeModel = null;
let activeScorer = null;

export function setNnueLeafModel(raw) {
  if (!raw) {
    activeModel = null;
    activeScorer = null;
    return null;
  }
  activeModel = createNnueLeafModel(raw);
  activeScorer = createNnueLeafScorer(activeModel);
  return activeModel;
}

export function getNnueLeafModel() {
  return activeModel;
}

// 返回厘兵尺度的叶子修正分（tanh(z) * NNUE_LEAF_SCALE）；未注入模型时返回 null。
export function scoreNnueLeaf(features) {
  if (!activeScorer) return null;
  return activeScorer(features).winProb * NNUE_LEAF_SCALE;
}
