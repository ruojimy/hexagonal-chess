# -*- coding: utf-8 -*-
"""NNUE 式叶子评估网络训练脚本。

消费 server-evolution-worker.js 落盘的叶样本 JSONL（alphazero/leaf_replay_dump.jsonl），
训练一个小型 MLP 替代线性叶子评估。每个样本包含：
    features[32]   与模型无关的公开信息特征（见 src/linearLeafFeatures.js）
    target         对局真实胜负（-1 绿胜 / 0 和棋 / +1 红胜，按视角标记）
    perspective    red | green
    teacherScore   引擎当时的静态评估分（辅助回归目标）
    ply            回合数

损失 = w_outcome * MSE(tanh(z), target) + w_teacher * MSE(z/S, clamp(teacherScore)/S)
其中 z 为网络原始输出，tanh(z) 解释为先手视角胜率（[-1,1]）。
和棋占比极高（约 97.8%），故对 |target|>0.5 的样本加权（--decisive-boost）。

用法（使用项目自带 venv）：
    .venv-nnue/Scripts/python.exe alphazero/train_leaf_replay_nnue.py
    .venv-nnue/Scripts/python.exe alphazero/train_leaf_replay_nnue.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "alphazero" / "leaf_replay_dump.jsonl"
DEFAULT_OUT_DIR = ROOT / "alphazero"

FEATURE_COUNT = 32
TEACHER_SCALE = 1500.0  # teacherScore 归一化尺度（约等于一个后的价值量级）
TEACHER_CLAMP = 6000.0

# 与 src/linearLeafFeatures.js 的 LINEAR_LEAF_FEATURE_NAMES 一致，仅作元数据记录。
FEATURE_NAMES = [
    "materialQueen", "materialRook", "materialBishop", "materialKnight",
    "materialAdvisor", "materialPawn", "centerKing", "centerQueen",
    "centerRook", "centerBishop", "centerKnight", "centerAdvisor",
    "centerPawn", "mobility", "captureTargets", "captureValue",
    "defendedPieces", "loosePieces", "pawnProgress", "connectedPawns",
    "isolatedPawns", "passedPawns", "kingShelter", "kingProximity",
    "kingAttackers", "development", "tempo", "hiddenMaterial",
    "darkRoyalAlive", "castlingRights", "enPassantTempo",
    "halfmoveMaterialPressure",
]


def load_samples(paths: list[Path]) -> list[dict]:
    samples: list[dict] = []
    seen: set[str] = set()
    skipped = duplicated = 0
    for path in paths:
        if not path.exists():
            print(f"[warn] 数据文件不存在，跳过: {path}")
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                features = record.get("features")
                target = record.get("target")
                if (
                    not isinstance(features, list)
                    or len(features) != FEATURE_COUNT
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in features)
                    or not isinstance(target, (int, float)) or not math.isfinite(target)
                ):
                    skipped += 1
                    continue
                sample = {
                    "features": [float(v) for v in features],
                    "target": max(-1.0, min(1.0, float(target))),
                    "teacherScore": float(record.get("teacherScore") or 0.0),
                    "ply": int(record.get("ply") or 0),
                    "perspective": record.get("perspective", "?"),
                    "variant": record.get("variant", "classic"),
                }
                digest = hashlib.sha1(json.dumps(sample, sort_keys=True).encode()).hexdigest()
                if digest in seen:
                    duplicated += 1
                    continue
                seen.add(digest)
                samples.append(sample)
    print(f"加载 {len(samples)} 个样本（跳过损坏 {skipped}，去重 {duplicated}）")
    return samples


def make_synthetic_samples(count: int, seed: int = 7) -> list[dict]:
    """生成合成数据用于流水线自测：胜负由线性真值 + 噪声产生。"""
    rng = random.Random(seed)
    truth = [rng.uniform(-1.5, 1.5) for _ in range(FEATURE_COUNT)]
    samples: list[dict] = []
    for _ in range(count):
        features = [rng.gauss(0.0, 1.0) for _ in range(FEATURE_COUNT)]
        raw = sum(f * w for f, w in zip(features, truth)) + rng.gauss(0.0, 0.8)
        win_prob = 1.0 / (1.0 + math.exp(-raw))
        target = 2.0 * win_prob - 1.0
        if abs(target) < 0.04:
            target = 0.0
        teacher = raw * 400.0
        samples.append({
            "features": features,
            "target": target,
            "teacherScore": teacher,
            "ply": rng.randint(1, 90),
            "perspective": rng.choice(["red", "green"]),
            "variant": "classic",
        })
    return samples


class LeafNnue(nn.Module):
    def __init__(self, hidden=(128, 64)):
        super().__init__()
        layers: list[nn.Module] = []
        previous = FEATURE_COUNT
        for width in hidden:
            layers.append(nn.Linear(previous, width))
            layers.append(nn.SiLU())
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.body = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.body(features).squeeze(-1)


def build_tensors(samples: list[dict], device: torch.device):
    features = torch.tensor([s["features"] for s in samples], dtype=torch.float32, device=device)
    targets = torch.tensor([s["target"] for s in samples], dtype=torch.float32, device=device)
    teacher = torch.tensor(
        [max(-TEACHER_CLAMP, min(TEACHER_CLAMP, s["teacherScore"])) for s in samples],
        dtype=torch.float32,
        device=device,
    )
    return features, targets, teacher


def evaluate(model: LeafNnue, tensors, weights) -> tuple[float, float, float]:
    features, targets, teacher = tensors
    model.eval()
    with torch.no_grad():
        z = model(features)
        outcome_mse = nn.functional.mse_loss(torch.tanh(z), targets).item()
        teacher_mse = nn.functional.mse_loss(z / TEACHER_SCALE, teacher / TEACHER_SCALE).item()
        decisive = targets.abs() > 0.5
        if decisive.any():
            agreement = ((torch.tanh(z[decisive]) * targets[decisive]) > 0).float().mean().item()
        else:
            agreement = float("nan")
    return outcome_mse, teacher_mse, agreement


def train(args) -> None:
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else args.device if args.device != "auto" else "cpu"
    )
    print(f"设备: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    if args.selftest:
        samples = make_synthetic_samples(args.selftest_count)
    else:
        samples = load_samples([Path(p) for p in args.data])
    if len(samples) < 200:
        print("[error] 有效样本不足 200，先让 v29 训练跑一段时间积累回放数据。")
        sys.exit(2)

    rng = random.Random(args.seed)
    rng.shuffle(samples)
    val_count = max(64, int(len(samples) * args.val_ratio))
    val_samples = samples[:val_count]
    train_samples = samples[val_count:]
    train_tensors = build_tensors(train_samples, device)
    val_tensors = build_tensors(val_samples, device)
    print(f"训练集 {len(train_samples)} / 验证集 {len(val_samples)}")

    model = LeafNnue(hidden=tuple(args.hidden)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    decisive_boost = torch.where(
        train_tensors[1].abs() > 0.5,
        torch.tensor(args.decisive_boost, device=device),
        torch.tensor(1.0, device=device),
    )

    best_val = float("inf")
    best_epoch = -1
    steps_per_epoch = max(1, math.ceil(len(train_samples) / args.batch_size))
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_samples), device=device)
        epoch_loss = 0.0
        for start in range(0, len(train_samples), args.batch_size):
            index = permutation[start:start + args.batch_size]
            optimizer.zero_grad()
            z = model(train_tensors[0][index])
            outcomes = train_tensors[1][index]
            teachers = train_tensors[2][index]
            batch_weight = decisive_boost[index]
            loss_outcome = (nn.functional.mse_loss(torch.tanh(z), outcomes, reduction="none") * batch_weight).mean()
            loss_teacher = nn.functional.mse_loss(z / TEACHER_SCALE, teachers / TEACHER_SCALE)
            loss = args.w_outcome * loss_outcome + args.w_teacher * loss_teacher
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(index)
        scheduler.step()
        val_outcome, val_teacher, val_agree = evaluate(model, val_tensors, None)
        marker = ""
        if val_outcome < best_val:
            best_val = val_outcome
            best_epoch = epoch
            marker = "  <-- best"
            save_checkpoint(model, args, {
                "valOutcomeMse": val_outcome,
                "valTeacherMse": val_teacher,
                "valDecisiveAgreement": val_agree,
                "epoch": epoch,
                "featureNames": FEATURE_NAMES,
                "teacherScale": TEACHER_SCALE,
            })
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"epoch {epoch:3d} | loss {epoch_loss / len(train_samples):.5f} "
                f"| val(outcome) {val_outcome:.5f} | val(teacher) {val_teacher:.5f} "
                f"| decisive 一致率 {val_agree:.3f}{marker}"
            )

    print(f"训练完成。最佳验证 outcome MSE {best_val:.5f}（epoch {best_epoch}）")
    report_path = args.out / "nnue_leaf_train_report.json"
    report = {
        "bestValOutcomeMse": best_val,
        "bestEpoch": best_epoch,
        "samples": len(samples),
        "trainSamples": len(train_samples),
        "valSamples": len(val_samples),
        "device": str(device),
        "hidden": list(args.hidden),
        "epochs": args.epochs,
        "selftest": bool(args.selftest),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告已写入 {report_path}")
    print(f"权重已写入 {args.out / 'nnue_leaf_model.pt'}")


def save_checkpoint(model: LeafNnue, args, metadata: dict) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"stateDict": model.state_dict(), "config": {"hidden": list(args.hidden)}, "meta": metadata},
               args.out / "nnue_leaf_model.pt")
    export_json_model(model, args, metadata)


def export_json_model(model: LeafNnue, args, metadata: dict) -> None:
    """导出 JS 可直接加载的权重 JSON（含 JS↔Python 前向对拍自测数据）。"""
    layers = []
    for module in model.body:
        if isinstance(module, nn.Linear):
            layers.append({
                "w": [[round(float(v), 7) for v in row] for row in module.weight.detach()],
                "b": [round(float(v), 7) for v in module.bias.detach()],
            })
    rng = random.Random(1234567)
    self_inputs = [[rng.uniform(-1.5, 1.5) for _ in range(FEATURE_COUNT)] for _ in range(4)]
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        z = model(torch.tensor(self_inputs, dtype=torch.float32, device=device))
    self_outputs = [round(float(v), 6) for v in z]
    payload = {
        "version": 1,
        "activation": "silu",
        "hidden": list(args.hidden),
        "featureNames": FEATURE_NAMES,
        "featureCount": FEATURE_COUNT,
        "outputSemantics": {
            "z": "原始输出，量纲近似 teacherScore（厘兵级）",
            "winProb": "tanh(z)，[-1,1] 先手视角胜率",
        },
        "teacherScale": TEACHER_SCALE,
        "selfTest": {"inputs": self_inputs, "outputs": self_outputs},
        "layers": layers,
        "meta": metadata,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "nnue_leaf_model.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="*", default=[str(DEFAULT_DATA)], help="叶样本 JSONL 路径（可多个）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="输出目录")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    parser.add_argument("--w-outcome", type=float, default=1.0, help="胜负标签损失权重")
    parser.add_argument("--w-teacher", type=float, default=0.4, help="teacherScore 回归损失权重")
    parser.add_argument("--decisive-boost", type=float, default=3.0, help="分出胜负样本的损失加权")
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--selftest", action="store_true", help="使用合成数据自测流水线")
    parser.add_argument("--selftest-count", type=int, default=4000)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
