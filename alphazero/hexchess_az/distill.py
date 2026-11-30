from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.nn import functional as F

from .config import CHECKPOINT_DIR, TrainConfig
from .js_game import HexChessGame
from .model import HexChessNet, count_parameters
from .train import load_checkpoint, make_optimizer, resolve_device, save_checkpoint, set_seed


ROOT = Path(__file__).resolve().parents[2]


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_records(path: Path, max_samples: int | None, seed: int) -> list[dict]:
    records = list(iter_jsonl(path))
    if max_samples is not None and max_samples > 0 and len(records) > max_samples:
        rng = random.Random(seed)
        records = rng.sample(records, max_samples)
    return records


def encode_records(game: HexChessGame, records: list[dict], action_size: int) -> tuple[np.ndarray, np.ndarray]:
    planes = []
    actions = []
    skipped = 0
    for record in records:
        action = int(record["action"])
        if action < 0 or action >= action_size:
            skipped += 1
            continue
        planes.append(game.encode(record["state"]))
        actions.append(action)
    if not planes:
        raise RuntimeError(f"no usable teacher samples; skipped={skipped}")
    return np.stack(planes).astype(np.float32), np.array(actions, dtype=np.int64)


def batch_indices(size: int, batch_size: int, rng: np.random.Generator) -> Iterable[np.ndarray]:
    indices = np.arange(size)
    rng.shuffle(indices)
    for start in range(0, size, batch_size):
        yield indices[start : start + batch_size]


def train_epoch(
    net: HexChessNet,
    optimizer: torch.optim.Optimizer,
    planes: np.ndarray,
    actions: np.ndarray,
    batch_size: int,
    device: torch.device,
    amp: bool,
    rng: np.random.Generator,
) -> dict[str, float]:
    net.train()
    scaler = torch.amp.GradScaler(device.type, enabled=amp and device.type == "cuda")
    losses = []
    top1_hits = 0
    top5_hits = 0
    seen = 0

    for indices in batch_indices(len(actions), batch_size, rng):
      batch_planes = torch.from_numpy(planes[indices]).to(device, non_blocking=True)
      batch_actions = torch.from_numpy(actions[indices]).to(device, non_blocking=True)

      optimizer.zero_grad(set_to_none=True)
      with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
          logits, _value = net(batch_planes)
          # Phase-0 distillation is deliberately policy-only. The value head is
          # left untouched here so bad student-vs-teacher final outcomes cannot
          # teach the net that winning material positions are losing positions.
          loss = F.cross_entropy(logits, batch_actions)

      scaler.scale(loss).backward()
      scaler.step(optimizer)
      scaler.update()

      with torch.no_grad():
          top = torch.topk(logits.detach(), k=min(5, logits.shape[1]), dim=1).indices
          top1_hits += int((top[:, 0] == batch_actions).sum().item())
          top5_hits += int((top == batch_actions.unsqueeze(1)).any(dim=1).sum().item())
          seen += int(batch_actions.numel())
          losses.append(float(loss.detach().cpu()))

    return {
        "policy_loss": float(np.mean(losses)),
        "top1": top1_hits / max(1, seen),
        "top5": top5_hits / max(1, seen),
    }


def evaluate(
    net: HexChessNet,
    planes: np.ndarray,
    actions: np.ndarray,
    batch_size: int,
    device: torch.device,
    amp: bool,
) -> dict[str, float]:
    net.eval()
    losses = []
    top1_hits = 0
    top5_hits = 0
    seen = 0
    with torch.no_grad():
        for start in range(0, len(actions), batch_size):
            batch_planes = torch.from_numpy(planes[start : start + batch_size]).to(device, non_blocking=True)
            batch_actions = torch.from_numpy(actions[start : start + batch_size]).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits, _value = net(batch_planes)
                loss = F.cross_entropy(logits, batch_actions)
            top = torch.topk(logits, k=min(5, logits.shape[1]), dim=1).indices
            top1_hits += int((top[:, 0] == batch_actions).sum().item())
            top5_hits += int((top == batch_actions.unsqueeze(1)).any(dim=1).sum().item())
            seen += int(batch_actions.numel())
            losses.append(float(loss.detach().cpu()))
    return {
        "eval_policy_loss": float(np.mean(losses)),
        "eval_top1": top1_hits / max(1, seen),
        "eval_top5": top5_hits / max(1, seen),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Policy-only teacher distillation for the hex-chess AlphaZero net.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--blocks", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--eval-split", type=float, default=0.05)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--latest-only", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=20260615)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    game = HexChessGame()
    try:
        cfg = TrainConfig()
        if args.channels is not None:
            cfg.channels = args.channels
        if args.blocks is not None:
            cfg.residual_blocks = args.blocks
        cfg.learning_rate = args.learning_rate
        cfg.value_learning_rate = min(cfg.value_learning_rate, args.learning_rate)
        cfg.batch_size = args.batch_size
        cfg.amp = not args.no_amp
        cfg.device = args.device

        net = HexChessNet(cfg.input_planes, cfg.channels, cfg.residual_blocks, cfg.action_size).to(device)
        optimizer = make_optimizer(net, cfg)
        start_iteration = 0
        latest = CHECKPOINT_DIR / "latest.pt"
        if args.resume and latest.exists():
            start_iteration = load_checkpoint(latest, net, optimizer, device)
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate

        records = load_records(Path(args.data), args.max_samples, args.seed)
        planes, actions = encode_records(game, records, cfg.action_size)
        rng = np.random.default_rng(args.seed)
        order = np.arange(len(actions))
        rng.shuffle(order)
        planes = planes[order]
        actions = actions[order]

        eval_count = int(len(actions) * max(0.0, min(0.4, args.eval_split)))
        if eval_count > 0 and len(actions) - eval_count >= 1:
            eval_planes = planes[:eval_count]
            eval_actions = actions[:eval_count]
            train_planes = planes[eval_count:]
            train_actions = actions[eval_count:]
        else:
            eval_planes = planes
            eval_actions = actions
            train_planes = planes
            train_actions = actions

        print(json.dumps({
            "phase": "distill_start",
            "device": str(device),
            "samples": int(len(actions)),
            "train_samples": int(len(train_actions)),
            "eval_samples": int(len(eval_actions)),
            "parameters": count_parameters(net),
            "resume_iteration": start_iteration,
            "policy_only": True,
        }, ensure_ascii=False))

        for epoch in range(1, args.epochs + 1):
            started = time.time()
            metrics = train_epoch(
                net,
                optimizer,
                train_planes,
                train_actions,
                args.batch_size,
                device,
                cfg.amp,
                rng,
            )
            eval_metrics = evaluate(net, eval_planes, eval_actions, args.batch_size, device, cfg.amp)
            iteration = start_iteration + epoch
            payload = {
                "phase": "distill_epoch",
                "epoch": epoch,
                "iteration": iteration,
                "seconds": round(time.time() - started, 2),
                **metrics,
                **eval_metrics,
            }
            print(json.dumps(payload, ensure_ascii=False))

            if not args.smoke and epoch % max(1, args.checkpoint_every) == 0:
                save_cfg = replace(cfg)
                save_checkpoint(CHECKPOINT_DIR / "latest.pt", net, optimizer, save_cfg, iteration)
                if not args.latest_only:
                    save_checkpoint(CHECKPOINT_DIR / f"hexchess_az_distill_{iteration:04d}.pt", net, optimizer, save_cfg, iteration)

        if args.smoke:
            print(json.dumps({"phase": "distill_smoke_done", "checkpoint_written": False}, ensure_ascii=False))
        else:
            print(json.dumps({"phase": "distill_done", "checkpoint": str(CHECKPOINT_DIR / "latest.pt")}, ensure_ascii=False))
    finally:
        game.close()


if __name__ == "__main__":
    main()
