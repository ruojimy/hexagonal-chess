from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import CHECKPOINT_DIR, TrainConfig
from .js_game import HexChessGame
from .model import HexChessNet, count_parameters
from .replay import Example, ReplayBuffer
from .train import load_checkpoint, make_optimizer, save_checkpoint, train_steps


def outcome_for_side(winner: str | None, side: str) -> float:
    if not winner or winner == "draw":
        return 0.0
    return 1.0 if winner == side else -1.0


def normalize_policy(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    actions = record.get("actions") or [record.get("action")]
    probs = record.get("probs")
    if probs is None:
        probs = [1.0]
    pairs = [
        (int(action), float(prob))
        for action, prob in zip(actions, probs)
        if action is not None and float(prob) > 0
    ]
    if not pairs:
        raise ValueError("arena record has no usable policy target")
    merged: dict[int, float] = {}
    for action, prob in pairs:
        merged[action] = merged.get(action, 0.0) + prob
    action_array = np.array(list(merged.keys()), dtype=np.int64)
    prob_array = np.array(list(merged.values()), dtype=np.float32)
    total = float(prob_array.sum())
    if not np.isfinite(total) or total <= 0:
        prob_array[:] = 1.0 / len(prob_array)
    else:
        prob_array /= total
    return action_array, prob_array


class ArenaTrainer:
    def __init__(self, cfg: TrainConfig, args: argparse.Namespace):
        self.cfg = cfg
        self.args = args
        if args.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(args.device)
        self.game = HexChessGame()
        self.net = HexChessNet(cfg.input_planes, cfg.channels, cfg.residual_blocks, cfg.action_size).to(self.device)
        self.optimizer = make_optimizer(self.net, cfg)
        self.iteration = 0
        latest = CHECKPOINT_DIR / "latest.pt"
        if latest.exists():
            self.iteration = load_checkpoint(latest, self.net, self.optimizer, self.device)
        self.buffer = ReplayBuffer(cfg.replay_size, cfg.action_size)
        self.inbox: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max(1, int(args.max_queued_games)))
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.games = 0
        self.examples = 0
        self.train_batches = 0

    def close(self) -> None:
        self.game.close()

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "device": str(self.device),
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "parameters": count_parameters(self.net),
            "iteration": self.iteration,
            "buffer": len(self.buffer),
            "queuedGames": self.inbox.qsize(),
            "maxQueuedGames": self.inbox.maxsize,
            "games": self.games,
            "examples": self.examples,
            "trainBatches": self.train_batches,
        }

    def enqueue_game(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            self.inbox.put(payload, block=False)
        except queue.Full:
            return {"ok": False, "error": "arena queue full", "queued": self.inbox.qsize(), "maxQueuedGames": self.inbox.maxsize}
        return {"ok": True, "queued": self.inbox.qsize()}

    def consume_game(self, payload: dict[str, Any]) -> None:
        winner = payload.get("winner")
        records = payload.get("records") or []
        examples: list[Example] = []
        for record in records:
            state = record.get("state")
            side = record.get("side") or state.get("turn")
            if not state or not side:
                continue
            actions, probs = normalize_policy(record)
            # Arena teacher moves are useful as value-labeled positions, but
            # they should not become one-hot policy targets for AlphaZero. The
            # policy head should learn from AlphaZero/MCTS visit distributions;
            # the teacher only supplies opposition and outcome pressure here.
            # This is intentionally a whitelist: any new or missing arena source
            # gets value-only treatment until it explicitly proves it carries an
            # AlphaZero/MCTS policy target.
            policy_weight = 1.0 if record.get("source") == "alphazero" else 0.0
            examples.append(
                Example(
                    planes=self.game.encode(state),
                    actions=actions,
                    probs=probs,
                    value=outcome_for_side(winner, side),
                    policy_weight=policy_weight,
                )
            )
        if not examples:
            return
        with self.lock:
            self.buffer.add_many(examples)
            self.games += 1
            self.examples += len(examples)

    def training_loop(self) -> None:
        deadline = time.monotonic() + self.args.time_limit_minutes * 60 if self.args.time_limit_minutes else None
        last_train = 0.0
        while not self.stop_event.is_set():
            if deadline and time.monotonic() >= deadline:
                break
            try:
                payload = self.inbox.get(timeout=1.0)
                self.consume_game(payload)
            except queue.Empty:
                pass

            with self.lock:
                ready = len(self.buffer) >= self.args.min_examples
            if not ready or time.monotonic() - last_train < self.args.train_interval_seconds:
                continue

            with self.lock:
                self.cfg.train_steps_per_iter = self.args.train_steps_per_batch
                self.cfg.save_every_batches = max(1, int(self.args.save_every_batches))
                metrics = train_steps(self.net, self.optimizer, self.buffer, self.cfg, self.device)
                self.iteration += 1
                self.train_batches += 1
                if self.train_batches % self.cfg.save_every_batches == 0:
                    save_checkpoint(CHECKPOINT_DIR / f"hexchess_az_iter_{self.iteration:04d}.pt", self.net, self.optimizer, self.cfg, self.iteration)
                    save_checkpoint(CHECKPOINT_DIR / "latest.pt", self.net, self.optimizer, self.cfg, self.iteration)
                report = {
                    "arenaBatch": self.train_batches,
                    "iteration": self.iteration,
                    "games": self.games,
                    "examples": self.examples,
                    "buffer": len(self.buffer),
                    **metrics,
                }
            print(json.dumps(report, ensure_ascii=False), flush=True)
            last_train = time.monotonic()

        with self.lock:
            save_checkpoint(CHECKPOINT_DIR / f"hexchess_az_iter_{self.iteration:04d}.pt", self.net, self.optimizer, self.cfg, self.iteration)
            save_checkpoint(CHECKPOINT_DIR / "latest.pt", self.net, self.optimizer, self.cfg, self.iteration)
            print(json.dumps({"stopped": "time_limit", **self.health()}, ensure_ascii=False), flush=True)


def make_handler(trainer: ArenaTrainer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self._send_json(200, {"ok": True})

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                self._send_json(200, trainer.health())
            else:
                self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            try:
                if self.path != "/arena-game":
                    self._send_json(404, {"ok": False, "error": "not found"})
                    return
                length = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                result = trainer.enqueue_game(payload)
                self._send_json(200 if result.get("ok") else 429, result)
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AlphaZero from arena games against the browser self-evolution AI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8792)
    parser.add_argument("--time-limit-minutes", type=float, default=240)
    parser.add_argument("--channels", type=int, default=96)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--replay-size", type=int, default=500000)
    parser.add_argument("--train-steps-per-batch", type=int, default=48)
    parser.add_argument("--train-interval-seconds", type=float, default=6)
    parser.add_argument("--min-examples", type=int, default=768)
    parser.add_argument("--save-every-batches", type=int, default=1)
    parser.add_argument("--max-queued-games", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.00035)
    parser.add_argument("--value-learning-rate", type=float, default=0.00003)
    parser.add_argument("--value-loss-weight", type=float, default=0.18)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        channels=args.channels,
        residual_blocks=args.blocks,
        batch_size=args.batch_size,
        replay_size=args.replay_size,
        learning_rate=args.learning_rate,
        value_learning_rate=args.value_learning_rate,
        value_loss_weight=args.value_loss_weight,
        save_every_batches=max(1, int(args.save_every_batches)),
        amp=not args.no_amp,
    )
    trainer = ArenaTrainer(cfg, args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(trainer))
    worker = threading.Thread(target=trainer.training_loop, daemon=True)
    worker.start()
    print(json.dumps({"ok": True, "url": f"http://{args.host}:{args.port}", **trainer.health()}, ensure_ascii=False), flush=True)
    try:
        server.serve_forever()
    finally:
        trainer.stop_event.set()
        worker.join(timeout=10)
        trainer.close()
        server.server_close()


if __name__ == "__main__":
    main()
