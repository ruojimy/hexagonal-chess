from __future__ import annotations

import argparse
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import CHECKPOINT_DIR, TrainConfig
from .js_game import HexChessGame
from .mcts import MCTS, choose_action
from .model import HexChessNet, count_parameters


class AlphaZeroEngine:
    def __init__(self, cfg: TrainConfig, checkpoint: Path, mcts_sims: int):
        self.cfg = cfg
        self.checkpoint = checkpoint
        self.mcts_sims = mcts_sims
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = HexChessNet(cfg.input_planes, cfg.channels, cfg.residual_blocks, cfg.action_size).to(self.device)
        self.net.eval()
        self.game = HexChessGame()
        self.lock = threading.Lock()
        self.checkpoint_mtime = 0.0
        self.iteration = 0
        self.loaded = False
        self.load_checkpoint_if_changed(force=True)

    def close(self) -> None:
        self.game.close()

    def load_checkpoint_if_changed(self, force: bool = False) -> None:
        if not self.checkpoint.exists():
            return
        mtime = self.checkpoint.stat().st_mtime
        if not force and mtime <= self.checkpoint_mtime:
            return
        try:
            checkpoint = torch.load(self.checkpoint, map_location=self.device)
            self.net.load_state_dict(checkpoint["model"])
            self.net.eval()
            self.checkpoint_mtime = mtime
            self.iteration = int(checkpoint.get("iteration") or 0)
            self.loaded = True
        except Exception:
            return

    def health(self) -> dict[str, Any]:
        self.load_checkpoint_if_changed()
        return {
            "ok": True,
            "device": str(self.device),
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "parameters": count_parameters(self.net),
            "checkpoint": str(self.checkpoint),
            "checkpointLoaded": self.loaded,
            "iteration": self.iteration,
            "mctsSims": self.mcts_sims,
        }

    @torch.no_grad()
    def root_policy(self, state: dict[str, Any], actions: list[int]) -> np.ndarray:
        if not actions:
            return np.array([], dtype=np.float32)
        encoded = torch.from_numpy(self.game.encode(state)).unsqueeze(0).to(self.device)
        logits, _ = self.net(encoded)
        legal_tensor = torch.tensor(actions, dtype=torch.long, device=self.device)
        return torch.softmax(logits[0, legal_tensor], dim=0).detach().cpu().numpy().astype(np.float32)

    def play_distribution(self, state: dict[str, Any], probs: np.ndarray, actions: list[int], temperature: float) -> np.ndarray:
        ply = len(state.get("moveLog") or [])
        priors = self.root_policy(state, actions)
        if len(priors) != len(probs) or float(priors.sum()) <= 0:
            priors = np.full_like(probs, 1.0 / max(1, len(probs)))
        priors = priors / max(float(priors.sum()), 1e-9)
        visits = probs / max(float(probs.sum()), 1e-9)
        collapsed = float(visits.max()) > 0.95

        if ply < 16:
            noise = np.random.dirichlet(np.full(len(actions), 0.45, dtype=np.float32)).astype(np.float32)
            if collapsed:
                mixed = 0.12 * visits + 0.18 * priors + 0.70 * noise
                temperature = max(temperature, 1.0)
                top_n = min(14, len(actions))
            else:
                mixed = 0.45 * visits + 0.30 * priors + 0.25 * noise
                temperature = max(temperature, 0.7)
                top_n = min(10, len(actions))
        elif ply < 40:
            mixed = 0.70 * visits + 0.25 * priors + 0.05 / max(1, len(actions))
            top_n = min(6, len(actions))
        else:
            mixed = 0.88 * visits + 0.12 * priors
            top_n = min(4, len(actions))

        top_indices = np.argsort(mixed)[-top_n:]
        filtered = np.zeros_like(mixed, dtype=np.float32)
        filtered[top_indices] = mixed[top_indices]
        if float(filtered.sum()) <= 0:
            filtered[top_indices] = 1.0
        filtered = filtered / float(filtered.sum())
        if temperature <= 1e-6:
            hard = np.zeros_like(filtered)
            hard[int(np.argmax(filtered))] = 1.0
            return hard
        adjusted = filtered ** (1.0 / max(temperature, 1e-6))
        total = float(adjusted.sum())
        if not np.isfinite(total) or total <= 0:
            return filtered
        return adjusted / total

    def choose_move(self, state: dict[str, Any], temperature: float = 0.05, include_policy: bool = False) -> dict[str, Any]:
        with self.lock:
            self.load_checkpoint_if_changed()
            mcts = MCTS(self.game, self.net, self.device, sims=self.mcts_sims, cpuct=self.cfg.cpuct)
            probs, actions = mcts.search(state)
            if not actions:
                return {"move": None, "reason": "no legal moves"}
            play_probs = self.play_distribution(state, probs, actions, temperature)
            legal = self.game.request({"cmd": "legal", "state": state})["actions"]
            action = choose_action(play_probs, actions, 1.0)
            item = next((entry for entry in legal if int(entry["action"]) == int(action)), None)
            if item is None:
                item = random.choice(legal)
                action = int(item["action"])
            action_index = actions.index(action) if action in actions else int(np.argmax(probs))
            payload = {
                "move": {
                    "action": int(action),
                    "pieceId": item.get("pieceId"),
                    "from": item.get("from"),
                    "to": item.get("to"),
                    "promotion": {"type": "queen"},
                },
                "policy": {
                    "probability": float(play_probs[action_index]),
                    "mctsProbability": float(probs[action_index]),
                    "legalActions": len(actions),
                },
                "engine": self.health(),
            }
            if include_policy:
                payload["policyTarget"] = {
                    "actions": [int(entry) for entry in actions],
                    "probs": [float(entry) for entry in probs],
                    "playProbs": [float(entry) for entry in play_probs],
                }
            return payload


def make_handler(engine: AlphaZeroEngine):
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
                self._send_json(200, engine.health())
            else:
                self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path.startswith("/move"):
                    result = engine.choose_move(
                        payload["state"],
                        temperature=float(payload.get("temperature", 0.05)),
                        include_policy=bool(payload.get("includePolicy", False)),
                    )
                    self._send_json(200, {"ok": True, **result})
                else:
                    self._send_json(404, {"ok": False, "error": "not found"})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local AlphaZero engine service for the hex chess web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_DIR / "latest.pt"))
    parser.add_argument("--mcts-sims", type=int, default=96)
    parser.add_argument("--channels", type=int, default=96)
    parser.add_argument("--blocks", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(channels=args.channels, residual_blocks=args.blocks)
    engine = AlphaZeroEngine(cfg, Path(args.checkpoint), args.mcts_sims)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(json.dumps({"ok": True, "url": f"http://{args.host}:{args.port}", **engine.health()}, ensure_ascii=False), flush=True)
    try:
        server.serve_forever()
    finally:
        engine.close()
        server.server_close()


if __name__ == "__main__":
    main()
