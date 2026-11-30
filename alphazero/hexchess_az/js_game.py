from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .config import WORKER_PATH


PIECE_PLANES = {
    ("red", "king"): 0,
    ("red", "queen"): 1,
    ("red", "rook"): 2,
    ("red", "bishop"): 3,
    ("red", "knight"): 4,
    ("red", "advisor"): 5,
    ("red", "pawn"): 6,
    ("green", "king"): 7,
    ("green", "queen"): 8,
    ("green", "rook"): 9,
    ("green", "bishop"): 10,
    ("green", "knight"): 11,
    ("green", "advisor"): 12,
    ("green", "pawn"): 13,
}

PIECE_VALUES = {
    "queen": 9.0,
    "rook": 6.0,
    "bishop": 3.0,
    "knight": 3.0,
    "advisor": 3.0,
    "pawn": 1.0,
    "king": 0.0,
}


class HexChessGame:
    def __init__(self, node: str = "node", worker_path: Path = WORKER_PATH):
        self.node = node
        self.worker_path = Path(worker_path)
        self._lock = threading.Lock()
        self._next_id = 1
        self.proc = None
        self._start_worker()
        self.info = self.request({"cmd": "info"})
        self.board_size = int(self.info["boardSize"])
        self.action_size = int(self.info["actionSize"])

    def _start_worker(self) -> None:
        self.proc = subprocess.Popen(
            [self.node, str(self.worker_path)],
            cwd=str(self.worker_path.parents[2]),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            last_error = ""
            for attempt in range(2):
                if not self.proc or self.proc.poll() is not None:
                    stderr = self.proc.stderr.read() if self.proc and self.proc.stderr else ""
                    last_error = f"rules worker exited: {stderr}"
                    self._start_worker()
                request_payload = dict(payload)
                request_payload["id"] = self._next_id
                self._next_id += 1
                assert self.proc.stdin is not None
                assert self.proc.stdout is not None
                try:
                    self.proc.stdin.write(json.dumps(request_payload, ensure_ascii=False) + "\n")
                    self.proc.stdin.flush()
                    line = self.proc.stdout.readline()
                except BrokenPipeError as error:
                    last_error = f"rules worker pipe broke: {error}"
                    self._start_worker()
                    continue
                if not line:
                    stderr = self.proc.stderr.read() if self.proc.stderr else ""
                    last_error = f"rules worker returned no data: {stderr}"
                    self._start_worker()
                    continue
                result = json.loads(line)
                if not result.get("ok"):
                    raise RuntimeError(result.get("error", "unknown rules worker error"))
                return result
            raise RuntimeError(last_error or "rules worker failed")

    def init_state(self) -> dict[str, Any]:
        return self.request({"cmd": "init"})["state"]

    def legal_actions(self, state: dict[str, Any]) -> list[int]:
        return [item["action"] for item in self.request({"cmd": "legal", "state": state})["actions"]]

    def legal_action_items(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        return self.request({"cmd": "legal", "state": state})["actions"]

    def step(self, state: dict[str, Any], action: int) -> dict[str, Any]:
        return self.request({"cmd": "step", "state": state, "action": int(action)})["state"]

    def terminal_value_for_turn(self, state: dict[str, Any]) -> float | None:
        winner = state.get("winner")
        if not winner:
            return None
        if winner == "draw":
            return 0.0
        return 1.0 if winner == state.get("turn") else -1.0

    def outcome_for_side(self, state: dict[str, Any], side: str) -> float:
        winner = state.get("winner")
        if winner == "draw" or not winner:
            return 0.0
        return 1.0 if winner == side else -1.0

    def material_score_for_side(self, state: dict[str, Any], side: str) -> float:
        score = 0.0
        for piece in state.get("pieces", []):
            value = PIECE_VALUES.get(piece.get("type"), 0.0)
            score += value if piece.get("side") == side else -value
        return score

    def material_adjudication_leader(self, state: dict[str, Any], threshold: float = 4.0) -> str | None:
        red_score = self.material_score_for_side(state, "red")
        if red_score > threshold:
            return "red"
        if red_score < -threshold:
            return "green"
        return None

    def truncated_material_outcome_for_side(self, state: dict[str, Any], side: str, threshold: float = 4.0) -> float:
        """Resolve only max-ply truncated games with a material tiebreak.

        This is deliberately used only when assigning the final self-play target
        value after a game hits the ply cap or the delayed material adjudicator
        fires. It must not be used in encode(), neural-network inputs, MCTS leaf
        evaluation, move priors, or any live search heuristic; otherwise
        AlphaZero would be taught our hand-written material preference instead
        of discovering piece value from self-play.

        Treat this, and any future browser self-evolution teacher, as an
        early-stage accelerator only. Very late deep training should roll this
        guidance back so the model's final understanding comes from self-play.
        """
        score = self.material_score_for_side(state, side)
        if score > threshold:
            return 1.0
        if score < -threshold:
            return -1.0
        return 0.0

    def encode(self, state: dict[str, Any]) -> np.ndarray:
        planes = np.zeros((18, self.board_size, self.board_size), dtype=np.float32)
        for piece in state["pieces"]:
            plane = PIECE_PLANES.get((piece["side"], piece["type"]))
            if plane is None:
                continue
            r = int(piece["r"]) - 1
            c = int(piece["c"]) - 1
            planes[plane, r, c] = 1.0
            if piece.get("moved"):
                planes[14, r, c] = 1.0
            if piece.get("generated"):
                planes[15, r, c] = 1.0
        planes[16, :, :] = 1.0 if state.get("turn") == "red" else 0.0
        planes[17, :, :] = min(float(state.get("halfmoveClock") or 0) / 60.0, 1.0)
        return planes

    @staticmethod
    def state_key(state: dict[str, Any]) -> str:
        pieces = sorted(
            (
                p["side"],
                p["type"],
                p["c"],
                p["r"],
                int(bool(p.get("moved"))),
                int(bool(p.get("generated"))),
            )
            for p in state["pieces"]
        )
        ep = state.get("enPassant") or "-"
        return json.dumps([state.get("turn"), pieces, ep], ensure_ascii=False, separators=(",", ":"))
