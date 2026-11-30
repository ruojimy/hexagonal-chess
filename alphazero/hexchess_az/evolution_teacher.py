from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


PIECE_CODES = {
    "king": "K",
    "queen": "Q",
    "rook": "R",
    "bishop": "B",
    "knight": "N",
    "advisor": "A",
    "pawn": "P",
}


class EvolutionTeacher:
    """Weak opening-stage teacher from the browser self-evolution model.

    The browser model is useful for accelerating early AlphaZero evolution by
    nudging MCTS away from moves that the lightweight learner already found bad.
    It is intentionally limited to policy-prior shaping. Do not use it as a
    value target, board input, or terminal adjudicator. Very late deep training
    should disable this teacher so AlphaZero returns to pure self-discovery.
    """

    def __init__(self, path: str | Path | None, weight: float = 0.35, min_visits: int = 2):
        self.path = Path(path) if path else None
        self.weight = max(0.0, float(weight))
        self.min_visits = max(1, int(min_visits))
        self.moves: dict[str, dict[str, float]] = {}
        self.states: dict[str, dict[str, float]] = {}
        self.loaded = False
        self.summary: dict[str, Any] = {
            "enabled": False,
            "path": str(self.path) if self.path else None,
            "weight": self.weight,
            "min_visits": self.min_visits,
            "moves": 0,
            "states": 0,
        }
        if self.path and self.path.exists() and self.weight > 0:
            self._load()

    def _load(self) -> None:
        assert self.path is not None
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.moves = data.get("moves") if isinstance(data.get("moves"), dict) else {}
        self.states = data.get("states") if isinstance(data.get("states"), dict) else {}
        self.loaded = bool(self.moves)
        self.summary.update(
            {
                "enabled": self.loaded,
                "games": int(data.get("games") or 0),
                "plies": int(data.get("plies") or 0),
                "updatedAt": data.get("updatedAt"),
                "moves": len(self.moves),
                "states": len(self.states),
            }
        )

    def move_value(self, state: dict[str, Any], action_item: dict[str, Any]) -> float:
        if not self.loaded:
            return 0.0
        key = f"{state_signature(state)}>{move_signature(state, action_item)}"
        entry = self.moves.get(key)
        if not entry:
            return 0.0
        visits = float(entry.get("n") or 0.0)
        if visits < self.min_visits:
            return 0.0
        return max(-1.0, min(1.0, float(entry.get("w") or 0.0) / visits))

    def apply_prior_bias(self, priors: list[float], state: dict[str, Any], action_items: list[dict[str, Any]]) -> list[float]:
        if not self.loaded or self.weight <= 0:
            return priors
        biased = []
        touched = False
        for prior, item in zip(priors, action_items):
            value = self.move_value(state, item)
            if value:
                touched = True
            biased.append(float(prior) * math.exp(self.weight * value))
        total = sum(biased)
        if not touched or not math.isfinite(total) or total <= 0:
            return priors
        return [item / total for item in biased]


def state_signature(state: dict[str, Any]) -> str:
    pieces = ".".join(
        sorted(
            "".join(
                [
                    str(piece.get("side", "?"))[:1],
                    PIECE_CODES.get(str(piece.get("type")), "?"),
                    str(piece.get("c")),
                    str(piece.get("r")),
                    "1" if piece.get("moved") else "0",
                    "1" if piece.get("generated") else "0",
                ]
            )
            for piece in state.get("pieces", [])
        )
    )
    ep = state.get("enPassant")
    if ep:
        ep_key = "".join(
            [
                str(ep.get("moverSide", "?"))[:1],
                str(ep.get("fromC")),
                str(ep.get("fromR")),
                str(ep.get("toC")),
                str(ep.get("toR")),
            ]
        )
    else:
        ep_key = "-"
    return f"{str(state.get('turn', '?'))[:1]}|{pieces}|{ep_key}"


def move_signature(state: dict[str, Any], action_item: dict[str, Any]) -> str:
    piece = piece_at(state, int(action_item["from"]["c"]), int(action_item["from"]["r"]))
    piece_side = str(piece.get("side", "?"))[:1] if piece else "?"
    piece_type = PIECE_CODES.get(str(piece.get("type")) if piece else "", "?")
    return "".join(
        [
            piece_side,
            piece_type,
            str(action_item["from"]["c"]),
            str(action_item["from"]["r"]),
            str(action_item["to"]["c"]),
            str(action_item["to"]["r"]),
            "x" if action_item.get("captureId") else "-",
            "e" if action_item.get("enPassantCaptureId") else "-",
            "c" if action_item.get("castle") else "-",
            "s" if action_item.get("special") else "-",
        ]
    )


def piece_at(state: dict[str, Any], c: int, r: int) -> dict[str, Any] | None:
    for piece in state.get("pieces", []):
        if int(piece.get("c") or 0) == c and int(piece.get("r") or 0) == r:
            return piece
    return None
