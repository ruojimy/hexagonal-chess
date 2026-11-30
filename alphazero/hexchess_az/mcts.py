from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn import functional as F

from .evolution_teacher import EvolutionTeacher
from .js_game import HexChessGame


@dataclass
class Node:
    state: dict | None
    prior: float = 0.0
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict[int, "Node"] = field(default_factory=dict)

    @property
    def value(self) -> float:
        return 0.0 if self.visit_count == 0 else self.value_sum / self.visit_count


class MCTS:
    def __init__(
        self,
        game: HexChessGame,
        net: torch.nn.Module,
        device: torch.device,
        sims: int = 96,
        cpuct: float = 1.35,
        evolution_teacher: EvolutionTeacher | None = None,
    ):
        self.game = game
        self.net = net
        self.device = device
        self.sims = sims
        self.cpuct = cpuct
        self.evolution_teacher = evolution_teacher

    @torch.no_grad()
    def search(self, state: dict) -> tuple[np.ndarray, list[int]]:
        root = Node(state=state)
        self._expand(root)
        for _ in range(self.sims):
            self._simulate(root)

        actions = list(root.children.keys())
        visits = np.array([root.children[action].visit_count for action in actions], dtype=np.float32)
        if visits.sum() <= 0:
            visits[:] = 1.0
        probs = visits / visits.sum()
        return probs, actions

    def _simulate(self, node: Node) -> float:
        assert node.state is not None
        terminal = self.game.terminal_value_for_turn(node.state)
        if terminal is not None:
            return terminal

        if not node.children:
            value = self._expand(node)
            node.visit_count += 1
            node.value_sum += value
            return value

        action, child = self._select_child(node)
        if child.state is None:
            child.state = self.game.step(node.state, action)
        value = -self._simulate(child)
        node.visit_count += 1
        node.value_sum += value
        return value

    def _select_child(self, node: Node) -> tuple[int, Node]:
        best_action = -1
        best_child: Node | None = None
        best_score = -float("inf")
        parent_visits = max(1, node.visit_count)
        for action, child in node.children.items():
            exploration = self.cpuct * child.prior * math.sqrt(parent_visits) / (1 + child.visit_count)
            score = -child.value + exploration
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child
        assert best_child is not None
        return best_action, best_child

    @torch.no_grad()
    def _expand(self, node: Node) -> float:
        assert node.state is not None
        legal_items = self.game.legal_action_items(node.state)
        if not legal_items:
            return 0.0
        legal = [int(item["action"]) for item in legal_items]

        encoded = torch.from_numpy(self.game.encode(node.state)).unsqueeze(0).to(self.device)
        logits, value = self.net(encoded)
        legal_tensor = torch.tensor(legal, dtype=torch.long, device=self.device)
        priors = F.softmax(logits[0, legal_tensor], dim=0).detach().cpu().numpy().tolist()
        if self.evolution_teacher:
            priors = self.evolution_teacher.apply_prior_bias(priors, node.state, legal_items)

        for action, prior in zip(legal, priors):
            node.children[int(action)] = Node(state=None, prior=float(prior))
        return float(value.item())


def choose_action(probs: np.ndarray, actions: list[int], temperature: float) -> int:
    if temperature <= 1e-6:
        return int(actions[int(np.argmax(probs))])
    adjusted = probs ** (1.0 / temperature)
    total = adjusted.sum()
    if not np.isfinite(total) or total <= 0:
        return int(actions[int(np.argmax(probs))])
    adjusted = adjusted / total
    return int(np.random.choice(actions, p=adjusted))
