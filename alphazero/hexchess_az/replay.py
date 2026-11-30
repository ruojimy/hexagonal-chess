from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Example:
    planes: np.ndarray
    actions: np.ndarray
    probs: np.ndarray
    value: float
    policy_weight: float = 1.0


class ReplayBuffer:
    def __init__(self, capacity: int, action_size: int):
        self.capacity = capacity
        self.action_size = action_size
        self.items: deque[Example] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.items)

    def add_many(self, examples: list[Example]) -> None:
        self.items.extend(examples)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = random.sample(self.items, min(batch_size, len(self.items)))
        planes = torch.tensor(np.stack([item.planes for item in batch]), dtype=torch.float32)
        policy = torch.zeros((len(batch), self.action_size), dtype=torch.float32)
        value = torch.tensor([item.value for item in batch], dtype=torch.float32)
        policy_weight = torch.tensor([item.policy_weight for item in batch], dtype=torch.float32)

        for row, item in enumerate(batch):
            policy[row, torch.tensor(item.actions, dtype=torch.long)] = torch.tensor(item.probs, dtype=torch.float32)
        return planes, policy, value, policy_weight
