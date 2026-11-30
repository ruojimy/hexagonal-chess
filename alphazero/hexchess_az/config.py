from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WORKER_PATH = ROOT / "alphazero" / "js" / "rules_worker.mjs"
CHECKPOINT_DIR = ROOT / "alphazero" / "checkpoints"


@dataclass
class TrainConfig:
    board_size: int = 10
    action_size: int = 10000
    input_planes: int = 18
    channels: int = 96
    residual_blocks: int = 8
    self_play_games: int = 20
    self_play_workers: int = 1
    max_plies: int = 180
    mcts_sims: int = 96
    cpuct: float = 1.35
    replay_size: int = 50000
    batch_size: int = 256
    train_steps_per_iter: int = 120
    learning_rate: float = 2e-3
    value_learning_rate: float = 5e-5
    value_loss_weight: float = 0.25
    weight_decay: float = 1e-4
    temperature_plies: int = 20
    truncated_value_scale: float = 0.35
    truncated_material_threshold: float = 4.0
    # Early-training scaffold only. Browser self-evolution guidance and this
    # material adjudicator can speed up the first evolution stages, but very
    # late deep training should disable or greatly relax them so AlphaZero
    # discovers piece value and sacrifice logic from self-play alone.
    material_adjudication_enabled: bool = True
    material_adjudication_grace_plies: int = 10
    material_adjudication_min_plies: int = 0
    evolution_teacher_path: str | None = None
    evolution_teacher_weight: float = 0.35
    evolution_teacher_min_visits: int = 2
    checkpoint_every: int = 1
    save_every_batches: int = 1
    device: str = "auto"
    amp: bool = True
    seed: int = 20260607
