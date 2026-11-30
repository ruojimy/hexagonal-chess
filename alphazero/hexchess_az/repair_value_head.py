from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import torch

from .config import CHECKPOINT_DIR, TrainConfig
from .model import HexChessNet


def reset_module_parameters(module: torch.nn.Module) -> None:
    for child in module.modules():
        reset_parameters = getattr(child, "reset_parameters", None)
        if callable(reset_parameters):
                reset_parameters()


def make_optimizer(net: HexChessNet, cfg: TrainConfig) -> torch.optim.Optimizer:
    value_params = []
    main_params = []
    for name, parameter in net.named_parameters():
        if name.startswith("value_"):
            value_params.append(parameter)
        else:
            main_params.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": main_params, "lr": cfg.learning_rate},
            {"params": value_params, "lr": cfg.value_learning_rate},
        ],
        weight_decay=cfg.weight_decay,
    )


def repair_value_head(checkpoint_path: Path) -> dict[str, object]:
    checkpoint_path = checkpoint_path.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = dict(checkpoint.get("config") or {})
    cfg = TrainConfig(
        channels=int(config.get("channels", TrainConfig.channels)),
        residual_blocks=int(config.get("residual_blocks", TrainConfig.residual_blocks)),
    )
    action_size = int(config.get("action_size", TrainConfig.action_size))
    net = HexChessNet(cfg.input_planes, cfg.channels, cfg.residual_blocks, action_size)
    net.load_state_dict(checkpoint["model"])

    reset_module_parameters(net.value_conv)
    net.value_fc1.reset_parameters()
    torch.nn.init.zeros_(net.value_fc2.weight)
    torch.nn.init.zeros_(net.value_fc2.bias)

    optimizer = make_optimizer(net, cfg)

    backup_path = checkpoint_path.with_name(f"{checkpoint_path.stem}.before-value-reset-{datetime.now().strftime('%Y%m%d-%H%M%S')}{checkpoint_path.suffix}")
    shutil.copy2(checkpoint_path, backup_path)
    checkpoint["model"] = net.state_dict()
    checkpoint["optimizer"] = optimizer.state_dict()
    checkpoint["value_head_reset_at"] = datetime.now().isoformat(timespec="seconds")
    torch.save(checkpoint, checkpoint_path)

    iteration = int(checkpoint.get("iteration") or 0)
    if checkpoint_path.name == "latest.pt" and iteration > 0:
        iter_path = CHECKPOINT_DIR / f"hexchess_az_iter_{iteration:04d}.pt"
        if iter_path.exists():
            iter_backup = iter_path.with_name(f"{iter_path.stem}.before-value-reset-{datetime.now().strftime('%Y%m%d-%H%M%S')}{iter_path.suffix}")
            shutil.copy2(iter_path, iter_backup)
            torch.save(checkpoint, iter_path)

    return {
        "checkpoint": str(checkpoint_path),
        "backup": str(backup_path),
        "iteration": iteration,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reset a saturated AlphaZero value head without touching policy/trunk weights.")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_DIR / "latest.pt"))
    args = parser.parse_args()
    print(repair_value_head(Path(args.checkpoint)))


if __name__ == "__main__":
    main()
