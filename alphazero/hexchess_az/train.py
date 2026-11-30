from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .config import CHECKPOINT_DIR, TrainConfig
from .evolution_teacher import EvolutionTeacher
from .js_game import HexChessGame
from .mcts import MCTS, choose_action
from .model import HexChessNet, count_parameters
from .replay import Example, ReplayBuffer


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def classify_self_play_result(
    game: HexChessGame,
    state: dict,
    truncated: bool,
    material_adjudicated_winner: str | None,
    threshold: float,
) -> dict[str, str]:
    if material_adjudicated_winner:
        return {"winner": material_adjudicated_winner, "reason": "material_adjudication"}

    winner = state.get("winner")
    if winner:
        return {"winner": str(winner), "reason": "terminal"}

    if truncated:
        red_outcome = game.truncated_material_outcome_for_side(state, "red", threshold)
        if red_outcome > 0:
            return {"winner": "red", "reason": "max_plies_material"}
        if red_outcome < 0:
            return {"winner": "green", "reason": "max_plies_material"}
        return {"winner": "draw", "reason": "max_plies_draw"}

    return {"winner": "draw", "reason": "unknown"}


def self_play_game(game: HexChessGame, mcts: MCTS, cfg: TrainConfig) -> tuple[list[Example], dict[str, str]]:
    state = game.init_state()
    records = []
    ply = 0
    material_warning_side: str | None = None
    material_warning_ply = 0
    material_adjudicated_winner: str | None = None

    while not state.get("winner") and ply < cfg.max_plies:
        probs, actions = mcts.search(state)
        temperature = 1.0 if ply < cfg.temperature_plies else 0.05
        records.append(
            {
                "planes": game.encode(state),
                "actions": np.array(actions, dtype=np.int64),
                "probs": probs.astype(np.float32),
                "side": state["turn"],
            }
        )
        action = choose_action(probs, actions, temperature)
        state = game.step(state, action)
        ply += 1
        # Auxiliary-guidance lifecycle: early runs may use a delayed material
        # referee, and future runs may also use the browser self-evolution AI as
        # a weak teacher, to avoid wasting compute on obvious piece donations.
        # This is training-wheel logic. In very late deep training, turn it off
        # or relax it heavily so AlphaZero's policy/value heads rediscover the
        # game's long-term values entirely from self-play outcomes.
        if (
            cfg.material_adjudication_enabled
            and not state.get("winner")
            and ply >= cfg.material_adjudication_min_plies
        ):
            leader = game.material_adjudication_leader(state, cfg.truncated_material_threshold)
            if leader is None:
                material_warning_side = None
                material_warning_ply = 0
            elif leader != material_warning_side:
                material_warning_side = leader
                material_warning_ply = ply
            elif ply - material_warning_ply >= cfg.material_adjudication_grace_plies:
                material_adjudicated_winner = leader
                break

    truncated = not state.get("winner")

    result = classify_self_play_result(
        game,
        state,
        truncated,
        material_adjudicated_winner,
        cfg.truncated_material_threshold,
    )

    examples = []
    for record in records:
        if material_adjudicated_winner:
            # This is a delayed referee decision, not search knowledge: the
            # material table only labels the completed self-play game after a
            # sustained advantage survives the grace window. It must stay out of
            # MCTS and network inputs so sacrificial attacks can still be learned
            # from real wins when the model becomes strong enough to find them.
            # Late-stage runs should phase this scaffold out.
            value = 1.0 if material_adjudicated_winner == record["side"] else -1.0
        else:
            # Material is a referee-only tiebreak for games stopped by max_plies.
            # It is intentionally applied only here, when the final value label is
            # created. Do not feed this handcrafted score into planes, MCTS leaf
            # values, policy targets, or move selection; AlphaZero should still
            # learn piece value from self-play instead of being given our material
            # table as part of its position understanding. Late-stage runs should
            # disable this shortcut when the model is ready for pure discovery.
            value = (
                game.truncated_material_outcome_for_side(state, record["side"], cfg.truncated_material_threshold)
                if truncated
                else game.outcome_for_side(state, record["side"])
            )
        examples.append(
            Example(
                planes=record["planes"],
                actions=record["actions"],
                probs=record["probs"],
                value=value,
            )
        )
    return examples, result


def empty_result_stats() -> dict[str, int]:
    return {
        "games": 0,
        "red_wins": 0,
        "green_wins": 0,
        "draws": 0,
        "terminal": 0,
        "material_adjudications": 0,
        "max_plies_material": 0,
        "max_plies_draws": 0,
        "unknown": 0,
    }


def update_result_stats(stats: dict[str, int], result: dict[str, str]) -> None:
    winner = result.get("winner")
    reason = result.get("reason", "unknown")
    stats["games"] += 1
    if winner == "red":
        stats["red_wins"] += 1
    elif winner == "green":
        stats["green_wins"] += 1
    else:
        stats["draws"] += 1

    if reason == "terminal":
        stats["terminal"] += 1
    elif reason == "material_adjudication":
        stats["material_adjudications"] += 1
    elif reason == "max_plies_material":
        stats["max_plies_material"] += 1
    elif reason == "max_plies_draw":
        stats["max_plies_draws"] += 1
    else:
        stats["unknown"] += 1


def result_stats_payload(stats: dict[str, int]) -> dict[str, float | int]:
    games = max(1, stats["games"])
    red_wins = stats["red_wins"]
    green_wins = stats["green_wins"]
    draws = stats["draws"]
    return {
        **stats,
        "red_win_pct": round(red_wins * 100 / games, 2),
        "green_win_pct": round(green_wins * 100 / games, 2),
        "draw_pct": round(draws * 100 / games, 2),
        "red_score_pct": round((red_wins + draws * 0.5) * 100 / games, 2),
        "green_score_pct": round((green_wins + draws * 0.5) * 100 / games, 2),
    }


def train_steps(
    net: HexChessNet,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    cfg: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    net.train()
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp and device.type == "cuda")
    policy_losses = []
    value_losses = []
    value_pred_means = []
    value_pred_abs_means = []
    target_value_means = []
    target_value_abs_means = []
    policy_weight_means = []

    for _ in range(cfg.train_steps_per_iter):
        planes, target_policy, target_value, policy_weight = buffer.sample(cfg.batch_size)
        planes = planes.to(device, non_blocking=True)
        target_policy = target_policy.to(device, non_blocking=True)
        target_value = target_value.to(device, non_blocking=True)
        policy_weight = policy_weight.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg.amp and device.type == "cuda"):
            logits, value = net(planes)
            per_item_policy_loss = -(target_policy * F.log_softmax(logits, dim=1)).sum(dim=1)
            policy_loss = (per_item_policy_loss * policy_weight).sum() / policy_weight.sum().clamp_min(1.0)
            value_loss = F.mse_loss(value, target_value)
            loss = policy_loss + cfg.value_loss_weight * value_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        policy_losses.append(float(policy_loss.detach().cpu()))
        value_losses.append(float(value_loss.detach().cpu()))
        policy_weight_means.append(float(policy_weight.detach().float().mean().cpu()))
        value_pred_means.append(float(value.detach().float().mean().cpu()))
        value_pred_abs_means.append(float(value.detach().float().abs().mean().cpu()))
        target_value_means.append(float(target_value.detach().float().mean().cpu()))
        target_value_abs_means.append(float(target_value.detach().float().abs().mean().cpu()))

    return {
        "policy_loss": float(np.mean(policy_losses)),
        "value_loss": float(np.mean(value_losses)),
        "policy_weight_mean": float(np.mean(policy_weight_means)),
        "value_pred_mean": float(np.mean(value_pred_means)),
        "value_pred_abs_mean": float(np.mean(value_pred_abs_means)),
        "target_value_mean": float(np.mean(target_value_means)),
        "target_value_abs_mean": float(np.mean(target_value_abs_means)),
    }


def self_play_game_in_worker(net: HexChessNet, device: torch.device, cfg: TrainConfig) -> tuple[list[Example], dict[str, str]]:
    game = HexChessGame()
    try:
        teacher = EvolutionTeacher(cfg.evolution_teacher_path, cfg.evolution_teacher_weight, cfg.evolution_teacher_min_visits)
        mcts = MCTS(game, net, device, sims=cfg.mcts_sims, cpuct=cfg.cpuct, evolution_teacher=teacher)
        return self_play_game(game, mcts, cfg)
    finally:
        game.close()


def save_checkpoint(path: Path, net: HexChessNet, optimizer: torch.optim.Optimizer, cfg: TrainConfig, iteration: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "iteration": iteration,
            "config": cfg.__dict__,
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint(path: Path, net: HexChessNet, optimizer: torch.optim.Optimizer, device: torch.device) -> int:
    checkpoint = torch.load(path, map_location=device)
    net.load_state_dict(checkpoint["model"])
    try:
        optimizer.load_state_dict(checkpoint["optimizer"])
    except ValueError:
        pass
    return int(checkpoint.get("iteration") or 0)


def apply_configured_learning_rates(optimizer: torch.optim.Optimizer, cfg: TrainConfig) -> None:
    if optimizer.param_groups:
        optimizer.param_groups[0]["lr"] = cfg.learning_rate
    if len(optimizer.param_groups) > 1:
        optimizer.param_groups[1]["lr"] = cfg.value_learning_rate


def run_training(
    cfg: TrainConfig,
    iterations: int,
    smoke: bool = False,
    resume: bool = False,
    time_limit_minutes: float | None = None,
) -> None:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    game = HexChessGame()
    net = HexChessNet(cfg.input_planes, cfg.channels, cfg.residual_blocks, cfg.action_size).to(device)
    optimizer = make_optimizer(net, cfg)
    buffer = ReplayBuffer(cfg.replay_size, cfg.action_size)
    start_iteration = 0
    evolution_teacher = EvolutionTeacher(
        cfg.evolution_teacher_path,
        cfg.evolution_teacher_weight,
        cfg.evolution_teacher_min_visits,
    )

    if smoke:
        cfg.self_play_games = 1
        cfg.max_plies = 8
        cfg.mcts_sims = 4
        cfg.train_steps_per_iter = 1
        cfg.batch_size = 4
        resume = False

    latest_checkpoint = CHECKPOINT_DIR / "latest.pt"
    if resume and latest_checkpoint.exists():
        start_iteration = load_checkpoint(latest_checkpoint, net, optimizer, device)
        apply_configured_learning_rates(optimizer, cfg)
    deadline = time.monotonic() + time_limit_minutes * 60 if time_limit_minutes else None

    print(json.dumps({
        "device": str(device),
        "cuda": torch.cuda.is_available(),
        "parameters": count_parameters(net),
        "action_size": game.action_size,
        "smoke": smoke,
        "resume": resume,
        "start_iteration": start_iteration,
        "time_limit_minutes": time_limit_minutes,
        "max_plies": cfg.max_plies,
        "mcts_sims": cfg.mcts_sims,
        "self_play_games": cfg.self_play_games,
        "self_play_workers": cfg.self_play_workers,
        "replay_size": cfg.replay_size,
        "truncated_material_threshold": cfg.truncated_material_threshold,
        "material_adjudication_enabled": cfg.material_adjudication_enabled,
        "material_adjudication_grace_plies": cfg.material_adjudication_grace_plies,
        "material_adjudication_min_plies": cfg.material_adjudication_min_plies,
        "evolution_teacher": evolution_teacher.summary,
    }, ensure_ascii=False))

    try:
        for iteration in range(start_iteration + 1, start_iteration + iterations + 1):
            if deadline and time.monotonic() >= deadline:
                print(json.dumps({"stopped": "time_limit", "next_iteration": iteration}, ensure_ascii=False))
                break
            net.eval()
            new_examples: list[Example] = []
            result_stats = empty_result_stats()
            workers = max(1, min(cfg.self_play_workers, cfg.self_play_games))
            if workers == 1:
                mcts = MCTS(game, net, device, sims=cfg.mcts_sims, cpuct=cfg.cpuct, evolution_teacher=evolution_teacher)
                for game_index in range(cfg.self_play_games):
                    examples, result = self_play_game(game, mcts, cfg)
                    new_examples.extend(examples)
                    update_result_stats(result_stats, result)
                    print(json.dumps({
                        "iteration": iteration,
                        "selfplay": f"{game_index + 1}/{cfg.self_play_games}",
                        "examples": len(examples),
                        "result": result,
                        "scoreboard": result_stats_payload(result_stats),
                    }, ensure_ascii=False))
            else:
                completed = 0
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [
                        executor.submit(self_play_game_in_worker, net, device, cfg)
                        for _ in range(cfg.self_play_games)
                    ]
                    for future in as_completed(futures):
                        examples, result = future.result()
                        new_examples.extend(examples)
                        completed += 1
                        update_result_stats(result_stats, result)
                        print(json.dumps({
                            "iteration": iteration,
                            "selfplay": f"{completed}/{cfg.self_play_games}",
                            "examples": len(examples),
                            "result": result,
                            "scoreboard": result_stats_payload(result_stats),
                        }, ensure_ascii=False))

            buffer.add_many(new_examples)
            metrics = train_steps(net, optimizer, buffer, cfg, device)
            print(json.dumps({
                "iteration": iteration,
                "buffer": len(buffer),
                "self_play_results": result_stats_payload(result_stats),
                **metrics,
            }, ensure_ascii=False))

            if not smoke and iteration % cfg.checkpoint_every == 0:
                save_checkpoint(CHECKPOINT_DIR / f"hexchess_az_iter_{iteration:04d}.pt", net, optimizer, cfg, iteration)
                save_checkpoint(CHECKPOINT_DIR / "latest.pt", net, optimizer, cfg, iteration)
            if deadline and time.monotonic() >= deadline:
                print(json.dumps({"stopped": "time_limit", "last_iteration": iteration}, ensure_ascii=False))
                break
    finally:
        game.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a local AlphaZero-style model for the hex chess app.")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--self-play-games", type=int, default=None)
    parser.add_argument("--self-play-workers", type=int, default=None)
    parser.add_argument("--mcts-sims", type=int, default=None)
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--blocks", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--replay-size", type=int, default=None)
    parser.add_argument("--max-plies", type=int, default=None)
    parser.add_argument("--train-steps-per-iter", type=int, default=None)
    parser.add_argument("--truncated-value-scale", type=float, default=None)
    parser.add_argument("--truncated-material-threshold", type=float, default=None)
    parser.add_argument("--material-adjudication-grace-plies", type=int, default=None)
    parser.add_argument("--material-adjudication-min-plies", type=int, default=None)
    parser.add_argument("--disable-material-adjudication", action="store_true")
    parser.add_argument("--evolution-teacher-path", default=None)
    parser.add_argument("--evolution-teacher-weight", type=float, default=None)
    parser.add_argument("--evolution-teacher-min-visits", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--value-learning-rate", type=float, default=None)
    parser.add_argument("--value-loss-weight", type=float, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--time-limit-minutes", type=float, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig()
    if args.self_play_games is not None:
        cfg.self_play_games = args.self_play_games
    if args.self_play_workers is not None:
        cfg.self_play_workers = args.self_play_workers
    if args.mcts_sims is not None:
        cfg.mcts_sims = args.mcts_sims
    if args.channels is not None:
        cfg.channels = args.channels
    if args.blocks is not None:
        cfg.residual_blocks = args.blocks
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.replay_size is not None:
        cfg.replay_size = args.replay_size
    if args.max_plies is not None:
        cfg.max_plies = args.max_plies
    if args.train_steps_per_iter is not None:
        cfg.train_steps_per_iter = args.train_steps_per_iter
    if args.truncated_value_scale is not None:
        cfg.truncated_value_scale = args.truncated_value_scale
    if args.truncated_material_threshold is not None:
        cfg.truncated_material_threshold = args.truncated_material_threshold
    if args.material_adjudication_grace_plies is not None:
        cfg.material_adjudication_grace_plies = args.material_adjudication_grace_plies
    if args.material_adjudication_min_plies is not None:
        cfg.material_adjudication_min_plies = args.material_adjudication_min_plies
    if args.disable_material_adjudication:
        cfg.material_adjudication_enabled = False
    if args.evolution_teacher_path is not None:
        cfg.evolution_teacher_path = args.evolution_teacher_path
    if args.evolution_teacher_weight is not None:
        cfg.evolution_teacher_weight = args.evolution_teacher_weight
    if args.evolution_teacher_min_visits is not None:
        cfg.evolution_teacher_min_visits = args.evolution_teacher_min_visits
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.value_learning_rate is not None:
        cfg.value_learning_rate = args.value_learning_rate
    if args.value_loss_weight is not None:
        cfg.value_loss_weight = args.value_loss_weight
    if args.checkpoint_every is not None:
        cfg.checkpoint_every = max(1, args.checkpoint_every)
    cfg.device = args.device
    cfg.amp = not args.no_amp
    run_training(cfg, args.iterations, smoke=args.smoke, resume=args.resume, time_limit_minutes=args.time_limit_minutes)


if __name__ == "__main__":
    main()
