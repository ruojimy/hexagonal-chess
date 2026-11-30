# Hex Chess AlphaZero Trainer

This folder is the real GPU training track for the 10x10 hex chess app.

It is separate from the browser AI. The browser self-evolution panel is useful for lightweight offline play, but a real AlphaZero-style run belongs here: Python, PyTorch, CUDA, MCTS self-play, replay buffer, policy/value network, and checkpoints.

## What Is Implemented

- Exact rules bridge through `alphazero/js/rules_worker.mjs`.
- The worker imports the existing app rules from `src/game.js`, so training does not fork the rules.
- PyTorch residual policy/value network.
- PUCT MCTS guided by the neural network.
- Self-play data generation.
- Replay buffer training.
- CUDA/AMP support for an RTX 5080-class GPU.
- Checkpoints under `alphazero/checkpoints/`.

## Current Simplification

The first trainable action space is:

```text
from cell 100 x to cell 100 = 10000 actions
```

If a pawn promotes during training, it automatically promotes to its own queen. This matches the current AI behavior in the web app and keeps the first policy head compact. The next upgrade is to add promotion-choice planes so the model can learn enemy-piece promotion too.

## Training Adjudication Notes

Current deep training uses a material-warning adjudicator only for final self-play value labels. If one side is ahead by more than `truncated_material_threshold` points, the game enters a warning state instead of ending immediately. The default grace window is `material_adjudication_grace_plies=10`, roughly 5 full moves; if the material gap returns within threshold, the warning clears, and if the advantaged side changes, the warning restarts for the new leader.

This material table is intentionally not part of encoded board planes, MCTS leaf evaluation, move priors, or policy selection. It is only a referee shortcut for early/deep-training sample generation. In later deep training, widen the grace window or set a positive `material_adjudication_min_plies` so sacrificial attacks, temporary material deficits, and long exchange sequences have more time to resolve naturally.

The browser self-evolution AI is now strong enough to be useful as an early-stage auxiliary guide for AlphaZero-style evolution: it can help reduce wasted games and push the model away from obvious bad habits faster. This guidance must remain a temporary scaffold. In very late deep training, roll back auxiliary guidance, disable or greatly relax material adjudication, and let AlphaZero rediscover piece values, sacrifices, and conversion patterns from rules plus self-play outcomes alone.

To connect the browser self-evolution model, use the offline app's `导出AZ教师` button. Save or copy the downloaded file as:

```text
alphazero/evolution_teacher.json
```

The one-hour training scripts pass this file through `--evolution-teacher-path`. If the file exists, MCTS policy priors are weakly reweighted by the browser model's learned move table; if it is missing, training continues normally with the teacher disabled. Current conversion training intentionally anneals teacher weight from stronger early guidance toward weaker late guidance.

## Arena vs Browser Evolution Defaults

For AlphaZero-vs-browser-self-evolution arena training, use parallel game generation by default. The current standard is:

```text
parallel-games = 4
```

The arena game generator supports this with `--parallel-games 4`. Keep one `arena_train.py` receiver/trainer process as the only writer to neural-network parameters; multiple game workers should only POST completed games into that receiver. This avoids lost-update style parameter writes while still overlapping browser-AI move generation, rules work, and AlphaZero service requests.

The AlphaZero service currently serializes `/move` with a lock, so four parallel games are a throughput improvement rather than a true fourfold GPU speedup. Each AlphaZero move record includes `engineIteration`, and each completed game includes `engineIterations`, so mixed-checkpoint samples can be audited later.

To avoid checkpoint bloat during long arena runs:

- Prefer `--save-every-batches 80` or larger for arena training.
- Keep `latest.pt`, the most recent 40 iteration checkpoints, and coarse milestone checkpoints such as iterations divisible by 1000.
- `run_arena_to_2200.ps1` applies this retention policy at start and finish.

## Setup

The easiest setup on this Windows machine is the bundled installer:

```powershell
Set-Location -LiteralPath "C:\Users\xiech\Documents\xwechat_files\wxid_gqv9b4wna4wp22_01dd\msg\file\2026-06\六边形国际象棋"
powershell -ExecutionPolicy Bypass -File .\alphazero\install_cuda.ps1
```

It creates `.venv-az`, downloads the CUDA PyTorch wheel with resume support, verifies CUDA, and runs the AlphaZero smoke test. Logs are written to `alphazero/install_cuda.log`.

## Smoke Test

This checks the rules bridge, MCTS, model forward pass, one self-play fragment, one training step, and checkpoint writing:

```powershell
.\.venv-az\Scripts\python.exe -m alphazero.hexchess_az.train --smoke --iterations 1
```

## 5080 Training Starting Point

Start conservative:

```powershell
.\.venv-az\Scripts\python.exe -m alphazero.hexchess_az.train --iterations 100 --self-play-games 24 --mcts-sims 96 --channels 96 --blocks 8 --batch-size 256
```

If GPU utilization is low and memory is fine:

```powershell
.\.venv-az\Scripts\python.exe -m alphazero.hexchess_az.train --iterations 100 --self-play-games 48 --mcts-sims 128 --channels 128 --blocks 10 --batch-size 384
```

If it is too slow:

```powershell
.\.venv-az\Scripts\python.exe -m alphazero.hexchess_az.train --iterations 100 --self-play-games 12 --mcts-sims 48 --channels 64 --blocks 6 --batch-size 128
```

## Reading The Output

Each iteration prints:

- device and parameter count
- self-play game progress
- replay buffer size
- policy loss
- value loss

Checkpoints are written to:

```text
alphazero/checkpoints/latest.pt
alphazero/checkpoints/hexchess_az_iter_XXXX.pt
```

## Next Engineering Steps

1. Add batched MCTS inference so the GPU is fed larger batches during self-play.
2. Add promotion-choice action planes.
3. Add a pure Python rules engine after the JS bridge proves correct, for speed.
4. Export the trained model into a web-friendly format so the offline HTML can use the GPU-trained net for inference.
5. Add Elo-style arena evaluation between checkpoints and the current browser AI.
6. For later deep-training phases, experiment with a wider material adjudication grace window and an opening min-ply guard.
7. Before very late deep training, add a "pure discovery" phase that rolls back browser/self-evolution guidance and disables or heavily relaxes material adjudication.
