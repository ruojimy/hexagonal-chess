"""Persistent binary Phi @ W.T service for the local evolution backend.

The service is intentionally limited to dense float32 matrix scoring. Chess
rules and Alpha-Beta stay in JavaScript/CPU. Frames are:

    uint32_le header_length | UTF-8 JSON header | optional raw float32 payload

It emits a hello frame on startup and never writes human text to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import torch


PROTOCOL_VERSION = 1
MAX_HEADER_BYTES = 1 << 20
MAX_PAYLOAD_BYTES = 512 << 20
MODEL_PATH = Path(__file__).resolve().parent / "nnue_leaf_model.json"


def read_exact(size: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = sys.stdin.buffer.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def write_frame(header: dict[str, Any], payload: bytes = b"") -> None:
    header = {**header, "payloadBytes": len(payload)}
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<I", len(encoded)))
    sys.stdout.buffer.write(encoded)
    if payload:
        sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


def resolve_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def warm_up(device: torch.device) -> None:
    if device.type != "cuda":
        return
    phi = torch.zeros((256, 64), dtype=torch.float32, device=device)
    weights = torch.zeros((24, 64), dtype=torch.float32, device=device)
    _ = phi @ weights.transpose(0, 1)
    torch.cuda.synchronize(device)


def load_nnue_leaf_model(device: torch.device, model_path: str | Path = MODEL_PATH) -> dict[str, Any] | None:
    """加载 train_leaf_replay_nnue.py 导出的 MLP 叶子模型（NNUE 式）。"""
    path = Path(model_path)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != 1 or payload.get("activation") != "silu":
        raise RuntimeError(f"Unsupported NNUE leaf model in {path}")
    layers: list[dict[str, torch.Tensor]] = []
    for layer in payload["layers"]:
        weight = torch.tensor(layer["w"], dtype=torch.float32, device=device)
        bias = torch.tensor(layer["b"], dtype=torch.float32, device=device)
        layers.append({"w": weight, "b": bias})
    return {
        "featureCount": int(payload["featureCount"]),
        "layers": layers,
        "hidden": payload.get("hidden"),
        "teacherScale": float(payload.get("teacherScale") or 1500.0),
    }


def nnue_forward(model: dict[str, Any], features: torch.Tensor) -> torch.Tensor:
    """MLP 前向：SiLU 隐层、末层线性输出 z（与 JS/训练侧一致）。"""
    output = features
    last = len(model["layers"]) - 1
    for index, layer in enumerate(model["layers"]):
        output = torch.nn.functional.linear(output, layer["w"], layer["b"])
        if index != last:
            output = torch.nn.functional.silu(output)
    return output.squeeze(-1)


def score_mlp(request: dict[str, Any], payload: bytes, device: torch.device, model: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    rows = int(request.get("rows", 0))
    features = int(request.get("features", 0))
    if features != model["featureCount"]:
        raise ValueError(f"MLP expects {model['featureCount']} features, got {features}")
    if not (1 <= rows <= 1_000_000):
        raise ValueError("Invalid MLP row count")
    if rows * features * 4 != len(payload):
        raise ValueError("MLP payload size does not match declared dimensions")

    started = time.perf_counter()
    features_cpu = tensor_from_payload(payload, 0, rows * features, (rows, features))
    transfer_started = time.perf_counter()
    if device.type == "cuda":
        features_device = features_cpu.pin_memory().to(device, non_blocking=True)
        torch.cuda.synchronize(device)
        transfer_in_ms = (time.perf_counter() - transfer_started) * 1000
        event_start = torch.cuda.Event(enable_timing=True)
        event_end = torch.cuda.Event(enable_timing=True)
        event_start.record()
        z_device = nnue_forward(model, features_device)
        event_end.record()
        event_end.synchronize()
        kernel_ms = float(event_start.elapsed_time(event_end))
        transfer_out_started = time.perf_counter()
        z_cpu = z_device.to("cpu")
        torch.cuda.synchronize(device)
        transfer_out_ms = (time.perf_counter() - transfer_out_started) * 1000
    else:
        transfer_in_ms = 0.0
        kernel_started = time.perf_counter()
        z_cpu = nnue_forward(model, features_cpu)
        kernel_ms = (time.perf_counter() - kernel_started) * 1000
        transfer_out_ms = 0.0

    result = z_cpu.contiguous().numpy().astype("<f4", copy=False).tobytes()
    return ({
        "type": "mlp_score",
        "id": request.get("id"),
        "ok": True,
        "rows": rows,
        "features": features,
        "device": str(device),
        "kernelMs": kernel_ms,
        "transferInMs": transfer_in_ms,
        "transferOutMs": transfer_out_ms,
        "serviceMs": (time.perf_counter() - started) * 1000,
        "dtype": "float32",
    }, result)


def tensor_from_payload(payload: bytes, offset: int, count: int, shape: tuple[int, ...]) -> torch.Tensor:
    end = offset + count * 4
    if end > len(payload):
        raise ValueError("Float payload is shorter than declared matrix dimensions")
    # bytearray gives torch a writable owner and avoids the unsafe non-writable
    # buffer warning. The subsequent device copy is explicit and deterministic.
    owner = bytearray(payload[offset:end])
    return torch.frombuffer(owner, dtype=torch.float32, count=count).reshape(shape)


def score(request: dict[str, Any], payload: bytes, device: torch.device) -> tuple[dict[str, Any], bytes]:
    rows = int(request.get("rows", 0))
    features = int(request.get("features", 0))
    candidates = int(request.get("candidates", 0))
    if not (1 <= rows <= 1_000_000 and 1 <= features <= 512 and 1 <= candidates <= 512):
        raise ValueError("Invalid Phi/W dimensions")
    phi_count = rows * features
    weight_count = candidates * features
    expected_bytes = (phi_count + weight_count) * 4
    if expected_bytes != len(payload) or expected_bytes > MAX_PAYLOAD_BYTES:
        raise ValueError("Phi/W payload size does not match declared dimensions")

    started = time.perf_counter()
    phi_cpu = tensor_from_payload(payload, 0, phi_count, (rows, features))
    weight_cpu = tensor_from_payload(payload, phi_count * 4, weight_count, (candidates, features))
    transfer_started = time.perf_counter()

    if device.type == "cuda":
        phi_device = phi_cpu.pin_memory().to(device, non_blocking=True)
        weight_device = weight_cpu.pin_memory().to(device, non_blocking=True)
        torch.cuda.synchronize(device)
        transfer_in_ms = (time.perf_counter() - transfer_started) * 1000
        event_start = torch.cuda.Event(enable_timing=True)
        event_end = torch.cuda.Event(enable_timing=True)
        event_start.record()
        scores_device = phi_device @ weight_device.transpose(0, 1)
        event_end.record()
        event_end.synchronize()
        kernel_ms = float(event_start.elapsed_time(event_end))
        transfer_out_started = time.perf_counter()
        scores_cpu = scores_device.to("cpu")
        torch.cuda.synchronize(device)
        transfer_out_ms = (time.perf_counter() - transfer_out_started) * 1000
    else:
        transfer_in_ms = 0.0
        kernel_started = time.perf_counter()
        scores_cpu = phi_cpu @ weight_cpu.transpose(0, 1)
        kernel_ms = (time.perf_counter() - kernel_started) * 1000
        transfer_out_ms = 0.0

    result = scores_cpu.contiguous().numpy().astype("<f4", copy=False).tobytes()
    return ({
        "type": "score",
        "id": request.get("id"),
        "ok": True,
        "rows": rows,
        "features": features,
        "candidates": candidates,
        "device": str(device),
        "kernelMs": kernel_ms,
        "transferInMs": transfer_in_ms,
        "transferOutMs": transfer_out_ms,
        "serviceMs": (time.perf_counter() - started) * 1000,
        "dtype": "float32",
    }, result)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--model", default=str(MODEL_PATH), help="nnue_leaf_model.json 路径")
    args = parser.parse_args()
    try:
        device = resolve_device(args.device)
        warm_up(device)
        nnue_model = None
        try:
            nnue_model = load_nnue_leaf_model(device, args.model)
        except Exception as exc:
            # MLP 不可用不阻断线性预筛服务，只降级上报。
            print(f"[phi_wt_service] NNUE leaf model load failed: {exc}", file=sys.stderr)
        write_frame({
            "type": "hello",
            "ok": True,
            "protocol": PROTOCOL_VERSION,
            "pid": os.getpid(),
            "torch": torch.__version__,
            "device": str(device),
            "deviceName": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "cuda": device.type == "cuda",
            "mlp": nnue_model is not None,
            "mlpMeta": None if nnue_model is None else {
                "featureCount": nnue_model["featureCount"],
                "hidden": nnue_model["hidden"],
                "teacherScale": nnue_model["teacherScale"],
            },
        })
    except Exception as exc:  # pragma: no cover - startup failure path
        write_frame({"type": "hello", "ok": False, "protocol": PROTOCOL_VERSION, "error": str(exc)})
        return 2

    while True:
        prefix = read_exact(4)
        if prefix is None:
            return 0
        (header_size,) = struct.unpack("<I", prefix)
        if not (1 <= header_size <= MAX_HEADER_BYTES):
            return 3
        header_bytes = read_exact(header_size)
        if header_bytes is None:
            return 3
        request: dict[str, Any] | None = None
        try:
            request = json.loads(header_bytes.decode("utf-8"))
            payload_size = int(request.get("payloadBytes", 0))
            if not (0 <= payload_size <= MAX_PAYLOAD_BYTES):
                raise ValueError("Invalid payload size")
            payload = read_exact(payload_size)
            if payload is None:
                return 3
            command = request.get("cmd")
            if command == "shutdown":
                write_frame({"type": "shutdown", "id": request.get("id"), "ok": True})
                return 0
            if command == "mlp_score":
                if nnue_model is None:
                    raise ValueError("MLP model not loaded in this service")
                response, result = score_mlp(request, payload, device, nnue_model)
                write_frame(response, result)
                continue
            if command != "score":
                raise ValueError(f"Unknown command: {command!r}")
            response, result = score(request, payload, device)
            write_frame(response, result)
        except Exception as exc:  # keep the resident service alive after a bad request
            write_frame({
                "type": "error",
                "id": request.get("id") if isinstance(request, dict) else None,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            })


if __name__ == "__main__":
    raise SystemExit(main())
