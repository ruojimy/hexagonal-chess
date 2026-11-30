# -*- coding: utf-8 -*-
"""phi_wt_service.py 的 MLP 推理端到端测试。

启动服务子进程，用 nnue_leaf_model.json 的 selfTest 向量走 mlp_score 通道，
比对 JS/Python 训练侧期望输出（容差 1e-3，JSON 权重 round 到 7 位小数）。
"""

import json
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVICE = ROOT / "alphazero" / "phi_wt_service.py"
MODEL = ROOT / "alphazero" / "nnue_leaf_model.json"


def read_exact(stream, size: int) -> bytes | None:
    chunks = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(stream) -> dict:
    (header_size,) = struct.unpack("<I", read_exact(stream, 4))
    header = json.loads(read_exact(stream, header_size))
    payload = read_exact(stream, int(header.get("payloadBytes", 0)))
    header["payload"] = payload
    return header


def write_frame(process, header: dict, payload: bytes = b"") -> None:
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    process.stdin.write(struct.pack("<I", len(encoded)))
    process.stdin.write(encoded)
    process.stdin.write(payload)
    process.stdin.flush()


def main() -> int:
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    process = subprocess.Popen(
        [sys.executable, "-u", str(SERVICE), "--device", "auto"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        hello = read_frame(process.stdout)
        if not hello.get("ok"):
            print(f"[FAIL] service hello: {hello.get('error')}")
            return 1
        if not hello.get("mlp"):
            print("[FAIL] service did not report mlp availability")
            return 1
        print(f"hello ok: device={hello.get('deviceName')} mlpMeta={hello.get('mlpMeta')}")

        rows = len(model["selfTest"]["inputs"])
        features = model["featureCount"]
        payload = b"".join(
            struct.pack(f"<{features}f", *[float(v) for v in row])
            for row in model["selfTest"]["inputs"]
        )
        write_frame(process, {"cmd": "mlp_score", "id": 1, "rows": rows,
                              "features": features, "payloadBytes": len(payload)}, payload)
        response = read_frame(process.stdout)
        if response.get("type") != "mlp_score" or not response.get("ok"):
            print(f"[FAIL] mlp_score response: {response}")
            return 1
        z = struct.unpack(f"<{rows}f", response["payload"])

        tolerance = 1e-3
        max_diff = 0.0
        for index, expected in enumerate(model["selfTest"]["outputs"]):
            diff = abs(z[index] - expected)
            max_diff = max(max_diff, diff)
            ok = "OK " if diff <= tolerance else "FAIL"
            print(f"{ok} case {index}: service={z[index]:.6f} expected={expected:.6f} diff={diff:.2e}")
        print(f"maxAbsDiff = {max_diff:.3e} (tolerance {tolerance}) | kernelMs={response.get('kernelMs')}")
        if max_diff > tolerance:
            return 1
        print("phi_wt_service MLP 推理与训练侧一致 ✔")
        return 0
    finally:
        try:
            write_frame(process, {"cmd": "shutdown", "id": 0})
            process.wait(timeout=5)
        except Exception:
            process.kill()


if __name__ == "__main__":
    raise SystemExit(main())
