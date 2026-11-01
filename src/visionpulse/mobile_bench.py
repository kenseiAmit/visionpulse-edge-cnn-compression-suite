#!/usr/bin/env python3
"""Standalone zero-repo-dependency inference & latency benchmark for VisionPulse mobile artifacts."""

import os
import platform
import time
import torch
import torch.nn.functional as F

CLASSES = [
    "clock", "keyboard", "lamp", "telephone", "television",
    "bed", "chair", "couch", "table", "wardrobe",
]


def select_quant_engine() -> str:
    arch = platform.machine().lower()
    supported = torch.backends.quantized.supported_engines
    if ("arm" in arch or "aarch" in arch) and "qnnpack" in supported:
        return "qnnpack"
    if "fbgemm" in supported:
        return "fbgemm"
    return "qnnpack"


def benchmark_jit_model(path: str, warmup: int = 20, runs: int = 100) -> dict:
    model = torch.jit.load(path, map_location="cpu").eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        t0 = time.perf_counter()
        for _ in range(runs):
            out = model(x)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / runs
        probs = F.softmax(out, dim=-1)[0]
        top_idx = int(probs.argmax().item())
    return {
        "file": os.path.basename(path),
        "size_mb": os.path.getsize(path) / (1024 * 1024),
        "avg_ms": dt_ms,
        "fps": 1000.0 / dt_ms,
        "pred_class": CLASSES[top_idx],
        "pred_conf": float(probs[top_idx].item()),
    }


def main() -> None:
    torch.backends.quantized.engine = select_quant_engine()
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        "pipeline2_champion_int8_torchscript.pt",
        "visionpulse_mobile_xnnpack.pt",
        "visionpulse_mobile_lite.ptl",
        "pipeline3_ultratiny_600kb.pt",
    ]
    print(f"Quantization Engine: {torch.backends.quantized.engine} | PyTorch {torch.__version__}")
    print("-" * 82)
    print(f"{'Artifact':<40} | {'Size (MB)':>9} | {'Latency':>9} | {'Throughput':>11}")
    print("-" * 82)
    for fn in candidates:
        p = os.path.join(here, fn)
        if os.path.exists(p):
            res = benchmark_jit_model(p)
            print(f"{res['file']:<40} | {res['size_mb']:>8.2f}M | {res['avg_ms']:>7.2f}ms | {res['fps']:>7.1f} FPS")


if __name__ == "__main__":
    main()
