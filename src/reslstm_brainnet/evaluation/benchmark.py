"""Model size, memory, and inference latency benchmarking across CPU and MPS."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from reslstm_brainnet.models.architectures import ModelConfig, build_model, count_parameters
from reslstm_brainnet.utils.reproducibility import get_device


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_model_device(
    model_cfg: ModelConfig,
    device_pref: str,
    batch_sizes: tuple[int, ...] = (1, 16),
    warmup_iters: int = 5,
    measure_iters: int = 20,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure latency, throughput, and parameter counts on a target device."""
    device = get_device(device_pref)
    no_dl_cfg = ModelConfig(**{**model_cfg.to_dict(), "pretrained": False})
    model = build_model(no_dl_cfg).to(device)
    model.eval()
    params = count_parameters(model)

    ckpt_size_mb = (
        round(Path(checkpoint_path).stat().st_size / (1024 * 1024), 2)
        if checkpoint_path and Path(checkpoint_path).exists()
        else None
    )

    results: dict[str, Any] = {
        "model_type": model_cfg.model_type,
        "device": str(device),
        "total_params": params["total_params"],
        "trainable_params": params["trainable_params"],
        "checkpoint_size_mb": ckpt_size_mb,
        "batches": {},
    }

    with torch.no_grad():
        for bs in batch_sizes:
            x = torch.randn(bs, 3, 224, 224, device=device)
            for _ in range(warmup_iters):
                _ = model(x)
            _sync_device(device)

            times_ms: list[float] = []
            for _ in range(measure_iters):
                t0 = time.perf_counter()
                _ = model(x)
                _sync_device(device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

            arr = np.array(times_ms, dtype=np.float64)
            median_ms = float(np.median(arr))
            iqr_ms = float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25))
            throughput = (bs / (median_ms / 1000.0)) if median_ms > 0 else 0.0
            results["batches"][str(bs)] = {
                "batch_size": bs,
                "median_ms": round(median_ms, 2),
                "iqr_ms": round(iqr_ms, 2),
                "mean_ms": round(float(arr.mean()), 2),
                "std_ms": round(float(arr.std()), 2),
                "throughput_img_per_sec": round(throughput, 2),
            }
    return results


def run_benchmark_suite(output_path: str | Path) -> list[dict[str, Any]]:
    """Benchmark all project architectures across available devices."""
    configs = [
        ModelConfig(model_type="lightweight_cnn", pretrained=False),
        ModelConfig(model_type="resnet50_cnn", pretrained=False),
        ModelConfig(model_type="legacy_reslstm", pretrained=False),
        ModelConfig(model_type="spatial_reslstm", pretrained=False),
        ModelConfig(model_type="spatial_resbilstm", pretrained=False, bidirectional=True),
    ]
    devices = ["cpu"]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")

    all_results: list[dict[str, Any]] = []
    for dev in devices:
        for cfg in configs:
            all_results.append(benchmark_model_device(cfg, dev))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    return all_results
