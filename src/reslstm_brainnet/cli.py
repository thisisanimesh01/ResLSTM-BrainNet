"""Command-line entrypoints for ResLSTM-BrainNet workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from reslstm_brainnet.data.audit import run_dataset_audit
from reslstm_brainnet.data.splitting import create_grouped_splits
from reslstm_brainnet.evaluation.benchmark import run_benchmark_suite
from reslstm_brainnet.evaluation.runner import evaluate_experiment
from reslstm_brainnet.inference.predictor import BrainMRIPredictor
from reslstm_brainnet.training.trainer import TrainConfig, train_experiment


def audit_main() -> None:
    p = argparse.ArgumentParser(description="Audit dataset integrity and duplicates.")
    p.add_argument("--dataset-root", default="dataset")
    p.add_argument("--output-dir", default="artifacts/audit")
    p.add_argument("--near-dup-hamming", type=int, default=4)
    args = p.parse_args()
    res = run_dataset_audit(args.dataset_root, args.output_dir, args.near_dup_hamming)
    print(json.dumps(res, indent=2))


def split_main() -> None:
    p = argparse.ArgumentParser(description="Generate leakage-free grouped splits.")
    p.add_argument("--manifest", default="artifacts/audit/dataset_manifest.csv")
    p.add_argument("--output-dir", default="artifacts/splits")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    res = create_grouped_splits(args.manifest, args.output_dir, seed=args.seed)
    print(json.dumps(res, indent=2))


def train_main() -> None:
    p = argparse.ArgumentParser(description="Train a model from a YAML/JSON config.")
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg_path = Path(args.config)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if args.resume:
        raw["resume"] = True
    cfg = TrainConfig.from_dict(raw)
    res = train_experiment(cfg)
    print(json.dumps({"best_val_macro_f1": res["best_val_macro_f1"], "best_epoch": res["best_epoch"]}, indent=2))


def evaluate_main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a trained experiment on the isolated test set.")
    p.add_argument("--experiment-dir", required=True)
    p.add_argument("--dataset-root", default="dataset")
    p.add_argument("--splits-dir", default="artifacts/splits")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    res = evaluate_experiment(args.experiment_dir, args.dataset_root, args.splits_dir, args.device)
    print(json.dumps(res["test_metrics"], indent=2))


def predict_main() -> None:
    p = argparse.ArgumentParser(description="Run safe inference on one or more MRI images.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--abstain-threshold", type=float, default=0.0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    predictor = BrainMRIPredictor(
        checkpoint_path=args.checkpoint,
        temperature=args.temperature,
        abstention_threshold=args.abstain_threshold,
        device=args.device,
    )
    outputs = [o.to_dict() for o in predictor.predict_batch(args.images)]
    print(json.dumps(outputs, indent=2))


def benchmark_main() -> None:
    p = argparse.ArgumentParser(description="Benchmark model size and inference latency.")
    p.add_argument("--output", default="artifacts/benchmarks/benchmark_results.json")
    args = p.parse_args()
    res = run_benchmark_suite(args.output)
    print(json.dumps(res, indent=2))
