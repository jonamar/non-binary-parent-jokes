#!/usr/bin/env python3
"""
train.py

Stage A training entrypoint (stub) using Hugging Face Trainer.
- Saves resolved training args to artifacts/train_args.json
- Ensures directory structure exists
- Prints planned configuration per Decisions Log

This is a runnable scaffold; real training will be filled in next.
"""

import argparse
import json
import os
from pathlib import Path


def ensure_dirs(base: Path) -> None:
    (base / "data").mkdir(parents=True, exist_ok=True)
    (base / "artifacts").mkdir(parents=True, exist_ok=True)
    (base / "artifacts" / "checkpoints").mkdir(parents=True, exist_ok=True)
    (base / "artifacts" / "samples").mkdir(parents=True, exist_ok=True)
    (base / "reports").mkdir(parents=True, exist_ok=True)


def save_train_args(base: Path, args_dict: dict) -> None:
    out = base / "artifacts" / "train_args.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(args_dict, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tiny Transformer on TinyStories (stub)")

    # Core hyperparams reflecting Decisions Log defaults
    parser.add_argument("--vocab_size", type=int, default=12_000)
    parser.add_argument("--model_params", type=int, default=25_000_000)
    parser.add_argument("--positional", type=str, default="rope", choices=["rope", "learned"])
    parser.add_argument("--peak_lr", type=float, default=2e-3)
    parser.add_argument("--context_len", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.1)

    # Throughput / batch planning (effective tokens per step ~ batch * seq * accum)
    parser.add_argument("--per_device_batch", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=16)

    # Run policy
    parser.add_argument("--smoke_steps", type=int, default=300)
    parser.add_argument("--early_stop_patience", type=int, default=3)
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "amp"])  # start fp32

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset_path", type=str, default="data/tinystories", help="Path to saved dataset")
    parser.add_argument("--tokenizer_path", type=str, default="artifacts/tokenizer.json", help="Path to tokenizer.json")

    args = parser.parse_args()

    base = Path(os.getcwd())
    ensure_dirs(base)

    effective_tokens = args.per_device_batch * args.context_len * args.grad_accum

    args_dict = {
        "vocab_size": args.vocab_size,
        "model_params": args.model_params,
        "positional": args.positional,
        "peak_lr": args.peak_lr,
        "context_len": args.context_len,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
        "per_device_batch": args.per_device_batch,
        "grad_accum": args.grad_accum,
        "effective_tokens_per_step": effective_tokens,
        "smoke_steps": args.smoke_steps,
        "early_stop_patience": args.early_stop_patience,
        "precision": args.precision,
        "seed": args.seed,
        "dataset_path": args.dataset_path,
        "tokenizer_path": args.tokenizer_path,
        "status": "stub_created",
        "next_steps": [
            "Implement HF tokenizer training + save tokenizer.json.",
            "Implement model config (~25M params) and Trainer setup.",
            "Implement smoke run (disable checkpointing) and monitor stability.",
            "Implement full run with best+last checkpoints, early stop, resume.",
            "Add metrics logging to artifacts/metrics.csv and plots."
        ],
    }

    save_train_args(base, args_dict)

    # Validate presence of dataset and tokenizer artifacts
    dataset_ok = (base / args.dataset_path).exists()
    tokenizer_ok = (base / args.tokenizer_path).exists()

    print("[train] Stub initialized with decisions-log defaults.")
    print(f"[train] Effective tokens/step (approx): {effective_tokens}")
    print("[train] Wrote artifacts/train_args.json.")
    print(f"[train] Dataset present: {dataset_ok} @ {args.dataset_path}")
    print(f"[train] Tokenizer present: {tokenizer_ok} @ {args.tokenizer_path}")
    if not dataset_ok:
        print("[train] ACTION: Run scripts/prepare_data.py to prepare dataset.")
    if not tokenizer_ok:
        print("[train] ACTION: Run scripts/train_tokenizer.py to create artifacts/tokenizer.json.")
    print("[train] Training logic to be implemented after Gate #2/#3 approval.")


if __name__ == "__main__":
    main()
