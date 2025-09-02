#!/usr/bin/env python3
"""
sample.py

Stage A sampling entrypoint (stub).
- Will load best checkpoint and tokenizer to generate fixed-prompt samples
- For now, validates presence of artifacts and prints next steps
"""

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample from trained model (stub)")
    parser.add_argument("--checkpoint_dir", type=str, default="artifacts/checkpoints", help="Path to checkpoints directory")
    args = parser.parse_args()

    base = Path(os.getcwd())
    ckpt_dir = base / args.checkpoint_dir
    tok_file = base / "artifacts" / "tokenizer.json"

    missing = []
    if not ckpt_dir.exists():
        missing.append(str(ckpt_dir))
    if not tok_file.exists():
        missing.append(str(tok_file))

    if missing:
        print("[sample] Missing artifacts:")
        for m in missing:
            print(" -", m)
        print("[sample] Next steps: train model and save tokenizer before sampling.")
    else:
        print("[sample] Artifacts found. Implement generation logic next (temperature, top-p, repetition penalty, blocklist resampling).")


if __name__ == "__main__":
    main()
