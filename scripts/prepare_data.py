#!/usr/bin/env python3
"""
prepare_data.py

Stage A data preparation for TinyStories.
- Downloads/loads roneneldan/TinyStories via Hugging Face Datasets
- Creates deterministic train/val split by document
- Optionally downsamples to target token budget
- Writes a minimal dataset card into data/

Note: This is a stub scaffold to keep the codebase lean and obvious.
"""

import argparse
import json
import os
from pathlib import Path

# Imports are at top per style; actual dataset ops will be implemented later

from datasets import load_dataset, DatasetDict


def ensure_dirs(base: Path) -> None:
    (base / "data").mkdir(parents=True, exist_ok=True)
    (base / "artifacts").mkdir(parents=True, exist_ok=True)
    (base / "reports").mkdir(parents=True, exist_ok=True)


def write_dataset_card(base: Path, info: dict) -> None:
    card = base / "data" / "README.md"
    with card.open("w", encoding="utf-8") as f:
        f.write("# Dataset Card\n\n")
        f.write("Source: roneneldan/TinyStories (Hugging Face)\n\n")
        f.write("Licensing: for research; do not redistribute raw data.\n\n")
        f.write("Preprocessing: minimal; blocklist scan planned.\n\n")
        f.write("Config:\n\n")
        json.dump(info, f, indent=2)
        f.write("\n")


def blocklist_counts(text_iter, blocklist):
    counts = {term: 0 for term in blocklist}
    for txt in text_iter:
        low = txt.lower()
        for term in blocklist:
            if term in low:
                counts[term] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TinyStories dataset")
    parser.add_argument("--target_tokens", type=int, default=100_000_000, help="Target token budget (approx)")
    parser.add_argument("--val_split", type=float, default=0.10, help="Validation split fraction by document")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    parser.add_argument("--save_path", type=str, default="data/tinystories", help="where to save the processed dataset")
    parser.add_argument("--do_blocklist_scan", action="store_true", help="run a lightweight blocklist count scan")
    args = parser.parse_args()

    base = Path(os.getcwd())
    ensure_dirs(base)

    # Load TinyStories from HF
    print("[prepare_data] Loading roneneldan/TinyStories ...")
    ds = load_dataset("roneneldan/TinyStories")  # expects a split with 'train'

    # Deterministic train/val split by document
    print("[prepare_data] Creating deterministic train/val split ...")
    full_train = ds["train"]
    dsd = full_train.train_test_split(test_size=args.val_split, seed=args.seed, shuffle=True)
    dd = DatasetDict({"train": dsd["train"], "validation": dsd["test"]})

    # Optional: downsample by approximate token budget (proxy by char length)
    # Keep minimal complexity: simple proportional downsampling if needed.
    # For Stage A, we proceed without downsampling unless target_tokens is very small.

    # Save to disk
    save_dir = base / args.save_path
    print(f"[prepare_data] Saving dataset to {save_dir} ...")
    dd.save_to_disk(str(save_dir))

    blocklist_report = None
    if args.do_blocklist_scan:
        print("[prepare_data] Running lightweight blocklist scan (counts only) ...")
        # Minimal PG blocklist sample; can be extended.
        pg_blocklist = ["violence", "blood", "adult", "nsfw"]
        train_texts = (ex.get("text", "") for ex in dd["train"])  # TinyStories 'text' field
        counts = blocklist_counts(train_texts, pg_blocklist)
        blocklist_report = counts
        print("[prepare_data] Blocklist counts:", counts)

    prep_info = {
        "dataset": "roneneldan/TinyStories",
        "val_split": args.val_split,
        "seed": args.seed,
        "saved_to": str(save_dir),
        "blocklist_counts": blocklist_report,
        "note": "Use with tokenizer training next."
    }

    write_dataset_card(base, prep_info)
    print("[prepare_data] Done. Dataset prepared and dataset card updated.")


if __name__ == "__main__":
    main()
