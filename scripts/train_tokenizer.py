#!/usr/bin/env python3
"""
train_tokenizer.py

Train a byte-level BPE tokenizer from the prepared TinyStories dataset.
- Loads dataset from disk (prepared by scripts/prepare_data.py)
- Trains tokenizer with specified vocab size (default 12k)
- Saves artifacts/tokenizer.json

Keeps logic minimal and obvious.
"""

import argparse
import os
from pathlib import Path
from typing import Iterable

from datasets import load_from_disk
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing


def yield_texts(dataset_path: Path) -> Iterable[str]:
    dd = load_from_disk(str(dataset_path))
    for split in ("train", "validation"):
        if split in dd:
            for ex in dd[split]:
                txt = ex.get("text", None)
                if isinstance(txt, str) and txt:
                    yield txt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train byte-level BPE tokenizer")
    parser.add_argument("--dataset_path", type=str, default="data/tinystories", help="Path to saved dataset")
    parser.add_argument("--vocab_size", type=int, default=12_000)
    parser.add_argument("--min_frequency", type=int, default=2)
    parser.add_argument("--save_path", type=str, default="artifacts/tokenizer.json")
    args = parser.parse_args()

    base = Path(os.getcwd())
    dataset_path = base / args.dataset_path
    save_path = base / args.save_path
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[tokenizer] Loading dataset from {dataset_path} ...")

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)

    trainer = BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=["<s>", "</s>", "<pad>", "<unk>", "<mask>"]
    )

    print("[tokenizer] Training byte-level BPE ...")
    tokenizer.train_from_iterator(yield_texts(dataset_path), trainer=trainer)

    # Post-processing: add simple BOS/EOS templates (kept minimal)
    tokenizer.post_processor = TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> <s> $B </s>",
        special_tokens=[("<s>", tokenizer.token_to_id("<s>")), ("</s>", tokenizer.token_to_id("</s>"))],
    )

    tokenizer.save(str(save_path))
    print(f"[tokenizer] Saved tokenizer to {save_path}")


if __name__ == "__main__":
    main()
