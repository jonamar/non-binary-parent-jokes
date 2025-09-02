# Pretraining a Tiny Transformer on TinyStories (Stage A)

## Why
Briefly state objective and motivation.

## Setup
- Dataset: TinyStories (training/validation split by document)
- Tokenizer: byte-level BPE, vocab 12k
- Model: ~25M params, RoPE, context 512
- Optimizer: AdamW, warmup -> cosine, peak LR 2e-3
- Decode: T=0.8, top-p=0.9, repetition penalty=1.1
- Hardware: Mac mini M4 (16 GB), MPS

## Results
- Curves: loss, perplexity
- Samples: 2–3 short stories
- Diversity: distinct-n, type/token ratio
- Memorization: brief nearest-neighbor note

## What I learned
- Bullet 1
- Bullet 2
- Bullet 3
- Bullet 4
- Bullet 5

## Next
- Stage B — fine-tune on curated jokes with safety prompts.
