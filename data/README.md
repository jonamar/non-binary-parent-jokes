# Dataset Card

Source: roneneldan/TinyStories (Hugging Face)

Licensing: for research; do not redistribute raw data.

Preprocessing: minimal; blocklist scan planned.

Config:

{
  "dataset": "roneneldan/TinyStories",
  "target_tokens": 100000000,
  "val_split": 0.1,
  "seed": 42,
  "status": "stub_created",
  "next_steps": [
    "Implement actual datasets.load_dataset() and deterministic split.",
    "Optional downsampling by tokens.",
    "Blocklist scan (counts only)."
  ]
}
