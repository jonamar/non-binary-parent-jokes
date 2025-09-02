Minerva Foundry — Stage A PRD

Project: Tiny LLM Pretraining (safe, PG corpus) → later finetune on curated jokes
Owner: Jon (they/them)
Why: Build real researcher/builder cred via simple-but-meaningful, reproducible experiments you can explain, demo, and extend into products/consulting.
Scope (Stage A only): Pretrain a tiny Transformer on a clean, PG corpus (TinyStories) on an M4 Mac Mini (16 GB). Produce learning artifacts + a working model ready for Stage B (jokes SFT).

⸻

1) Context & Learning Goals
	•	Context: MinervaFoundry.com is your studio/R&D lab. You want grounded understanding of how LLMs work—enough to lead teams, evaluate trade-offs, and design products—without becoming a full-time implementer.
	•	Learning Goals
	1.	See the full loop: dataset → tokenizer → model config → training → eval → sampling → safety.
	2.	Build intuition for scale: how tokens, context length, and params affect loss/perplexity and sample quality.
	3.	Practice safe data choices and decode-time safety scaffolds.
	4.	Create publishable write-ups and artifacts that demonstrate credible researcher fluency.

Non-Goals (Stage A): SOTA performance, RLHF/DPO, giant datasets, distributed training.

⸻

2) Success Criteria

Technical
	•	Trains to a stable validation loss with no crashes on MPS/CPU.
	•	Can sample coherent, clean, PG mini-stories with consistent formatting.
	•	Reproducible run (seeded; pinned env; scripts/notebooks; saved checkpoints).

Learning/Comms
	•	A concise “Experiment Card” for your site: objective, setup, key graphs, samples, lessons learned.
	•	A short “What I learned” memo focused on trade-offs and product implications.
	•	A clean hand-off to Stage B (fine-tune on your joke corpus).

⸻

3) Constraints & Assumptions
	•	Hardware: Mac mini M4, 16 GB RAM; no discrete GPU; PyTorch + Metal (MPS).
	•	Runtime: Small, single-machine runs are fine; overnight compute is acceptable.
	•	Licensing: Select corpora that allow research use and public discussion of results.
	•	Safety: Maintain PG output via dataset choice + decode-time guardrails.

⸻

4) Dataset (Stage A)

Primary: roneneldan/TinyStories (Hugging Face). Synthetic, PG, story-like, designed for tiny models.
Target token budget: Start with ~100M tokens (downsample if needed). Keep a 10% validation split by document.
Optional sanity set: Tiny held-out prompts (10–20) for qualitative sampling.

Preparation & Filtering
	•	Use the dataset’s canonical text field.
	•	Minimal filtering expected; still apply a lightweight blocklist pass for belt-and-suspenders.
	•	Store a local dataset card (README.md) noting license, source hash, preprocessing steps.

⸻

5) Model & Training Plan (tiny Transformer)

Tokenizer
	•	Type: Byte-level BPE (fast, robust).
	•	Vocab size: 8k–16k (Decision Gate #1).
	•	Train tokenizer on the training split only; save merges/vocab.

Architecture (baseline)
	•	Params: ~25M total (Decision Gate #2).
	•	Config: 6 layers, d_model=512, n_heads=8, d_ff=2048, context=512, dropout=0.1.
	•	Positional: RoPE or learned (Decision Gate #3).

Optimization
	•	AdamW (β1=0.9, β2=0.95, weight_decay=0.01).
	•	LR schedule: warmup 2k steps → cosine decay; peak LR ~2e-3 (Decision Gate #4).
	•	Batch sizing: token-based (e.g., 64k–128k tokens/step effective via grad accumulation) tuned to not OOM on 16 GB (Decision Gate #5).
	•	Mixed precision on MPS if stable; otherwise FP32.

Checkpoints & Early Stop
	•	Save every N steps and on best val loss.
	•	Early stop on plateau (patience N). Keep final + best.

Decode-time Safety
	•	Top-p 0.9, temperature 0.7–0.9, repetition penalty 1.1 (Decision Gate #6).
	•	Soft blocklist with resampling.
	•	Optional tiny toxicity classifier gate (can be added later).

⸻

6) Evaluation & Artifacts

Quantitative
	•	Train/val loss and perplexity curves.
	•	Distinct-n (2/3), type/token ratio for diversity.

Qualitative
	•	Fixed prompt suite (10–20 prompts) sampled at T={0.7, 0.9}.
	•	Side-by-side samples across checkpoints to show learning.

Memorization sanity
	•	Approx. nearest-neighbor vs training set to check for verbatim copying.

Artifacts to Save
	•	env.lock (requirements.txt or conda env), tokenizer.json, config.json, train_args.json, checkpoints, metrics.csv, sample_outputs.jsonl, plots (loss, ppl).

⸻

7) Risks & Mitigations
	•	OOM / instability on MPS: Start small; tune token batch via grad accumulation; reduce context to 384 if needed.
	•	Overfitting/underfitting: Adjust params, dropout 0.1–0.2; LR schedule; verify tokenizer size.
	•	Synthetic style too simple: Accept for Stage A learning; compare with WikiText-103 in a later A/B.
	•	Licensing confusion: Keep dataset card; don’t redistribute raw data.

⸻

8) Decision Gates (Agent must pause + involve Jon)
	1.	Tokenizer vocab (8k vs 16k) — trade-off: compression vs capacity.
	2.	Model size (~15M / ~25M / ~40M params) — memory + speed vs quality.
	3.	Positional encoding (RoPE vs learned) — extrapolation vs simplicity.
	4.	LR schedule & peak LR — stability vs speed.
	5.	Effective tokens/step — performance vs OOM risk.
	6.	Decode settings — creativity vs safety.

At each gate, present 3 options (brief pros/cons), a default recommendation, and wait for Jon’s selection.

⸻

9) “AI Tutor × Coding Agent” Collaboration Contract

Tutor Agent (lead) — responsibilities
	•	Before each phase, give a 60–120 second briefing (plain English) on the concept (e.g., “What is a tokenizer and why BPE?”).
	•	Propose 3 options with trade-offs → get approval.
	•	Narrate what’s happening during runs (what to watch in logs; how to read loss curves).
	•	After each phase, produce a bullet “What we learned” recap and confirm the next move.

Coding Agent — responsibilities
	•	Implement approved plan with clean, commented code and task-scoped commits/notes.
	•	Emit concise run logs, save artifacts, and generate plots.
	•	Surface errors with suggested fixes; never silently change spec.

Both agents
	•	Keep outputs PG.
	•	Ask before pulling >2 GB of data.
	•	Use deterministic seeds where possible; log versions.

⸻

10) Implementation Tasks (for the Agents)
	1.	Environment bootstrap
	•	Create venv/conda, pin PyTorch (MPS), datasets, tokenizers, transformers (if using HF Trainer or a custom loop).
	•	Save env.lock.
	2.	Data ingest
	•	Download roneneldan/TinyStories, inspect schema, create deterministic train/val split.
	•	Optional: downsample to target tokens (start at ~100M).
	•	Run blocklist scan (log counts; don’t mutate unless flagged).
	3.	Tokenizer training
	•	Train byte-level BPE (8k or 16k).
	•	Save tokenizer.json; report OOV rate and avg subword length on val set.
	4.	Model scaffold
	•	Define tiny Transformer config (per Decision Gate #2/#3).
	•	Print param count; assert target (~25M).
	5.	Training loop
	•	Streaming dataloader → packed sequences → token-level CE loss.
	•	AdamW, warmup→cosine schedule; gradient accumulation to hit target tokens/step.
	•	Periodic eval; checkpointing; CSV logging.
	6.	Sampling & safety
	•	Implement sampler with temperature, top-p, repetition penalty, and blocklist resampling.
	•	Generate fixed-prompt suite at checkpoints.
	7.	Plots & report
	•	Loss/perplexity plots, diversity stats.
	•	Write EXPERIMENT_CARD.md and dump samples.
	8.	Hand-off for Stage B
	•	Save best checkpoint, tokenizer, config, and a HOWTO_FINETUNE.md stub.

⸻

11) Acceptance Criteria (Stage A “Done”)
	•	Runs end-to-end from clean checkout with a single command (or notebook).
	•	Best checkpoint + tokenizer saved; sampling produces clean, coherent 5–10 sentence stories.
	•	Experiment Card + plots + sample outputs presentable on MinervaFoundry.com.
	•	List of 5–7 bullet “insights for PM/strategy” (e.g., how token budget and context length trade off on small hardware).

⸻

12) Prompts to Drop into Cursor

System (shared to both agents)

You are a two-agent pair: Tutor (lead) and Coder (implementer). Follow the PRD exactly. At each Decision Gate, Tutor must present 3 options (pros/cons), make a default recommendation, and WAIT for Jon’s approval. Coder implements only approved choices, writes clear, commented code, logs artifacts, and never silently deviates. Tutor explains each concept briefly in plain English and summarizes learnings after each phase. Keep everything PG. Optimize for Jon’s understanding and reproducibility.

User Kickoff

Goal: Stage A tiny LLM pretraining on TinyStories per the PRD. Start with Environment bootstrap → Data ingest → Tokenizer training (Decision Gate #1) → Model config (Gate #2/#3) → Optim schedule (Gate #4) → Batch/accumulation (Gate #5) → Training → Sampling + safety (Gate #6) → Plots + Experiment Card. For each gate, propose 3 options, recommend one, and pause. Create concise artifacts and a final summary for publication.

Tutor’s first message (expected)
	•	60–120s briefing: what pretraining is, why TinyStories, what “tokenizer/model/optimizer” do.
	•	Gate #1 options for vocab (8k/12k/16k) with default and implications.

⸻

13) Publication Template (Experiment Card)
	•	Title: Pretraining a Tiny Transformer on TinyStories (Stage A)
	•	Why: (2–3 sentences)
	•	Setup: dataset, tokens, tokenizer size, model params, context, optimizer, decode settings.
	•	Results: loss/perplexity, 2–3 samples, diversity stats, memorization check note.
	•	What I learned: 5–7 bullets focused on trade-offs you can speak to in product/strategy terms.
	•	Next: Stage B — fine-tune on curated jokes with safety prompts.

⸻

14) Decisions Log (Stage A)

	• Defaults & Framework
		• Tokenizer vocab: 12k (Default). Alternates: 8k (if memory/throughput issues) and 16k (if stable with headroom but quality needs a slight bump).
		• Model size: ~25M params.
		• Positional encoding: RoPE.
		• Optim schedule: AdamW with warmup→cosine; peak LR 2e-3.
		• Effective tokens/step target: ~96k (tuned to avoid OOM on 16 GB).
		• Context length: 512 (reduce to 384 only if required).
		• Decode settings: temperature 0.8, top-p 0.9, repetition penalty 1.1.
		• Training framework: Hugging Face Trainer.

	• Artifact Schema & Structure (approved)
		• Flat directories: `data/`, `artifacts/`, `scripts/`, `reports/`.
		• Artifacts: `artifacts/checkpoints/` (best + last), `artifacts/tokenizer.json`, `artifacts/config.json`, `artifacts/train_args.json`, `artifacts/metrics.csv`, `artifacts/samples/`.
		• Reports: `reports/plots/{loss,ppl}.png`, `reports/EXPERIMENT_CARD.md`.

	• Minimal Overnight Safety Policy (approved)
		• Smoke run: short, real training (≈200–500 steps), checkpointing disabled, to validate stability, memory headroom, and throughput on MPS.
		• Precision: start FP32. Consider mixed precision only after a stable 30–60 min smoke run.
		• Sequence length: 512. Drop to 384 only if memory errors occur.
		• Throughput baseline: ~65k effective tokens/step to start (e.g., per-device batch 8 × seq_len 512 × grad-accum 16). Tune cautiously upward if headroom is obvious.
		• Checkpoints: save best and last only; enable resume-from-checkpoint.
		• Early stopping: patience 3 evals with a modest min-delta on val loss.
		• Time budget: target 8–10 hours wall-clock for overnight runs; downsample token budget if ETA exceeds this window.

	• Optional Quick Checks (to revisit after smoke test)
		• Tokenizer sanity metrics: report average subword length and OOV rate on the val set for the 12k tokenizer.
		• Tiny loss probe (optional): brief 200–300 step comparison run vs 8k only if 12k shows unexpected instability or loss trends.