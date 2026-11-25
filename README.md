# Real vs simulated users in CollabLLM

STATS 425 (UCLA, fall 2026) final project, Katya + Amber.

Do LLM user simulators respond to clarifying questions the way real people do, and if not, does that gap change which replies CollabLLM's multiturn-aware reward prefers?

**Start with [CLAUDE.md](CLAUDE.md)**: research question, 6-step plan, who owns what, environment setup (incl. macOS fixes), and conventions.

## Layout
- `src/filter.py` – WildChat rule-based filter → `data/candidates.jsonl` (v2 pool, 1,131 moments from shards 0–2). `data/candidates_v1.jsonl` is the pool before the round-1 fixes (1,097), kept because batches 1–2 were drawn from it.
- `src/sample_handlabel.py` – draws the hand-label moments: batch 1 (items 1–50, both labelers, 20 dev / 30 test), batch 2 (items 51–100, Katya only), batch 3 (items 101–130, round 2, both labelers, revised codebook)
- `data/labels/handlabel.json` – those 130 (with batch and split); `data/labels/hand_labels.jsonl` – round-1 labels
- `src/agreement.py` – Cohen's kappa between labelers → `results/agreement.json`
- `labeling/` – hand-labeling page, published at https://claude.ai/artifact/82KACDLLPD8wQ3CMZzxPtA

Not in the repo: raw WildChat shards (`data/raw/`, re-downloadable), the CollabLLM clone (`collabllm/`, clone it yourself), `.env` (API keys).

Data: [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M), ODC-BY.
