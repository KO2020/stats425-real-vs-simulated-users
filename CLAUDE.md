# STATS 425 final project: real vs simulated users in CollabLLM

UCLA STATS 425 (LLMs), fall 2026. Team: Katya + Amber.
Deadlines: talk Nov 30, report Dec 6 (5-page NeurIPS format).

## Research question
Do LLM user simulators respond to clarifying questions the way real people do, and if not, does that gap change which replies CollabLLM's multiturn-aware reward (MR) prefers?

Why it matters: CollabLLM trains on a reward computed by rolling conversations forward with a simulated user. Its simulator prompt tells the fake user to be vague early and let the AI ask for clarification. If the simulator answers clarifying questions more cooperatively than real people, MR may over-reward asking questions.

No model training. Inference only.

## Plan (6 steps)
1. **Get moments (WildChat).** Find ~300 real conversations where the assistant asked a clarifying question and the user replied or left (conversation ends on the question). Keep leavers: abandonment is likely the key real-vs-simulator gap, since MR assumes the conversation continues after a question.
2. **Label real replies.** Codebook: `answered_fully`, `answered_partly`, `ignored`, `left`. Both teammates hand-label the same 50 (batch 1), compute Cohen's kappa, then an LLM labeler does the rest. Katya also labels 50 more alone (batch 2) so there are enough gold labels to validate the LLM labeler: in batch 1 only 33/50 were true clarifying questions (30 with a real request).
3. **Run the simulator** on the same histories, cut at the same point. Two conditions:
   - `full_goal`: `single_turn_prompt` = a full request reconstructed by an LLM from the whole real conversation (close to the paper's setup)
   - `minimal_goal`: `single_turn_prompt` = only the real first user message
   - 3 to 5 samples per moment at temperature 1.0. Label with the same labeler.
4. **Compare** reply-type distributions, real vs each condition. Chi-square plus bootstrap CIs per category. Headline chart.
5. **Calibrate.** 3 or 4 persona variants of the simulator prompt (terse, ignores questions, bails early). Fit mixture weights on a train split to match the real distribution; report on held-out split.
6. **Flip test.** For ~50 moments, generate 2 or 3 candidate assistant replies (ask first vs draft first), score MR under original vs calibrated simulator, report how often the top-ranked candidate changes. Pilot on 10 first.

Ownership: Katya owns 1 to 4 (data, labeling, simulator harness, stats). Amber owns 5 and 6.

## Environment
Mac. Do NOT `pip install collabllm` with deps: vllm and bitsandbytes break on macOS and aren't needed. The CollabLLM clone lives inside this repo folder at `collabllm/` but is gitignored (it's the authors' repo; each of us clones it).

From the repo root:
```bash
git clone https://github.com/Wuyxin/collabllm.git
cd collabllm
python3.12 -m venv .venv && source .venv/bin/activate   # any Python >= 3.10
pip install --no-deps -e .
pip install -r ../requirements.txt
# macOS: /run is read-only and collabllm writes a runtime dir there on import
echo 'export RUN_USER_DIR="$HOME/.cache/collabllm"' >> .venv/bin/activate
mkdir -p ~/.cache/collabllm && cd ..
```
Then always `source collabllm/.venv/bin/activate` from the repo root before running `src/` scripts.

Why the extras in `requirements.txt`: `setuptools` restores `distutils`, which collabllm imports but Python 3.12 removed; `torch` and `transformers` are imported by `collabllm.reward` (needed for MR in step 6, even via API). Both install fine on Mac.

Check: `python -c "from collabllm.modules.user_simulator import UserSimulator; from collabllm.reward import multiturn_aware_reward"`

API keys go in `.env` (never commit it). Calls go through litellm, so any provider works.

## Reproducing the data so far
```bash
python src/filter.py data/raw/data/train-0000{0,1,2}-of-00014.parquet --out data/candidates.jsonl
python src/sample_handlabel.py
```
`data/candidates.jsonl` and `data/labels/handlabel.json` (100 items: batch 1 = items 1–50 for both labelers, 20 dev / 30 test; batch 2 = items 51–100 for Katya only, all test) are committed, so this is only needed to verify. Raw shards download with `huggingface_hub.hf_hub_download('allenai/WildChat-1M', 'data/train-0000K-of-00014.parquet', repo_type='dataset', local_dir='data/raw')`.

Hand labeling (step 2 + step 1 precision check, combined): the page in `labeling/` is published at https://claude.ai/artifact/82KACDLLPD8wQ3CMZzxPtA. Each labeler's labels are private to them; the owner (Katya) can read all of them for kappa.

## CollabLLM code notes
- `collabllm/modules/user_simulator.py`: `UserSimulator(task_desc, single_turn_prompt, num_retries=10, **llm_kwargs)`. `llm_kwargs` must include `model`; defaults are `temperature=1.0`, `max_tokens=1024`. Call it with a list of `{"role", "content"}` messages; returns the user reply string.
- `collabllm/prompts/user_simulator.txt`: the simulator prompt. Placeholders: `{task_desc}`, `{single_turn_prompt}`, `{chat_history}`, `{terminal_signal}`. It asks for JSON with `current_answer`, `thought`, `response`. Persona variants for step 5 should be copies of this file.
- The simulator can return the termination signal (`COLLABLLM_TERMINATION_SIGNAL` in `collabllm/prompts`) instead of a reply. Map that to `left`.
- `collabllm/reward.py`: `multiturn_aware_reward(...)`, used in step 6.
- `notebook_tutorials/compute_mr_api.ipynb`: MR via API. Uses `num_samples=3`, `max_new_turns=4`.
- Repo scripts default to gpt-4o, some gpt-4o-mini. Use the same simulator model the paper used for the main comparison.

## Data: WildChat-1M
- Hugging Face: `allenai/WildChat-1M`, ODC-BY, no gating. ~838k conversations, ~3.4GB parquet. Toxic convos already removed.
- Prototype on a few shards before loading everything.
- Useful fields: `conversation_hash`, `model`, `turn`, `language`, and `conversation` (list of messages with `role`, `content`, `timestamp`, `redacted`, ...).
- Filter: `language == "English"`, an assistant message ending in `?` at any turn, whether or not a user message follows. Do NOT filter `turn >= 2`: a one-shot chat where the user leaves after the first question has `turn == 1`, so that filter removes exactly the first-turn leavers. A moment that is the last message of the conversation gets `real_next_user: null` (label `left`). Caveat for the report: "conversation ends here" is our proxy for leaving.
- Regex pass for clarifying phrasing (case-insensitive): `could you clarify`, `do you mean`, `which`, `what kind of`, `can you specify`, `please provide`, `more details`. Then an LLM classifier to confirm. Hand-check 50 for precision, including some leavers.
- Shard 0 (60k convos) gave 541 regex-hit moments in 436 convos; 113 (21%) end on the question, 44 of those with `turn == 1`. Expect 2 to 3 shards to be enough.
- Also drop: jailbreak-style first messages ("Developer Mode", "DAN"), gibberish first messages with no real request, and non-English turns inside English-tagged convos.
- Sample at the natural rate (draw moments uniformly, max one moment per conversation), or stratify by task type and reweight. Never oversample leavers, or the abandonment rate is wrong. Report the `left` rate after the classifier and filters, not the raw regex rate.

Output: `data/moments.jsonl`, one row per moment:
```json
{"moment_id": "...", "conversation_hash": "...", "task_type": "...",
 "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "...?"}],
 "real_next_user": "... or null if the user left",
 "real_first_user": "..."}
```

## Suggested layout
```
data/        raw shards (gitignored), candidates.jsonl, moments.jsonl, labels/
src/         filter.py, sample_handlabel.py, label.py, simulate.py, compare.py
labeling/    hand-labeling page (published artifact) + its moments.json
prompts/     classifier, labeler, goal reconstruction, persona variants
results/     simulator outputs (jsonl), charts
```

## Conventions
- Cache every API response to disk (jsonl keyed by moment_id + condition + sample index) so reruns don't re-pay.
- Run calls concurrently with a modest limit; respect rate limits.
- Use a cheap model (e.g. gpt-4o-mini) for the classifier and labeler; the paper's model only for the simulator itself.
- Budget: aim for under ~$80 total. Set a hard spend limit on the API key. Pilot every step on 10 items before scaling.
- Fixed random seeds for sampling and bootstrap.
- Katya prefers plain explanations of stats choices, framed like A/B test analysis.

## First checkpoint
Working `moments.jsonl` plus one simulator call running end to end in both goal conditions.
