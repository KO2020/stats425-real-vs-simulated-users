# STATS 425 final project: real vs simulated users in CollabLLM

UCLA STATS 425 (LLMs), fall 2026. Team: Katya + Amber.
Deadlines: talk Nov 30, report Dec 6 (5-page NeurIPS format).

## Research question
Do LLM user simulators respond to clarifying questions the way real people do, and if not, does that gap change which replies CollabLLM's multiturn-aware reward (MR) prefers?

Why it matters: CollabLLM trains on a reward computed by rolling conversations forward with a simulated user. Its simulator prompt tells the fake user to be vague early and let the AI ask for clarification. If the simulator answers clarifying questions more cooperatively than real people, MR may over-reward asking questions.

No model training. Inference only.

## Plan (6 steps)
1. **Get moments (WildChat).** Find ~300 real conversations where the assistant asked a clarifying question and the user replied or left (conversation ends on the question). Keep leavers: abandonment is likely the key real-vs-simulator gap, since MR assumes the conversation continues after a question.
2. **Label real replies.** Codebook: `answered_fully`, `answered_partly`, `ignored`, `left`. Codebook v2 (after round 1, used from round 2 on and by the LLM labeler):
   - Context: `task` / `not_task` (roleplay, story, casual chat; excluded) / `no_request` (gibberish, trolling; excluded), judged on the whole conversation up to the reply.
   - Clarifying: `yes` / `no` / `unsure`.
   - Kind: `couldnt_parse` (assistant couldn't restate the request) vs `needs_details` (request clear, something missing). Report the real-vs-simulator comparison separately for each: `needs_details` is the fair comparison for CollabLLM's setting (vague-on-purpose users); most real WildChat clarifying questions are `couldnt_parse`.
   - Reply: `answered_fully` = assistant now has what it needs to proceed, even if the user rephrased; `answered_partly` = assistant would still have to ask again.
   - Round 1 (v1 codebook, batch 1): kappa 0.43 on include, 0.22 on kind, 0.53 on reply (`src/agreement.py`, `results/agreement.json`). Disagreements were systematic: "no real request" used differently (Amber also used it for roleplay and empty messages), and confusion/preference had no home for "needs details". Report round 1 as-is; round 2 (batch 3, 30 fresh items) measures the v2 codebook.
   - Joint round 2 (batch 4, v2 codebook, `src/agreement_round2.py`, `results/agreement_round2.json`): include kappa 0.30 [0.12, 0.53], context 0.34; clarifying given both say task 11/11; kind ~0 (n=11); reply 3-level ~0 (n=11). All 13 include disagreements: Katya=task, Amber=not_task/no_request (Amber excluded 21/32, Katya 8/32), often casual openers followed by a real request (items 138, 158, 161), some borderline "testing the assistant" (143). Classifier include vs Katya 84% (kappa 0.57), vs Amber 56%; hidden rejects: Katya would include 2/7, Amber 0/7.
   - **DECISIONS (2026-11-25, after round 2):**
     - **Task scope = broad** (codebook wording "judge the whole conversation"; Katya's reading; what the classifier does). Keep classifier_v2 include as is. Report the task boundary as the main source of human disagreement and that it doesn't affect the clarifying judgment (11/11).
     - **Main outcome = `answered` / `ignored` / `left`** (merge answered_fully + answered_partly; 10/11 agreement; `left` needs no judgment). Fully vs partly only as a secondary breakdown with a caveat (Katya systematically stricter, both rounds).
     - **UPDATE (2026-11-25): `switched` is its own outcome. Main outcome = answered / switched / ignored / left.** Reply labeler v2 held out: agreed with Katya 81% but kappa 0.10, because it called 16/77 "ignored" where humans said answered; nearly all were the user dropping the question for a different request (humans read "assistant can proceed"; labeler read "question not answered"). For MR that's evidence asking didn't pay off, and the fixed-goal simulator has no reason to switch, so it's kept as a category. Reply labeler v3 (`prompts/reply_v3.txt`, `src/label_replies.py` default): answered_fully / answered_partly / switched / ignored; held-out: switched 21/104, ignored 14/104. Old hand reply labels used the other reading, so v3 is validated by an audit: batch 5 (items 163-192, `split: "audit"`, Katya only, one question answered/switched/ignored; 10 v3-switched + 8 ignored + 12 answered, shuffled, `drawn_as` hidden; `moment_id` has a `#audit` suffix). Page shows batch 5 to Katya, batch 4 to Amber.
     - **Audit result (batch 5, `src/eval_audit.py`, `results/audit_reply_v3.json`):** v3 vs Katya 52% raw, ~55% reweighted, kappa 0.26 (n=27 after dropping 3 empty-message items). Disagreements scattered, not one-directional; reply type is hard to code. Agreement was better on needs_details (8/12) than couldnt_parse (4/11), and when the user wrote 5+ words (8/11) than fewer (6/16).
     - **HEADLINE OUTCOME = left vs replied** (objective on both sides: real = conversation ends on the question; simulator = termination signal). Reply type (answered / switched / ignored) is exploratory, reported with its measured reliability.
     - **NARROWED SCOPE (2026-11-25): study population = `collab_like`** = included AND needs_details AND task type writing / coding / math (CollabLLM's domains). Task type from `prompts/task_type_v1.txt` (`classify.py --mode task`). Shards 3-5 added as `data/candidates_extra.jsonl` (923 moments, classifier outputs `__candidates_extra.jsonl`); `data/candidates.jsonl` stays frozen. Pool: 2,054 moments, 1,445 included, 416 collab_like (writing 198, coding 195, math 23; 19% left). Study sample `data/moments.jsonl`: 300 collab_like (seed 430; 20% left; 137 writing / 144 coding / 19 math), excluding hand-labeled conversations (batches 1-5). Re-audit = batch 6 (items 193-212, Katya only, 20 uniform replied collab_like moments not in the study sample); v3 labels for it are in `results/labeler/reply_v3__...__audit2_input.jsonl`, not looked at before Katya labels.
     - **Re-audit result (batch 6, collab_like, uniform, n=20; `python src/eval_audit.py --batch6`, `results/audit2_reply_v3.json`):** 3-way agree 65%, kappa 0.31 (up from ~55% / 0.26); answered vs not 65%, kappa 0.20. Narrowing helped a little, not enough: reply type stays exploratory. Several disagreements are ones where the reply arguably does answer (205, 206), so single-rater human noise is part of it. No more audit rounds before the talk.
     - **Simulator (`src/simulate.py`):** CollabLLM's own prompt, `parse_messages`, `extract_json`, termination signal and defaults (temp 1.0, max_tokens 1024) on `openai/gpt-4o-2024-08-06`; keeps the full JSON (thought, current_answer). task_desc per CollabLLM datasets: writing → "document editing", coding → "code generation", math → "question answering". full_goal = `prompts/goal_v2.txt` (gpt-4o-mini) from the conversation up to the question + 4 later messages (goal_v1 used the whole conversation and drifted to other tasks in multi-task chats). Sim cache path includes the goal prompt for full_goal. `data/full_conversations.jsonl` is built from raw shards (not in git). Pilot (10 moments × 3 samples): 60/60 parsed; terminated full_goal 1/30, minimal_goal 3/30; terminations were "goal satisfied" in the thought, not giving up; pilot moments had 0 real leavers (chance). ~1.5k in / 0.13k out tokens per call → full run 1,800 calls ≈ 2.7M in / 0.24M out.
     - **MAIN RESULT (2026-11-25, `src/compare.py` → `results/compare.json`, charts `src/plot_results.py` → `results/charts/`):** 300 collab_like moments, 3 simulator samples each, 1,800/1,800 parsed (~$10 gpt-4o; ~3.05M in / 0.25M out). Real leave rate 19.7% [15.3, 24.3]. Simulator full_goal 1.7% [0.8, 2.8], gap −18.0 pp [−22.6, −13.6], McNemar (sample 0) 56 vs 0 discordant, p≈3e−17. minimal_goal 1.8%, gap −17.9 pp [−22.7, −13.2]. By task (full_goal): writing 20.4 vs 3.4, coding 19.4 vs 0.0, math 15.8 vs 1.8 (n=19, CI crosses 0). Paired design: bootstrap over moments + McNemar; chi-square reported with the independence caveat.
     - **Report figures for the two tests** (`src/plot_stats.py`, run with `PYTHONPATH=src`): `results/charts/bootstrap_gap.png` (10,000-resample distribution of the gap, 95% band, zero line; closest resample to zero −8.7) and `results/charts/mcnemar.png` (paired 2x2 on sample 0: 241 both stayed, 3 both left, 56 real-only left, 0 sim-only left; 56 vs 0 against the 28/28 coin-flip line). Plain-language version for the write-up: bootstrap = "how big is the gap, give or take"; McNemar = "only disagreements count, and all 56 went one way".
     - **Exploratory add-ons (`src/explore.py` → `results/explore.json`, `results/charts/reply_mix.png`):** simulator terminations 31/1,800: 29 "satisfied", 2 "gave up" (from its own `thought`, `prompts/term_reason_v1.txt`). Reply mix per moment (answered / switched / ignored / left): real 63.7 / 8.0 / 8.7 / 19.7; sim full_goal 85.1 / 12.4 / 0.8 / 1.7; minimal_goal 85.2 / 11.8 / 1.2 / 1.8. Sim "switched" is mostly the simulator steering back to its assigned goal (CollabLLM prompt: "redirect the chat back to the main objective"), not giving up on the request. Plain-language explainer page: `results/explainer/index.html`, published at https://claude.ai/artifact/R6N1J3S9SUarFPvoEy5fD4.
     - **Kind split = exploratory** (report, don't headline; small-n caveat). kind_v4 vs Katya 73% (kappa 0.44, n=22).
   Original plan: Both teammates hand-label the same 50 (batch 1), compute Cohen's kappa, then an LLM labeler does the rest. Katya also labels 50 more alone (batch 2) so there are enough gold labels to validate the LLM labeler: in batch 1 only 33/50 were true clarifying questions (30 with a real request).
3. **Run the simulator** on the same histories, cut at the same point. Two conditions:
   - `full_goal`: `single_turn_prompt` = a full request reconstructed by an LLM from the whole real conversation (close to the paper's setup)
   - `minimal_goal`: `single_turn_prompt` = only the real first user message
   - 3 to 5 samples per moment at temperature 1.0. Label with the same labeler.
4. **Compare** reply-type distributions, real vs each condition. Chi-square plus bootstrap CIs per category. Headline chart. Main categories: answered / ignored / left (see step 2 decisions); split by kind only as exploratory.
5. **Calibrate.** 3 or 4 persona variants of the simulator prompt (terse, ignores questions, bails early). Fit mixture weights on a train split to match the real distribution; report on held-out split.
6. **Flip test.** For ~50 moments, generate 2 or 3 candidate assistant replies (ask first vs draft first), score MR under original vs calibrated simulator, report how often the top-ranked candidate changes. Pilot on 10 first.
   - **Reward metric (locked 2026-11-29, `src/flip_test.py`):** WildChat has no reference answers, so reference-based metrics (`accuracy`, `document->bleu`, `pass_rate`) don't apply. Using `metric_names=["interactivity", "token_amount"]`, `metric_weights=[1, -0.1]` — the non-reference subset of what `compute_mr_api.ipynb` uses. Judge: `gpt-4o-mini-2024-07-18` (swapped from the notebook's `claude-3-5-sonnet-latest` since we only have an OpenAI key; same model the classifier/labeler use). Simulator stays `gpt-4o-2024-08-06`; assistant `gpt-4o-mini-2024-07-18`. `num_samples=3`, `max_new_turns=4`. Calibrated mixture scored as expected value Σₚ wₚ · MR_p (same paired-design philosophy as `calibrate.py`), not a stochastic per-rollout draw.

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
`data/candidates.jsonl`, `data/candidates_v1.jsonl`, `data/labels/handlabel.json` (130 items: batch 1 = items 1–50 for both labelers, 20 dev / 30 test; batch 2 = items 51–100 for Katya only, all test; batch 3 = items 101–130, round 2, both labelers, v2 codebook, all test) and `data/labels/hand_labels.jsonl` (round-1 labels pulled from the page) are committed, so this is only needed to verify. Raw shards download with `huggingface_hub.hf_hub_download('allenai/WildChat-1M', 'data/train-0000K-of-00014.parquet', repo_type='dataset', local_dir='data/raw')`.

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
- Empty user messages exist in WildChat (someone hit Enter early). `real_first_user` = first non-empty user message (used by `minimal_goal`). Questions that reply to an empty message are dropped (141 in shards 0-2): they're an artifact, not a reaction to a request.
- Regex pass for clarifying phrasing (case-insensitive): `could you clarify`, `do you mean`, `which`, `what kind of`, `can you specify`, `please provide`, `more details`, `more context`, `more information` (last two added after round 1).
- Pool versions: `data/candidates_v1.jsonl` (1,097; original filter; hand-label batches 1-2 drawn from it) and `data/candidates.jsonl` (v2, 1,131; empty-message fix + extra phrases; 24% left). Batch 3 and the ~300 study sample come from v2, skipping conversations already hand-labeled. One moment per conversation, picked with a per-conversation seed. Then an LLM classifier to confirm. Hand-check 50 for precision, including some leavers.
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
- Use a cheap model for the classifier and labeler; the paper's model (gpt-4o) only for the simulator itself. Keys in the root `.env` (`OPENAI_API_KEY`, `GEMINI_API_KEY`). Pin dated model versions, never bare aliases or `-latest`.
  - Classifier/labeler: `openai/gpt-4o-mini-2024-07-18`. Simulator: `gpt-4o` (pin a dated snapshot, e.g. `gpt-4o-2024-08-06`).
  - Gemini free tier was tried and dropped: 20 requests per model per day (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`), and 3.7/3.8 Flash were overloaded. Results under `results/classifier/*gemini*` are from that attempt.
- Classifier (`src/classify.py`, `prompts/classifier_v2.txt`): LOCKED 2026-11-25 after dev only. Sees the conversation up to the question, never the reply (selecting on the reply would bias the reply distribution). Dev (20 items, v1 hand labels): include agrees with Katya 18/20 (precision 92%, recall 92%), Amber 16/20; remaining disagreements are human-split items or empty-message cases the v2 filter drops. v1 prompt on the same model: 17/20. Don't edit the v2 prompt; any change is a new version, measured on fresh labels. `src/eval_classifier.py` refuses non-dev items without `--final`.
  - Test result for include (held out, items valid under the v2 filter): agrees with Katya 78/102 (76%), precision 81%, recall 85%; round 2 only (v2 labels, n=30): 83%, precision 77%, recall 100%. Errors lean toward letting junk through (4 of 11 not_task/no_request called task in round 2).
  - Kind was bad in v2 (called 85% of the pool needs_details; caught 2/5 round-2 couldnt_parse, 10/48 round-1 "confusion"). Fixed with a kind-only prompt run only on v2-included moments, so include stays locked: `prompts/kind_v4.txt` (`classify.py --mode kind`). Rule: judge from the USER's words, not the assistant's boilerplate ("please provide more context" appears either way). Missing meaning of the user's own words → couldnt_parse; something the user has but didn't provide (picture, file, code, data, error) or a choice → needs_details. v3 (cued on assistant wording) overcorrected and was dropped. v4 on labeled items: round 2 13/17, round 1 (old labels, rough) 53/72 vs v2's 26/72. These labeled items were used to fix kind, so they're spent for kind: the joint round 2 (Katya + Amber) is the fresh kind measurement. Remaining round-2 misses were boundary cases ("Show the contents", "edit:"); the page codebook now states the same rule.
- Study pool: `src/build_study_pool.py` → `data/study_pool.jsonl` (all 1,131 v2-pool moments with `clf_context`, `clf_clarifying`, `clf_kind`, `included`). 815 included: needs_details 436 (19% left), couldnt_parse 379 (24% left); 316 excluded (31% left). Draw the ~300 study sample and the joint hand-label round from here.
- Joint round 2 = batch 4 (items 131-162, `sample_handlabel.py`, seed 428): 25 classifier-included (13 needs_details / 12 couldnt_parse by kind_v4) + 7 excluded, shuffled; `drawn_as` is in `handlabel.json` only, never on the page. 6/32 left. Skips conversations in batches 1-3. The page (`ROUND = 4`) shows only batch 4 to both labelers. Uses: kappa (Katya vs Amber) on the v2 codebook, the fresh held-out check of include and kind_v4, and the hidden rejects for what the classifier wrongly drops. Batch 3 ended up Katya-only (answer-key data, not kappa).
- Budget: aim for under ~$80 total. Set a hard spend limit on the API key. Pilot every step on 10 items before scaling.
- Fixed random seeds for sampling and bootstrap.
- Katya prefers plain explanations of stats choices, framed like A/B test analysis.

## First checkpoint
Working `moments.jsonl` plus one simulator call running end to end in both goal conditions.
