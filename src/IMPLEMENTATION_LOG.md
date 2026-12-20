# Implementation Log — Name That LLM

## Sources inspected
- Overview: https://www.kaggle.com/competitions/name-that-llm/overview
- Data: https://www.kaggle.com/competitions/name-that-llm/data
- Rules: https://www.kaggle.com/competitions/name-that-llm/rules
- Code list: https://www.kaggle.com/competitions/name-that-llm/code?sort=votes
- Discussion: https://www.kaggle.com/competitions/name-that-llm/discussion

## Step-by-step log

### Step 1 — Access and grading extraction
- **Action:** Fetched rendered pages via reader endpoint; data page initially shows "sign in to accept rules" but file schema is public.
- **Findings:**
  - Metric = balanced accuracy = mean per-class recall over K=18 models.
  - Train: 2,699 passages from 150 prompts; test interactively has 3 rows, hidden rerun ~4,000 passages from **unseen prompts**.
  - Output must be `submission.parquet` with `id,model`, valid labels only, every id exactly once.
  - Labels: 5 OpenAI, 4 Google Gemini, 5 Anthropic, 1 Qwen, 2 ZAI, 1 Moonshot.
- **Decision:** Optimize macro recall and validate grouped by `prompt_id`.
- **Why:** Unequal per-class test counts and prompt shift make random-split accuracy misleading.

### Step 2 — Public leaderboard/notebook intel
- **Observed:** Public top notebooks ~0.754; titles include:
  - “How to Hit Silver: 0.750 Public Exact Lab x Neon”
  - “Name That LLM | A Second Vote for Qwen”
  - “Name That LLM | One Prompt, 18 Worlds”
  - “0.753 | Qwen3.8-27B NF4 + Kimi + Paired ATLAS”
- **Discussion:** TF-IDF + stylometry ensemble reported grouped CV 0.360, distinct-author CV 0.461, but LB 0.335. Top uses learned LLM readers/embeddings, multiple model families, paired/contrastive features.
- **Decision:** Build a correct offline-safe classical baseline + validation scaffold, and design an optional embedding branch; plan neural reader features as the main path to top 10.
- **Why:** Without GPU model weights/attachments we cannot reproduce 0.75 directly, but classical baseline proves pipeline and gives a floor; top solutions are feature/representation-driven, not just TF-IDF.

### Step 3 — Notebook feature design
- **Action:** Implemented in `notebook.ipynb`:
  - 23 stylometry/structural features (length, word/sentence stats, punctuation, markdown, bullets, line breaks, quote/dash ratios, long-word/capitalization rates).
  - Word TF-IDF (1–2 grams, max 80k, sublinear, strip accents).
  - Char TF-IDF (char_wb 2–5 grams, max 120k).
  - StandardScaler on dense stylometry, hstacked sparse.
- **Why:** LLM families differ strongly in formatting/punctuation cadence, sentence length, and function-word distributions. Char n-grams capture tokenization/markup quirks without tokenizer dependence.

### Step 4 — Validation/model decisions
- **Action:** Used `StratifiedGroupKFold` on `prompt_id` when available (fallback StratifiedKFold if <2 groups), 5 folds.
- **Models:** Ensemble of LogisticRegression (class_weight balanced, C=2), SGDClassifier (modified_huber, alpha=1e-4, balanced), ComplementNB (alpha=0.3); average probabilities.
- **Why:** Class-balanced linear models are strong on high-dimensional sparse text and directly support macro recall; NB adds a different inductive bias; averaging reduces variance. Avoided heavy neural training by default so notebook runs in CPU/9h without external weights.

### Step 5 — Optional transformer branch
- **Action:** Added guarded `NTL_USE_EMB=1` branch installing `sentence-transformers` and using `BAAI/bge-small-en-v1.5` mean-normalized embeddings appended to sparse features.
- **Why:** Provides a safe GPU/Internet path if Kaggle enables it, without breaking core offline run. Did not make it default to avoid failure if internet is disabled or package unavailable.

### Step 6 — Output and validation checks
- **Action:** Final ensemble refit on all train; predict test; enforce:
  - columns `id,model`; correct row count; unique ids; no nulls; labels subset of 18.
  - Writes `submission.parquet` (required) and `submission.csv` (debug) to `/kaggle/working` (or cwd).
- **Why:** Avoid disqualification from malformed submissions.

### Step 7 — Deferred improvements / top-10 plan
- Cache LLM reader features (embeddings/logprob/perplexity/token-level scores) from open-weight models such as Qwen3.8-27B NF4 and Kimi; train MLP/logreg/GBM stacking head.
- Add paired features/cluster assignment and per-class calibration thresholds on grouped OOF.
- **Not done now:** Actual data is gated (`401` on download), so notebook could not be executed locally; it is written for Kaggle runtime where competition data is mounted automatically.

## Current status
- ✅ Strategy extracted and public intel incorporated.
- ✅ Kaggle notebook baseline created with grouped CV, valid-submission writer, optional embedding branch.
- ⏳ Needs Kaggle run to measure actual CV/LB and tune features/models.
- ⏳ Neural reader/stacking path is roadmap, not yet implemented (requires GPU weights/features).

### Step 8 — Local classical baseline measured + public SOTA research
- **Action:** Downloaded competition data with working Kaggle auth; ran 5-fold StratifiedGroupKFold (by prompt_id) classical experiments locally on CPU.
- **Observed:** word+char TF-IDF + stylometry: LR 0.297, SGD 0.179, ComplementNB 0.240, LinearSVC 0.309; best classical ensemble ~0.310 OOF balanced accuracy. Public LB top is ~0.844; top public notebooks (~0.754) depend on attached open-weight reader-model assets (Qwen3.8-27B NF4, GLM-5.3, Kimi-K3, adapters) and paired/sibling voting.
- **Decision:** Classical-only cannot approach top 10. For a strong submission we need to replicate/adapt a public reader-model pipeline using attached public Kaggle datasets/models, then ensemble additional heads; budget one GPU run after validating asset list/CPU pipeline. GPU usage still 0h.
