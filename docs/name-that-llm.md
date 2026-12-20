# Name That LLM — experiment trace

## Problem / metric
18-author classification, balanced accuracy (mean per-class recall), grouped by unseen prompts; code competition
requires `submission.parquet` writing `/kaggle/working/submission.parquet` on hidden rerun.

## Baseline / local experiments
- Built classical TF-IDF (word+char) + 23 stylometry features; LogisticRegression/SGD/ComplementNB/LinearSVC ensemble
  under StratifiedGroupKFold by `prompt_id`: best OOF balanced accuracy **~0.310** (LR .297, SGD .179, NB .240, SVC .309).
- Insight: classical stylometry is far below leaderboard (~0.844 top; public reader notebooks ~0.752–0.761).
- Public reader stack findings: Qwen3.8-27B NF4 reader e162 coefficient 2.2 (bonus / reader weights), GLM-5.3
  int4/Flash IQ3 readers, Kimi-K3 contrastive probe, ATLAS Qwen3-4B adapter paired comparisons, prompt posterior DP,
  Gaussian clustering, cluster-assign postprocessing (TF-IDF word/char TF-IDF cosine + Hungarian assignment).
- Existing private kernels built earlier:
  - `artorias12/ntl-0754-public-reader-ensemble` (0754) based on Paysis `ntl 743 pub27lp20` with NF4 reader 2.2 /
    0.40 native embedding / 0.44 ATLAS; likely expected ~0.752–0.755.
  - `artorias12/ntl-0789-cluster-assign-on` (0789) adds `NTL_CLUSTER_ASSIGN` recipe (both thr0.12 cap1 gate) on top
    of 0754. Submitted **#60125107**; status **PENDING** for >2 h (code competition rerun queue/inference ~1.15 h+).
- Prior completed submissions: 58154859 score **0.675** (rank ~4959/10432, top ~47.5%), 58027387 0.668.
- If pending 0789 lands near source expectation (~0.75), it moves into top ~5% (silver) territory; public top is 0.844.
- Rejected/misidentified lead: `foodwood/s6e12-...-0-83908` is a different competition (Playground S6E12), not NTT.
- Latest public intel: many forks at 0.754–0.756 (csvyyds/ievafil/etc), mzishran V15 target 0.756/0.761, foodwood
  ledger 0.839 is S6E12. No new public notebook above 0.761 found in latest list; pending 0789 likely uses 0.752 base +
  improvements + cluster assign.
- Submission budget: 1/5 daily used (pending counts). Next action: monitor #60125107; when score posts, compare to
  0.675 and only spend further slots on a new public/ensemble variant with verified preview/output.
