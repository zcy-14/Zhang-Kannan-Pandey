# Step-by-Step Plan: nPrint on netML VPN-nonVPN

Companion to [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md). This file is the "how"; steps are not yet assigned to people.

Each step has a **goal**, **instructions**, and **done when** (a check you can verify). Steps marked 🔀 can run in parallel with others once their dependencies are done. Steps marked ✂️ are cut first if you fall behind.

> **Caveat:** tool flags and dataset file layouts below are from memory of the nPrint/pcapML docs. Verify each against `--help` or the docs before relying on it, and fix this file when reality differs.

---

## Phase 0: Setup (do together, ~1 hour)

### Step 0.1: Repo and environment
**Goal:** one shared place to work and one environment everyone can reproduce.
1. Create a project folder (or repo) with the layout in PROJECT_CONTEXT.md §8.
2. Create `requirements.txt` (start with: numpy, pandas, scikit-learn, matplotlib, seaborn, pyarrow, autogluon.tabular, jupyter). Pin versions once things work.
3. Set `SEED = 0` in a shared `src/config.py`, along with paths and the class-granularity names.
4. Add `.gitignore` for raw data, large feature files and `.DS_Store`.

**Done when:** all three of you can clone, create the environment and `import src.config`.

### Step 0.2: Agree on conventions
**Goal:** avoid integration pain later.
1. Confirm the three contracts: `load_data(granularity)` → `X, y, groups`; split files `splits/{gran}_{random|session}.npz`; results rows in `results/results.csv` (`model, granularity, split, balanced_acc, macro_f1, seconds, notes`).
2. Decide the granularity names: `"7"`, `"18"`, `"31"`.
3. Post on the course channel: ask which other teams use this dataset, and offer to share the loader and split.

**Done when:** conventions are written in the README and the channel post is sent.

---

## Phase 1: Data and features

### Step 1.1: Get the data and see what you actually have
**Goal:** answer the open question: precomputed features, or raw pcaps?
1. Follow the netML VPN-nonVPN link from https://nprint.github.io/benchmarks/ and download the data (also reference https://www.unb.ca/cic/datasets/vpn.html).
2. List what arrived: file types, sizes, label files, and whether labels are embedded in the capture (pcapML stores labels as pcapng comments) or in a separate file.
3. Note the total size. If it won't fit on a laptop, plan to process on Colab or subsample for development.
4. Write 5 lines in the README: where the data came from, the license/terms, the download date.

**Done when:** a short `data/README.md` says what files exist, how they are labeled, and how big they are.

### Step 1.2: Understand the labels and what a "sample" is
**Goal:** know what one row of X is before building anything.
1. Find where the 7, 18 and 31-class labels come from. Does each sample carry all three, or are they derived by a mapping?
2. Find how a "sample" (flow) is defined in pcapML for this dataset.
3. Write out the mapping table (31 → 18 → 7) if the 7 and 18-class labels are derived by merging. Check it for consistency.
4. Print class counts for each granularity. Note the imbalance, and why balanced accuracy matters.

**Done when:** a table of class counts per granularity exists, and you can state in one sentence what one sample is.

### Step 1.3: Decide the session definition ⚠️ critical
**Goal:** hold out related samples together using a meaningful session or capture identifier.
1. Confirm what one dataset row represents (for example, one flow) and inspect the supplied metadata for a session ID, capture/recording ID, or another identifier that links multiple samples from the same collection session.
2. Use that supplied session or capture identifier as the group when it represents a shared collection session. Do not use a flow's 5-tuple as a fallback: if one row is already one flow, its 5-tuple identifies the sample rather than the session and can make the split effectively random.
3. Before splitting, count distinct groups overall and per class, and check how many samples each group contains. If the proposed identifier creates mostly one-sample groups or does not represent shared collection sessions, do not describe the resulting split as session-level.
4. If the dataset has no defensible session identifier, state that limitation and report that a session-level split cannot be constructed from the available metadata. Do not manufacture group IDs. If capture IDs are available but only approximate sessions, use them only with that limitation clearly explained.
5. Save one group ID per sample alongside the labels, and document the chosen identifier, why it is a reasonable proxy for a session, and per-class group counts.

**Done when:** the group definition is supported by dataset metadata, its suitability is checked and documented, and the session split can assert that no group appears in both train and test. If the metadata cannot support this, the limitation is explicitly reported instead of presenting a flow-level split as session-level.

### Step 1.4: Extract nPrint features
**Goal:** the feature matrix X.
1. If the data is raw pcap: install nPrint (https://github.com/nprint/nprint) and pcapML. Check the exact options with `nprint -h`. You will typically want IPv4, TCP, UDP headers and a small payload-bytes count, with a fixed number of packets per sample.
2. **Exclude IP addresses and ports** from the representation. Easiest approach: extract everything, then drop those column ranges by name in code, so the ablation in Step 4.2 is trivial.
3. Fix the number of packets per sample (the leaderboard/paper config uses a small fixed N; check what they used and match it, or document the difference).
4. Run on a small subset (a few hundred samples) first, and check the shape: `n_samples × (n_packets × bits_per_packet)`.
5. Run on the full dataset, and save as Parquet or `.npy` with a manifest (sample id, label_7, label_18, label_31, group).
6. Time the extraction. If it takes more than ~1 hour, run on Colab and store the output in Drive.

**Done when:** `features.parquet` (or equivalent) exists with the manifest and the IP/port columns identifiable.

### Step 1.5: Write the shared loader
**Goal:** one function everyone calls.
1. Implement `load_data(granularity, drop_ip_port=True)` returning `X, y, groups`.
2. Values: bits are in {-1, 0, 1} in nPrint (−1 = missing header). Decide whether to keep as-is (fine for tree models) or remap for linear and k-NN models. Document the choice.
3. Add tests: shapes agree, no NaNs, class set has the expected size (7/18/31), and no IP or port column is present when `drop_ip_port=True`.

**Done when:** `from src.data import load_data` works from a fresh notebook, and the tests pass.

---

## Phase 2: Splits and metrics

### Step 2.1: Random split (reproduces the paper)
1. 75/25 stratified random split on samples, per granularity, with `SEED`.
2. Save indices to `splits/{gran}_random.npz`.

**Done when:** 3 files exist, each with train and test indices, and class proportions in train and test match within rounding.

### Step 2.2: Session split
1. Use `StratifiedGroupKFold` (or `GroupShuffleSplit` where stratification is impossible) on `groups`, targeting about 75/25.
2. Handle classes with too few groups: record which classes appear only in train or only in test. Decide: drop them from the session-split evaluation (and say so), or merge. Never silently drop.
3. Save to `splits/{gran}_session.npz`.
4. **Add an assertion:** `set(groups[train]) ∩ set(groups[test]) == ∅`. It runs every time the splits load.

**Done when:** 3 session split files exist and the leakage assertion passes.

### Step 2.3: Metrics helper
1. Implement `evaluate(y_true, y_pred)` returning balanced accuracy and macro-F1, plus a per-class recall table and confusion matrix.
2. Implement `log_result(...)` appending to `results/results.csv`.
3. Unit-test it on a trivial case (the majority-class predictor on a balanced set should score balanced accuracy = 1/k).

**Done when:** the helper works, and the majority baseline's balanced accuracy equals 1/k (k = number of classes present).

---

## Phase 3: Models

### Step 3.1: Majority-class baseline
Run on all 3 granularities × 2 splits. Log results.
**Done when:** 6 rows in `results.csv`.

### Step 3.2: Random forest (the workhorse)
1. Start with scikit-learn defaults plus `n_estimators=200`, `class_weight="balanced"` (or compare with and without), `n_jobs=-1`, seeded.
2. Fit on the train indices, evaluate on the test indices, for each granularity × split (6 runs).
3. Record training time.
4. Save per-class recall and the confusion matrix for the 6 runs.
5. Optional small hyperparameter sweep (depth, `max_features`), selecting on a validation fold of the *train* set only, never the test set.

**Done when:** 6 rows in `results.csv`, plus a first look at the random-vs-session gap. **First sanity check:** the random-split numbers should be in the neighbourhood of the leaderboard. If they are way off, debug before moving on (wrong labels, feature bug or the wrong packet count).

### Step 3.3: AutoGluon, 7-class first
1. Use `TabularPredictor(label=..., eval_metric="balanced_accuracy")`.
2. Pass `time_limit` (start with ~15–30 min), a preset (e.g., `medium_quality`), and train only on the training indices.
3. Run random split, then session split. Log time and the best model.
4. **Record the time and memory use.** Use this to decide the budget for Step 3.4.

**Done when:** 2 rows in `results.csv` with time limits noted.

### Step 3.4: AutoGluon, 18 and 31 classes (time-boxed)
1. Reuse the Step 3.3 configuration with the same `time_limit` for every run (fairness).
2. Run on Colab if the laptop struggles. Save leaderboards from AutoGluon (`predictor.leaderboard`).
3. If a run doesn't finish, report what you got and state the limit. A truncated run that is documented is fine.

**Done when:** up to 4 more rows, or a documented reason for each missing one.

### Step 3.5 ✂️: Extra classical models
k-NN (use a sensible metric for bit features, e.g. Hamming, and subsample if slow) and logistic regression (remap −1 → 0 or use a separate indicator, and standardize if needed). Same protocol as Step 3.2.
**Done when:** rows logged, or the step is cut and noted in the report.

---

## Phase 4: Analysis

### Step 4.1: Headline analysis, random vs session
1. Build the core table: for each granularity and model, the random BA/F1, the session BA/F1, the gap, and the leaderboard number.
2. Plot a grouped bar chart: x = granularity, bars = random vs session (one panel per model).
3. Look at which classes lose the most under the session split (per-class recall difference). Look at the confusion matrix for the worst-affected classes.
4. Write 1–2 paragraphs: how large is the gap, is it consistent across models, and what does it say about the benchmark? A small gap is a valid finding, so report it plainly.

**Done when:** table, plot and interpretation paragraph exist.

### Step 4.2 ✂️: IP/port ablation
1. Re-run the random forest (random split, then session split) with `drop_ip_port=False`.
2. Compare with the main results. This quantifies the leak the instructor warned about.

**Done when:** 1 extra table or figure.

### Step 4.3: Feature analysis
1. Random-forest feature importances, aggregated by header field (e.g., TCP flags, window size, IP TTL, payload bytes) and by packet position.
2. A short note on whether the model leans on a few fields or on the whole representation. This addresses the learning objective (model vs. representation).

**Done when:** one importance plot and a short interpretation.

---

## Phase 5: Writeup and polish

### Step 5.1: Lit review paragraph
Cover: nPrint (Holland et al., CCS '21), the ISCX VPN-nonVPN dataset (Draper-Gil et al.), and 2–4 papers on leakage or evaluation pitfalls in network traffic classification. Search, read abstracts, and cite accurately (do not cite anything you haven't opened).

### Step 5.2: Report
Suggested outline:
1. Problem and why it matters
2. Related work (the paragraph above)
3. Data and features (what a sample is, nPrint config, IP/port exclusion)
4. Evaluation protocol (random split, session split with definition, metrics)
5. Results (core table first), then the ablation and the feature analysis
6. Discussion and limitations (time-boxed runs, dropped classes, single seed)
7. Reproducibility instructions
8. Acknowledgments: collaborators, other teams, outside sources, AI tools used

### Step 5.3: One-click reproducibility
1. Build the project notebook as the clear entry point. Start with a title and short plain-language summary of the research question and headline comparison. Add a "How to run" section near the top that gives the environment setup, exact data location/download instructions, and the expected run path.
2. Organize the notebook into reader-facing sections in this order:
   - **Question and project overview:** why application identification matters, what you are testing, and the main comparison.
   - **Dataset and sample definition:** data source, what one row/sample represents, the three label granularities, and any relevant class imbalance.
   - **Experimental setup:** nPrint representation and excluded fields, metrics, random split, and the session/capture split definition. Explain any limitation if the dataset metadata cannot support a genuine session-level split.
   - **Load and validate data:** paths/configuration, loading, shape and label checks, class counts, and group checks.
   - **Baselines and models:** majority baseline and random forest as the core models; AutoGluon runs and their time limits as the planned extension.
   - **Results and interpretation:** a consolidated table first, then plots and relevant per-class results, each followed by a short explanation of what it shows.
   - **Conclusion and limitations:** answer the research question without overstating results, and note constraints such as split feasibility or time-boxed runs.
   - **Reproducibility and acknowledgments:** where outputs/data live, how to rerun expensive work, team contributions, outside sources, and AI tools used.
3. For each major section, use a short Markdown cell to state its purpose and method before the code. Keep code cells focused on one coherent task, runnable in notebook order, and followed by a Markdown cell interpreting important output. Use section headings, readable tables, labeled figures, and concise captions; avoid unexplained output dumps and long blocks of prose.
4. Use repository-relative paths and shared configuration rather than machine-specific paths. Make loading and validation fail with a clear message when required data is missing or malformed. Keep the notebook understandable from its Markdown and saved results, while ensuring the documented execution path genuinely reproduces the reported results. Explain how any cached or time-boxed AutoGluon results are produced and refreshed.
5. Remove dead cells, stale or misleading outputs, and exploratory leftovers. Run **Restart Kernel and Run All** from a fresh environment, then have a teammate who did not write the notebook verify the instructions and results.

**Done when:** a reader can understand the question, follow the notebook's sections from setup through conclusions, and reproduce the reported tables and figures from a fresh environment using the documented run path.

### Step 5.4: Presentation
Reuse the core table, the gap plot and one confusion matrix. Prepare a 1-sentence answer to "is the benchmark inflated?".

---

## Dependency map

```
0.1 → 0.2 → 1.1 → 1.2 → 1.3 → 1.4 → 1.5
                          └──────────┐
                                     ├→ 2.1, 2.2 (need groups) 🔀 2.3
1.5 + 2.1–2.3 → 3.1 → 3.2 → 3.3 → 3.4 → 3.5 ✂️
3.2 → 4.1 → 4.2 ✂️, 4.3
5.1 can start any time (🔀); 5.2 after 4.x; 5.3 last
```

## Checkpoints (suggested)

| End of week | Should have |
|---|---|
| 1 | Steps 0.1–1.5 done, plus 2.3 and 3.1 |
| 2 | Steps 2.1–2.2, 3.2, and first core table (random forest) |
| 3 | Steps 3.3–3.4, 4.1, 4.3; start 4.2 and 5.1 |
| 4 | 5.2–5.4, a clean run-all test, buffer |

If behind at the end of week 2, cut in this order: 3.5, 4.2, AutoGluon 31-class, AutoGluon 18-class. Never cut 4.1.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Dataset too big for laptop | Subsample for development; run full extraction on Colab; store features, not pcaps |
| Few sessions per class makes session split unstable | Report per-class group counts; use a looser second definition as a robustness check; say which classes were excluded |
| AutoGluon too slow | Same fixed time limit for all runs; 7-class first; report truncated runs honestly |
| Can't match leaderboard numbers | Check packet count, label granularity mapping, balanced vs plain accuracy, and the exact split before blaming the model; document remaining differences |
| Integration mismatches between teammates | Use the 3 contracts from Step 0.2; run the tests from Step 1.5 |
