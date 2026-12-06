# Project Context: Reproducing nPrint for Application Identification (netML VPN-nonVPN)

Team: Chengyue Zhang, Diya Kannan, Anusha Pandey
Course: ML Systems. Proposal submitted; no resubmission needed.

## 1. One-paragraph summary

We reproduce the nPrint application-identification results on the netML VPN-nonVPN benchmark (pcapML leaderboard: 81.9 / 66.2 / 60.9 balanced accuracy at 7 / 18 / 31 classes). Our headline experiment is **random split vs. session-level split at all three granularities**, to test whether the published numbers are inflated by train/test leakage. If the gap is large, that is a finding about the benchmark. If it is small, that is reassuring and also worth reporting.

## 1b. Findings from Phase 1 (data inspected 2026-12-05)

Details are in [data/README.md](data/README.md). The ones that change the plan:

- **The data is raw packets, not features.** `traffic.pcapng.gz` (57 MB) is a pcapML-labelled capture: 158,355 samples, 529,019 packets, median 2 packets per sample, 97% UDP. It is the "netML Non-VPN" set from the nPrint paper (Holland et al., CCS '21, arXiv 2008.02695, Table 1 and Sec. 5.4.1), recreated from the netML flow features, so counts and splits are close to but not identical with the original challenge. Our Drive file ID matches the link on the benchmark page.
- **One combined label per sample.** Each packet comment is `sampleID,easylabel_mediumlabel_hardlabel` (format documented on the benchmark page), e.g. `p2p_torrent_torrent`. The 7-class label is the first part, the 18-class label the second (the application) and the 31-class label is the whole string (the benchmark's "hard" label is its third part, which maps one-to-one onto the whole string; see the label-naming decision in Section 9). The 18-class set merges across categories (e.g. `facebook` appears under chat, audio, video and tor), so it does not nest in the 7 classes. That matches the netML challenge design. Mapping: `labels_from_full` in `src/data.py`.
- **Heavy imbalance.** Smallest classes have 5 samples (31 and 18 classes) and 109 (7 classes); the largest has 113,150 (7 classes). Balanced accuracy is essential.
- **No session or capture identifier.** There is no metadata beyond the label. Timestamps exist (12 days, 2015-03-30 to 2015-06-05) but most classes come from very few capture bursts: with a 10-minute gap, 28 of 31 classes have 3 or fewer bursts, and 19 of 31 occur on a single day. Any split by session leaves many classes with one group. **This threatens the headline experiment and needs a team decision** (see Section 9).
- **Paper settings we match.** IPv4 + TCP + UDP headers, 10 packets per sample (Table 1; the paper's example commands say 5), 75/25 random split, AutoGluon optimizing macro-F1. Published balanced accuracy: 18 classes 66.2, 31 classes 60.9 (headers only), 7 classes 76.1 headers only and 81.9 with 10 payload bytes per packet.
- **The paper removes IP addresses only; ports stay in.** Our default drops both (instructor guidance). So the faithful reproduction drops IPs and keeps ports, and the IP/port ablation is no longer optional for a fair comparison. The loader's `drop_ip_port` flag currently drops or keeps both together; an IP-only option still has to be added.
- **The comparison column in the paper** (67.3 / 42.1 / 34.9) is the netML leaderboard's balanced F1; 81.9 / 66.2 / 60.9 are nPrintML's own balanced accuracy.

## 2. Instructor feedback (what we must do)

- Make random-vs-session split comparison the headline, at all three granularities.
- AutoGluon x3 granularities is heavy: **do 7-class first, time-box 18 and 31.** Random forest is the model that runs everywhere.
- Split by session/capture, never by packet. State exactly how.
- Report the benchmark's metric (balanced accuracy, plus macro-F1) next to the published number. Plain accuracy is not comparable.
- **IPs and ports are a leak, not a feature.** Exclude them from the nPrint bits and say so.
- Do a short lit review (a paragraph and a handful of citations).
- Talk to other teams using this dataset: share the loader, agree on a split, compare numbers.
- Compute is laptop plus Colab. Small and done well beats big and half done.
- Acknowledge collaborators, outside sources and AI tools in the report.

## 3. Deliverables

1. Code runnable end to end: one notebook ("restart kernel and run all") or script plus README. Every data file included or linked.
2. Written report (PDF or rendered notebook) with results and plots inline.
3. Graded on clarity and one-click reproducibility (A = runs with one click and is well documented).

## 4. Experimental design

**Data:** netML Non-VPN, pcapML version (`traffic.pcapng.gz`, see Section 1b), derived from ISCX VPN-nonVPN (https://www.unb.ca/cic/datasets/vpn.html), with labels at 7, 18 and 31 classes. Downloaded with `python -m src.download_data`; not stored in git.

**Features:** nPrint bit-level packet representation, our own implementation in `src/features.py` (not the official `nprint` binary; say so in the report): IPv4 480 bits, TCP 480, UDP 64, optional payload bytes, -1 for absent headers or packets, 10 packets per sample padded with -1. Full matrix 158,355 x 10,240 int8 (1.6 GB), 8,960 columns after dropping IP/port. Drop IP address and port fields by default. Run the ablation with ports kept, which is the paper's setup.

**Splits (per granularity):**
- *Random split:* the paper's 75/25 split (reproduces the published setup).
- *Session split:* group by session and keep each session entirely in train or test (GroupShuffleSplit / GroupKFold). **The session definition is unresolved**: the dataset supplies no session or capture ID, and a 5-tuple is not a session (one row is already one flow). Candidate: the capture-burst proxy (`load_data(..., group_by="burst")`: same-label samples separated by gaps of at most 10 minutes), which is inferred from timestamps and must be labelled as a proxy. Because most classes have 1 to 3 bursts, record the classes that end up only in train or only in test (Step 2.2) and report them. Use the same split files for every model.

**Models (in priority order):**
1. Majority-class baseline.
2. Random forest (runs on laptop; the workhorse).
3. AutoGluon, 7-class first; then 18 and 31 with a fixed time limit.
4. Stretch: k-NN, logistic regression.

**Metrics:** balanced accuracy (primary) and macro-F1. Also per-class recall and a confusion matrix for the headline cases. Compare to the published 81.9 / 66.2 / 60.9. For a like-for-like comparison, the 7-class 81.9 needs 10 payload bytes per packet (`PAYLOAD_BYTES = 10`); with headers only the published value is 76.1.

**Core results table (the report's centerpiece):**

| Granularity | Model | Random split BA / F1 | Session split BA / F1 | Gap | Leaderboard BA |
|---|---|---|---|---|---|
| 7 | ... | | | | 81.9 |
| 18 | ... | | | | 66.2 |
| 31 | ... | | | | 60.9 |

**Learning objective:** does the model or the nPrint representation drive accuracy, and how much of the reported accuracy comes from leakage?

## 5. Timeline (four weeks, adjust to the real deadline)

| Week | Milestone |
|---|---|
| 1 | Data downloaded, nPrint features extracted, loader and split definitions agreed (and shared with other teams). Majority baseline working. |
| 2 | Random forest on all 3 granularities, random vs session split. First version of the core table. |
| 3 | AutoGluon on 7-class, then time-boxed 18 and 31. IP/port ablation. Plots. |
| 4 | Lit review paragraph, report, notebook clean-up and a clean "run all" test, acknowledgments. Buffer. |

**Cut list if behind (cut in this order):** k-NN / logistic regression, IP/port ablation, AutoGluon 31-class, AutoGluon 18-class. Never cut the random-vs-session comparison.

## 6. Division of labor

Roles follow the proposal. Everyone shares the README, report and presentation, and everyone reviews each other's code.

### Chengyue: data and features
- Download the dataset and extract nPrint features. Verify the shape and padding.
- Write the shared loader (`load_data(granularity)` returns X, y, groups).
- Drop IP/port columns and document it.
- Majority baseline and feature analysis (which bit regions matter; feature importances from the random forest).
- Optional: IP/port ablation.

### Diya: splits, metrics, results and charts
- Define "session" and implement the random and session splits. Save the split indices to disk so all models use identical ones.
- Write the metrics helper (balanced accuracy, macro-F1, per-class recall, confusion matrix).
- Build the core results table, gap plots and per-class charts. Compare to the leaderboard.
- Sanity-check for leakage (no group overlap between train and test; assert it in code).
- Coordinate with other teams on the loader and split. Own the final results-comparison section of the report.

### Anusha: labels and main models
- Check labels: class counts, granularity mappings (7/18/31), imbalance, duplicates or mislabeled files.
- Random forest across granularities and both splits.
- AutoGluon: 7-class first, then time-boxed 18 and 31 (Colab). Record time limits and presets.
- Stretch: k-NN and logistic regression.
- Own the modeling section of the report.

### Shared
- Lit review paragraph (split: Chengyue writes nPrint/netML background, Diya writes leakage/evaluation papers, Anusha writes AutoGluon/baseline models). **Status:** a single draft paragraph exists in `report/lit_review.md` (nPrint, ISCX/Draper-Gil, netML, Arp et al., Zhao et al.). Only the nPrint paper was read in full; the other sources were seen as search-result abstracts only, so each team member should open the papers they own and confirm the claims before submitting (table at the bottom of that file).
- Report draft: `report/report.md` (see Section 9). Sections 1 to 4 are written; results sections are templates.
- Final notebook "run all" test, done by someone who did not write that section.
- Report, acknowledgments (including AI tools used) and presentation.

## 7. Interfaces between us (agree on these first)

- **Data contract:** `load_data(granularity, drop_ip_port=True, group_by="burst")` returns `X` (pandas DataFrame of int8 bits, no IP/port by default), `y` (Series of labels), `groups`. The dataset has no session ID, so `groups` is the capture-burst proxy by default (see §9); `group_by=None` returns the manifest's own group column, which is `None` here. Chengyue owns it. Row order matches `data/features/manifest.csv`, which also holds `sample_id`, all three labels, `n_packets` and `start_time`.
- **Split contract:** `splits/{granularity}_{random|session}.npz` with train and test indices, plus `eval_classes` and `train_only_classes`. Diya owns it.
- **Results contract:** every model writes one row to `results/results.csv` with columns `model, granularity, split, balanced_acc, macro_f1, seconds`. Diya's plotting reads only this file.
- Seeds fixed (`SEED = 0`) everywhere.

## 8. Proposed repo layout

```
project/
  README.md              # how to run, one entry point
  PROJECT_CONTEXT.md     # this file
  notebook.ipynb         # end-to-end run (built in Phase 4; see 9c)
  src/ config.py pcapng.py features.py data.py          # done (Phase 1)
       download_data.py build_features.py inspect_dataset.py
       splits.py metrics.py                              # done (Phase 2, Diya; random and session)
       per_class.py                                      # per-class recall, gap and confusion matrices from saved predictions
       models.py autogluon_models.py                     # Phase 3: majority, rf, AutoGluon all run (7/18/31, both splits); knn1 added in Phase 4
       analysis.py importance.py                         # Phase 4: core table, intervals, plots, distance check; feature importances
  tests/test_phase1.py test_phase2.py test_phase4.py   # pytest tests/ (synthetic data, no dataset needed)
  3-Unsupervised-Learning.ipynb   # an earlier course assignment, kept as the style reference for notebook.ipynb (see 9c)
  data/                  # raw/ and features/ are git-ignored; see data/README.md
  splits/                # saved indices
  results/results.csv
  figures/               # class_counts.png exists; gap and importance plots to come
  report/                # report.md (draft), lit_review.md (draft with source-check table)
```

## 9. Decisions

- **Evaluation splits, reinstated 2026-12-05: random 75/25 and the session (burst) split, as the instructor asked.** We briefly dropped the session split (commit `64df1a5`) while debugging slow random forest runs, then restored it once it was clear the split was not the cause: the stalled runs were full-size (8,960 columns) fits that paged to swap, and they stalled the same way on the random split; the session train set is actually larger (152,958 rows vs 118,766). The runs became fast by shrinking the data (40,000-row subsample, then the first 4 packets' columns), not by changing the split. The decisions below on the burst proxy, split method, small session test set and matched classes stand.
- **Session definition (Step 1.3), decided 2026-12-05: the burst proxy.** The dataset has no session or capture identifier, so `groups` = `load_data(..., group_by="burst")` (`capture_bursts` in `src/data.py`): samples of one 31-class label sorted by start time, a new burst after a gap of more than 10 minutes. This is inferred from timestamps, not supplied, and the report must say so. Consequence: 28 of 31 classes have 3 or fewer bursts, so classes that land only in train or only in test under the session split must be recorded and reported (Step 2.2), never dropped silently. Treat the session-split gap as a lower bound on leakage, since a burst can still contain several true sessions.
- **Packets per sample (Step 1.4), decided 2026-12-05: keep 10** (`features.N_PACKETS`), matching the paper's Table 1 for netML Non-VPN (the paper's example commands use 5, which contradicts its table). No payload bytes (`PAYLOAD_BYTES = 0`, the paper's setting for 18 and 31 classes); the published 7-class 81.9 adds 10 payload bytes per packet, so a 7-class comparison against 81.9 needs `PAYLOAD_BYTES = 10` (the 76.1 in the paper matches our default). Most columns are padding (median sample has 2 packets), which makes the matrix large (158,355 x 8,960 int8 after dropping IP/port); subsample if a model is too slow on a laptop, and say so.
- **Split method (Step 2.2), decided 2026-12-05 (Diya to confirm):** keep the custom per-label burst search in `src/splits.py` instead of the plan's `StratifiedGroupKFold`. Whole bursts go to test per 31-class label so the share is closest to 25%, keeping at least one burst in train; single-burst labels go entirely to train ("train only", listed in `splits/summary.csv`, never silently dropped). Splits are built once on the 31-class label and reused at 7 and 18 classes. On our burst groups `StratifiedGroupKFold` (4 folds, shuffled, seed 0) gave a test fold of 0.05% of samples covering 3 classes, so it is not usable here.
- **Session test set is small and covers only some classes:** the session test set is 3.4% of samples (5,397), not 25%, because most classes have 1 to 3 bursts of very uneven size. It can score 5 of 7, 11 of 18 and 16 of 31 classes (7-class `p2p` and `tor` are not scored; file-transfer has 0.9% in test; audio is 72% of the test samples). Report test size and per-class support next to every session-split number and call the scores noisy. The session-split gap is a lower bound on leakage, covering only classes with 2 or more bursts.
- **Matched classes for the headline comparison:** score the random split on the session split's `eval_classes` (`evaluate(..., labels=split.eval_classes)`) so the gap compares the same classes, and also report the random split on all classes (the leaderboard-comparable number). The core table shows both.
- **AutoGluon validation hold-out, decided 2026-12-05:** AutoGluon needs a validation set, so `src/autogluon_models.py` holds out a stratified random 25% of the train indices for both splits. For the session split this leaks bursts between AutoGluon's fit and validation parts (model selection somewhat optimistic; the test set is untouched). A whole-burst hold-out was rejected: only 128 samples from 2 of 7 classes. State this in the report.
- **Feature check, 2026-12-05:** our bit layout (`src/features.py`) was compared with the official nPrint source (github.com/nprint/nprint, `src/packet/*.cpp`): IPv4 480 bits with options padded by the fill value (-1), TCP 480, UDP 64, absent headers all -1; the field order matches. We also decoded 8,180 packets' bits and compared TTL, protocol, source address, ports, UDP fields, TCP window and the -1 padding with an independent parse: 0 mismatches. All 394,482 packets in the first-10 of each sample are Ethernet/IPv4 (nPrint also handles IPv6, which does not occur here). **Not done:** we did not run the official `nprint` binary (building it on macOS needs `brew install argp-standalone autoconf automake`), so equality with its output is checked by reading its source, not by diffing outputs.
- **Features:** the raw pcaps had to be processed ourselves; we use our own nPrint-style bit layout (`src/features.py`), not the official `nprint` binary, and say so in the report.
- **Report format and status (Step 5.2), 2026-12-05:** the report is a Markdown file, `report/report.md`, to be exported to PDF at the end (the proposal promised a PDF); the notebook is the code entry point. The draft has sections 1 to 4 (problem, related work, data and features, evaluation protocol) written from what we know, with the session proxy and its limits stated plainly. Sections 5 to 7 (results, ablations, discussion) are templates with `TODO` markers, plus team contributions, acknowledgments (including AI use) and references. Figure 1 (`figures/class_counts.png`, class sizes at 7, 18 and 31 classes on a log scale) is embedded; its plotting code should move into the notebook. The report's core table uses the layout from Section 4 plus the matched-classes column from the decision above, and compares the 7-class result with the paper's 76.1 (headers only), not 81.9.
- **Lit review sources (Step 5.1), 2026-12-05:** the paragraph in `report/lit_review.md` cites Holland et al. (nPrint, CCS '21), Draper-Gil et al. (ICISSP '16), Barut et al. (netML, arXiv 2004.13006), Arp et al. (USENIX Security '22) and Zhao et al. (SIGCOMM '25). Two further preprints on ISCXVPN2016 and label provenance came up in the search and were left out because their authors and review status were not confirmed. Note that Zhao et al.'s warning is about splitting by packet instead of by flow, while the nPrint split is already by sample, so we cite them for the leakage principle and the baseline advice, not as a criticism of the nPrint split itself.

## 9b. Phase 3 modelling: process and results (2026-12-05)

**Process, in order.**
1. Baselines: majority class (score is 1/k by construction) and random forest (`src/models.py`; 200 trees, `class_weight="balanced"`, seed 0).
2. The full random forest (118,766 x 8,960 int8 on the random split) stalled: memory use pushed the laptop into swap (about 9 to 10 GB), on the random split as well as the session split, so the split was not the cause. Fixes, both logged with a note in `results.csv`: train on a 40,000-row subsample (`--max-train 40000`), or keep only the first 4 packets (3,584 columns, `--n-packets 4`, logged as `rf_p4`) and train on every training row. The 4-packet columns are the main comparison, since most samples have 2 packets or fewer.
3. IP/port ablation, random split, 40,000-row subsample: ports kept (the paper's setup, `rf_ports`) and IPs and ports kept (`rf_ip_port`). Keeping IPs and ports raises 7-class balanced accuracy from 0.444 to 0.520, which is the size of the host leak.
4. AutoGluon (`src/autogluon_models.py`, version 1.6.3 with the lightgbm, catboost, xgboost and fastai extras): `medium_quality`, `eval_metric="balanced_accuracy"`, 20-minute limit per run, first 4 packets, trained on the split's train indices, test set scored once. The validation set is a random 25% of the train rows (decision in Section 9). Runs were launched in the background (`nohup`), 7-class first, then 18 and 31 with the same limit. Leaderboards are in `results/autogluon/leaderboard_p4_{gran}_{split}.csv`; saved predictors (2 GB) are git-ignored; test predictions are in `results/predictions/` (the 12 `rf_p4_*` and `autogluon_p4_*` files, 9.8 MB, are committed; the majority and subsample-rf files stay untracked).
5. Tests: 30 pass (`pytest tests/`), including the leakage check on the real split files.

**Results** (balanced accuracy; matched = the random split scored on the classes the session split can score; seed 0, one run each; all use IPs dropped and ports dropped, 4 packets, full training set).

| Model | Classes | Random, all classes | Random, matched | Session | Gap (matched minus session) |
|---|---|---|---|---|---|
| majority | 7 / 18 / 31 | .143 / .056 / .032 | .200 / .091 / .062 | .200 / .091 / .062 | 0 |
| rf_p4 | 7 | .503 | .566 (5 classes) | .284 | .282 |
| rf_p4 | 18 | .541 | .662 (11 classes) | .435 | .227 |
| rf_p4 | 31 | .501 | .605 (16 classes) | .127 | .478 |
| autogluon_p4 | 7 | .716 | .799 (5 classes) | .276 | .523 |
| autogluon_p4 | 18 | .640 | .762 (11 classes) | .393 | .369 |
| autogluon_p4 | 31 | .562 | .702 (16 classes) | .180 | .522 |
| leaderboard (headers, 10 packets, IPs dropped, ports kept) | 7 / 18 / 31 | 81.9 (with payload; 76.1 without) / 66.2 / 60.9 | | | |

**Superseded for the random forest:** the `rf_p4` rows above are the Phase 3 laptop run; Phase 4 reran `rf_p4` on another machine with different results (see 9c, "Machine discrepancy"), and the report uses the rerun. Macro-F1 is in `results/results.csv`. AutoGluon macro-F1: random .749 / .674 / .542, session .158 / .295 / .104. Run times: 1202 to 1521 s per AutoGluon run (the random 7-class run took longest, with about 5 minutes of overhead after the limit).

**What the results say.**
- The random-vs-session gap on matched classes is large at every granularity and for both models (0.23 to 0.52). The gap is the headline finding. Caveat: it mixes leakage between neighbouring samples with a shift in capture period, the session test set is only 3.4% of samples, and it is one seed, so the size of the gap is noisy.
- A stronger model does not help on the session split: AutoGluon is far better than the random forest on the random split (7-class .716 vs .503), but on the session split the two end up close (.276 vs .284 at 7 classes; .180 vs .127 at 31). This points to the random split's score coming from nearby samples, not from features that carry over.
- On the random split, AutoGluon at 4 packets with no IPs or ports comes close to the paper's numbers (7-class .716 vs the paper's 76.1 without payload; 18-class .640 vs 66.2; 31-class .562 vs 60.9). Remaining differences: 4 instead of 10 packets, ports dropped (the paper keeps them), our own feature code and split, and a 20-minute time limit.

**Per-class analysis** (`python -m src.per_class`, no retraining): `results/per_class/per_class.csv` (recall, precision, F1, support and `in_session_eval` for each model, granularity, split and class), `per_class_gap.csv` (random vs session recall per session-evaluable class, largest drop first) and `confusion/` (12 count matrices, true label as rows). Recall means match `results.csv` for all 12 runs. Example: at 31 classes AutoGluon's recall drops most for `audio_voipbuster` (.86 to .04), `chat_icq` (.82 to .00) and `chat_aim` (.79 to .04).

**Handoff to Phase 4** (2026-12-05).
- Needs only committed files: `results/results.csv`, `results/per_class/`, `results/autogluon/leaderboard_p4_*.csv` and `results/predictions/{rf_p4,autogluon_p4}_*.csv`. Leaderboard numbers are in `src/config.py` (percent). Step 4.1 (core table, grouped bar chart, per-class losers) can start from these.
- Needs the built data (git-ignored): `python -m src.download_data`, `python -m src.build_features`, `python -m src.splits`. Step 4.3 (feature importances) needs a refit, since no random forest is saved: `python -m src.models --models rf --n-packets 4`, then group `feature_importances_` by the field and packet in each column name (`p{packet}_{field}_{bit}`).
- Step 4.2 (IP/port ablation) is not done on the session split: the `rf_ports` and `rf_ip_port` rows are random-split only, on a 40,000-row subsample.
- Carry the caveats below into the report.

**Caveats to state in the report.**
- AutoGluon skipped some models because of memory (the swap was nearly full): `RandomForestGini` and `RandomForestEntr` in both 7-class runs, and random forest and extra-trees variants in some of the 18 and 31-class runs (the log shows 4 skips each for the random forest models and 3 each for the extra-trees models across the 18 and 31-class runs; per-run model sets are in the leaderboard CSVs and have not been compared). The best model was the weighted ensemble every time.
- The session split's AutoGluon model selection is somewhat optimistic (random validation hold-out).
- Random forest rows without `_p4` (`rf`, `rf_ports`, `rf_ip_port`) trained on a 40,000-row subsample and cover the random split only, so they do not compare with the `_p4` rows.

## 9c. Phase 4 analysis and notebook (2026-12-06, done)

**Who and where.** Anusha took over all of Phase 4, including Step 4.1 (planned for Diya) and Step 4.3 (planned for Chengyue); Team contributions in the report and notebook say so (each member still has to confirm their line). Phase 4 ran on Anusha's Windows machine (34 GB RAM, 12 cores, Python 3.12, scikit-learn 1.9.1, AutoGluon 1.6.3) with the data, features and splits built locally. AutoGluon was not rerun.

**Machine discrepancy (important).** Rerunning the identical `rf_p4` code on this machine gave much higher random-split balanced accuracy than the Phase 3 laptop run: .637 / .618 / .581 vs .503 / .541 / .501 at 7 / 18 / 31 classes (session .345 / .436 / .154 vs .284 / .435 / .127). Splits are identical (same test indices and labels). On the 7-class random split the two runs agree on only 72% of test predictions; the laptop model is far more biased toward the largest class (audio recall .991 vs .770, file-transfer .156 vs .671). The cause is not known: either an unpinned scikit-learn version difference (most likely) or a difference in the X.npy built on each machine. **Ask the teammate who ran Phase 3 for their `pip show scikit-learn` version and the MD5 of their `data/features/X.npy`**, so we can name the cause. Consequences: `rf_p4` rows and predictions were replaced with this machine's runs (old values are in git history, commit 64ee488 and earlier); every random-forest and 1-NN comparison uses this machine; AutoGluon numbers come from the laptop and may be affected; `requirements.txt` now pins this machine's versions. The first draft of 9c (ports +8 to 12 points, 10 packets +15 points) compared this machine's ablations with the laptop's `rf_p4` and was wrong; corrected below.

**Decisions.**
- **Notebook built at the end of Phase 4** (`notebook.ipynb`, generated from a builder script, then executed with `jupyter nbconvert --execute --inplace`). It follows the style of `3-Unsupervised-Learning.ipynb` (the team's reference, not a stray file): title and summary, how to run, numbered sections, short code cells with a markdown intro and a "What this shows" cell after each result, acknowledgments at the end. The code lives in `src/`; each cell calls one function.
- **What "Restart & Run All" reruns (flagged at the top of the notebook):** by default it downloads and builds the data if missing, builds splits if missing, reruns the majority baseline, `rf_p4` and the importance refit, and rebuilds every table and figure from `results/`. It loads saved results for AutoGluon, the 1-NN model and its distance check, and the ablations. `RUN_EXPENSIVE = True` retrains all of it (about 2.5 hours, about 16 GB RAM).
- **Confidence intervals:** 95% bootstrap on balanced accuracy from saved predictions, resampling test rows within each true class (2,000 draws, seed 0); gap intervals bootstrap the two test sets independently. They cover test-set sampling only, so they understate uncertainty, most of all for the session split.
- **Extra model: 1-nearest neighbour** (`knn1_p4`, `HammingOneNN` in `src/models.py`): Hamming distance as a one-hot matrix product in chunks; about 150 s per random-split run here. Doubles as the leakage check.
- **Extra experiment: identifier fields** (`rf_noid_p4`, `--features no_ids`): drops `ID_FIELDS` = IP ID, IP checksum, TCP seq / ack / checksum, UDP checksum, on top of IPs and ports. Added after the importances showed these fields dominate.
- **Charts** follow the dataviz skill's reference palette (validated); static PNGs in `figures/`.
- **Prediction files in git:** only those the analysis reads (`majority_*`, `knn1_p4_*`, `rf_p4_*`, `rf_noid_p4_*`, `autogluon_p4_*`); the other ablation predictions are git-ignored and their scores are in `results.csv`.

**Results.** Balanced accuracy in percent, 95% bootstrap interval; IPs and ports dropped, 4 packets (`results/analysis/core_table.csv`).

| Classes | Model | Random, all | Random, matched | Session | Gap (matched minus session) |
|---|---|---|---|---|---|
| 7 | knn1_p4 | 67.4 [64.5, 70.3] | 68.7 [67.8, 69.8] | 33.6 [31.8, 35.4] | 35.1 [33.1, 37.2] |
| 7 | rf_p4 | 63.7 [62.2, 65.5] | 70.0 [69.0, 70.9] | 34.5 [33.1, 36.1] | 35.5 [33.7, 37.2] |
| 7 | autogluon_p4 | 71.6 [69.0, 74.1] | 79.9 [79.1, 80.8] | 27.6 [26.0, 29.2] | 52.3 [50.4, 54.2] |
| 18 | knn1_p4 | 60.9 [59.2, 62.6] | 70.7 [68.6, 72.6] | 44.4 [42.2, 46.6] | 26.3 [23.2, 29.3] |
| 18 | rf_p4 | 61.8 [60.2, 63.5] | 74.9 [72.9, 76.7] | 43.6 [41.6, 45.5] | 31.3 [28.6, 34.0] |
| 18 | autogluon_p4 | 64.0 [62.2, 65.7] | 76.2 [74.0, 78.5] | 39.3 [37.0, 41.7] | 36.9 [33.7, 40.1] |
| 31 | knn1_p4 | 56.3 [54.1, 58.7] | 64.1 [61.7, 66.6] | 16.1 [14.5, 17.7] | 48.1 [45.2, 51.1] |
| 31 | rf_p4 | 58.1 [56.4, 59.9] | 69.4 [67.2, 71.8] | 15.4 [14.2, 16.7] | 54.0 [51.3, 56.9] |
| 31 | autogluon_p4 | 56.2 [54.4, 58.0] | 70.2 [67.9, 72.5] | 18.0 [15.9, 20.4] | 52.2 [48.9, 55.3] |

Random-forest variants (balanced accuracy %, 7 / 18 / 31; `results/analysis/ablation.csv`), all from this machine:

| Variant | Random, all | Random, matched | Session |
|---|---|---|---|
| rf_p4 (IPs and ports dropped) | 63.7 / 61.8 / 58.1 | 70.0 / 74.9 / 69.4 | 34.5 / 43.6 / 15.4 |
| rf_ports_p4 (ports kept, the paper's setup) | 62.5 / 60.9 / 58.2 | 68.6 / 73.3 / 69.5 | 33.9 / 44.6 / 16.6 |
| rf_ip_port_p4 (IPs and ports kept) | 75.4 / 67.7 / 63.9 | 85.3 / 82.6 / 77.9 | 35.6 / 43.6 / 17.0 |
| rf_noid_p4 (identifier fields also dropped) | 53.9 / 48.7 / 42.4 | 48.5 / 46.4 / 35.6 | 34.1 / 51.6 / 27.3 |
| rf_p10 (all 10 packets) | 65.2 / 61.4 / 58.3 | 68.4 / 73.2 / 69.5 | 34.0 / 42.9 / 15.7 |

**What the results say** (written up in report sections 5 to 7 and notebook Section 6).
- Random split close to the paper (AutoGluon 71.6 / 64.0 / 56.2 vs 76.1 / 66.2 / 60.9); session split collapses: matched gap 26 to 54 points for every model, all intervals far from zero.
- AutoGluon's random-split advantage does not carry over: lowest session score at 7 and 18 classes. AutoGluon's own validation scores on the session split are .77 to .80 vs test .18 to .39.
- 1-NN is about as good as the random forest on the random split.
- Exact duplicates are rare (0.1% random, 0.6% session), but near-copies are not: random-split median distance to the nearest training row is 16 bits vs 35 on the session split; 15% vs 1.5% within 10 bits; the nearest neighbour has the same 31-class label 57% vs 8% of the time (`results/analysis/nn_distance.csv`, `figures/nn_distance.png`).
- Importances (`figures/importance.png`): IP checksum 19 to 22%, IP ID 18 to 21%, UDP checksum 14 to 18%; the identifier fields total 59 to 64%; packets 1 and 2 carry 80 to 87%. The checksums are computed over the IP addresses (and the UDP pseudo-header over ports), so they partly leak the dropped fields.
- **Dropping the identifier fields closes most of the gap:** random matched falls 22 to 34 points, session stays (7) or rises (+8 at 18, +12 at 31); gap 14.4 [12.6, 16.2] / −5.2 [−8.1, −2.2] / 8.3 [5.2, 11.5] (`figures/id_fields.png`, `results/analysis/id_fields.csv`). The clearest result of the project.
- Ports change nothing (−1.6 to +1.2 points). IP addresses add 6 to 12 points on the random split, 0 to 2 on the session split. 10 packets vs 4: within ±1.7 points everywhere, so 4 packets cost nothing.
- Per-class (18 classes, AutoGluon): voipbuster, email, icq, aim fall to near-zero recall on the session split; aim and icq become hangouts or skype, voipbuster becomes ftps (50%) or torrent (30%).

**Files.** Code: `src/analysis.py`, `src/importance.py`, `src/models.py` (knn1, `no_ids`), `src/per_class.py` (knn1 added). Tables: `results/analysis/{core_table,ablation,id_fields,duplicates,nn_distance,nn_distance_rows}.csv`, `results/importance/`, `results/per_class/`. Figures: `class_counts` (now made by code), `gap`, `id_fields`, `per_class_gap`, `confusion_{autogluon,rf}_p4_18`, `nn_distance`, `importance`. Report: draft-status box, §4.4, §5 to §7 and §8 written; Anusha's contribution and AI-use lines updated. Tests: `tests/test_phase4.py` (5 tests; 35 pass in total).

**Left for Phase 5.**
1. A teammate who did not write the notebook runs it from a fresh clone (Restart & Run All) and checks the numbers match.
2. Each member confirms their Team contributions and Acknowledgments lines (report and notebook); Diya adds her AI-tool use.
3. Check the cited papers (`report/lit_review.md`), then remove the draft box and HTML comments and export the report to PDF.
4. Ask the Phase 3 teammate for their scikit-learn version and X.npy checksum (machine discrepancy above).
5. Optional: repeat the identifier-field experiment with AutoGluon or several seeds.

- **Label naming and the random split (found 2026-12-06):** the 31-class classes are named by the whole `easy_medium_hard` string (`labels_from_full` in `src/data.py`), not by the third part. A rename briefly went into the repo (third part only) and would have broken reproduction: stratified sampling depends on the label names, so the random split built on a fresh clone shared only 22,941 of 39,589 test rows with the split behind every saved prediction, and the saved 31-class predictions (full names) would not have matched a freshly built `eval_classes`. The code now uses the full strings again. Check done: all 30 files in `results/predictions/` match the rebuilt splits row for row and label for label, and 24 balanced-accuracy cells recomputed from them match `results/analysis/core_table.csv` to within 0.2 points. The random split reproduced identically under a different scikit-learn version (1.7.2 in the check, against the pinned 1.9.1), so the split is not what differed between the two machines. **Do not rename the 31 classes without rerunning every model.**
- **Python and memory (found 2026-12-06):** the pinned numpy, scikit-learn and matplotlib versions do not install on Python 3.10, so the README tells users to use Python 3.12 (the version the results came from). The default notebook run needs about 8 GB of RAM.

## 10. Open questions

**Resolved:**
- Features are not precomputed: the data is raw pcapML packets, so we extract the nPrint bits ourselves (20 seconds for the full set).
- The 7, 18 and 31-class labels are the three parts of one `easy_medium_hard` string (rules in Section 1b, documented on the benchmark page).
- The Drive file ID matches the benchmark page's link, so we have the intended file.
- Session definition and packets per sample: see Section 9 (burst proxy; 10 packets).

**Open:**
- **Verify the cited papers (Draper-Gil, netML, Arp et al., Zhao et al.)** by opening them and checking the claims in `report/lit_review.md`; fix or drop any citation that does not hold up. Delete the "how much was read" section from that file before submitting.
- **Fill in the report's results sections** (5 to 7) from `results/results.csv` once models have run, and have each member confirm their line in Team contributions and Acknowledgments.
- **Report entry point:** `notebook.ipynb` exists and the report's reproduction section points to it; it still needs a run on the machine of someone who did not write it.
- Dataset license and terms (UNB ISCX VPN-nonVPN) are still to be read; the benchmark page says "Disallowed Features: None", so dropping IPs and ports is our choice, not a benchmark rule.
- Which other teams use this dataset? Share the loader and split.
- ~~Does the compute budget allow AutoGluon on 31 classes?~~ Yes: with 4 packets and a 20-minute limit each run takes 20 to 25 minutes on the laptop (see Section 9b).
- **Not yet run:** AutoGluon with all 10 packets, several seeds, the official `nprint` binary check, logistic regression. (Done in Phase 4: ablations on the session split, the random forest with 10 packets, 1-NN and the identifier-field experiment; see 9c.)
