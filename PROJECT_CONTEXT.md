# Project Context: Reproducing nPrint for Application Identification (netML VPN-nonVPN)

Team: Chengyue Zhang, Diya Kannan, Anusha Pandey
Course: ML Systems. Proposal submitted; no resubmission needed.

## 1. One-paragraph summary

We reproduce the nPrint application-identification results on the netML VPN-nonVPN benchmark (pcapML leaderboard: 81.9 / 66.2 / 60.9 balanced accuracy at 7 / 18 / 31 classes). Our headline experiment is **random split vs. session-level split at all three granularities**, to test whether the published numbers are inflated by train/test leakage. If the gap is large, that is a finding about the benchmark. If it is small, that is reassuring and also worth reporting.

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

**Data:** netML VPN-nonVPN (https://www.unb.ca/cic/datasets/vpn.html) with pcapML/nPrint labels at 7, 18 and 31 classes.

**Features:** nPrint bit-level packet representation (fixed number of packets per flow, padded). Drop IP address and port fields. Optional ablation: with vs. without them, to quantify the leak.

**Splits (per granularity):**
- *Random split:* the paper's 75/25 split (reproduces the published setup).
- *Session split:* group by session and keep each session entirely in train or test (GroupShuffleSplit / GroupKFold). **Decide the session definition early** (5-tuple flow, source capture file or source host) and write it down. Use the same split files for every model.

**Models (in priority order):**
1. Majority-class baseline.
2. Random forest (runs on laptop; the workhorse).
3. AutoGluon, 7-class first; then 18 and 31 with a fixed time limit.
4. Stretch: k-NN, logistic regression.

**Metrics:** balanced accuracy (primary) and macro-F1. Also per-class recall and a confusion matrix for the headline cases. Compare to the leaderboard's 81.9 / 66.2 / 60.9.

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
- Lit review paragraph (split: Chengyue writes nPrint/netML background, Diya writes leakage/evaluation papers, Anusha writes AutoGluon/baseline models).
- Final notebook "run all" test, done by someone who did not write that section.
- Report, acknowledgments (including AI tools used) and presentation.

## 7. Interfaces between us (agree on these first)

- **Data contract:** `load_data(granularity)` returns `X` (numpy/pandas, no IP/port), `y`, `groups` (session id). Chengyue owns it.
- **Split contract:** `splits/{granularity}_{random|session}.npz` with train and test indices. Diya owns it.
- **Results contract:** every model writes one row to `results/results.csv` with columns `model, granularity, split, balanced_acc, macro_f1, seconds`. Diya's plotting reads only this file.
- Seeds fixed (`SEED = 0`) everywhere.

## 8. Proposed repo layout

```
project/
  README.md              # how to run, one entry point
  PROJECT_CONTEXT.md     # this file
  notebook.ipynb         # end-to-end run
  src/ data.py splits.py metrics.py models.py
  splits/                # saved indices
  results/results.csv
  figures/
  report/
```

## 9. Decisions

- **Session definition (Step 1.3), decided 2026-12-05: the burst proxy.** The dataset has no session or capture identifier, so `groups` = `load_data(..., group_by="burst")` (`capture_bursts` in `src/data.py`): samples of one 31-class label sorted by start time, a new burst after a gap of more than 10 minutes. This is inferred from timestamps, not supplied, and the report must say so. Consequence: 28 of 31 classes have 3 or fewer bursts, so classes that land only in train or only in test under the session split must be recorded and reported (Step 2.2), never dropped silently. Treat the session-split gap as a lower bound on leakage, since a burst can still contain several true sessions.
- **Packets per sample (Step 1.4), decided 2026-12-05: keep 10** (`features.N_PACKETS`), matching the paper's Table 1 for netML Non-VPN (the paper's example commands use 5, which contradicts its table). No payload bytes (`PAYLOAD_BYTES = 0`, the paper's setting for 18 and 31 classes); the published 7-class 81.9 adds 10 payload bytes per packet, so a 7-class comparison against 81.9 needs `PAYLOAD_BYTES = 10` (the 76.1 in the paper matches our default). Most columns are padding (median sample has 2 packets), which makes the matrix large (158,355 x 8,960 int8 after dropping IP/port); subsample if a model is too slow on a laptop, and say so.
- **Features:** the raw pcaps had to be processed ourselves; we use our own nPrint-style bit layout (`src/features.py`), not the official `nprint` binary, and say so in the report.

## 10. Open questions

- Which other teams use this dataset? Share the loader and split.
- Does the compute budget allow AutoGluon on 31 classes? Decide after the 7-class timing.
