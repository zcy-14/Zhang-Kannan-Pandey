# Project Context: Reproducing nPrint for Application Identification (netML VPN-nonVPN)

Team: Chengyue Zhang, Diya Kannan, Anusha Pandey
Course: ML Systems. Proposal submitted; no resubmission needed.

## 1. One-paragraph summary

We reproduce the nPrint application-identification results on the netML VPN-nonVPN benchmark (pcapML leaderboard: 81.9 / 66.2 / 60.9 balanced accuracy at 7 / 18 / 31 classes). Our headline experiment is **random split vs. session-level split at all three granularities**, to test whether the published numbers are inflated by train/test leakage. If the gap is large, that is a finding about the benchmark. If it is small, that is reassuring and also worth reporting.

## 1b. Findings from Phase 1 (data inspected 2026-12-05)

Details are in [data/README.md](data/README.md). The ones that change the plan:

- **The data is raw packets, not features.** `traffic.pcapng.gz` (57 MB) is a pcapML-labelled capture: 158,355 samples, 529,019 packets, median 2 packets per sample, 97% UDP. It is the "netML Non-VPN" set from the nPrint paper (Holland et al., CCS '21, arXiv 2008.02695, Table 1 and Sec. 5.4.1), recreated from the netML flow features, so counts and splits are close to but not identical with the original challenge. Our Drive file ID matches the link on the benchmark page.
- **One combined label per sample.** Each packet comment is `sampleID,easylabel_mediumlabel_hardlabel` (format documented on the benchmark page), e.g. `p2p_torrent_torrent`. The 7-class label is the first part, the 18-class label the second (the application) and the 31-class label the third. The 18-class set merges across categories (e.g. `facebook` appears under chat, audio, video and tor), so it does not nest in the 7 classes. That matches the netML challenge design. Mapping: `labels_from_full` in `src/data.py`.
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
- **Split contract:** `splits/{granularity}_random.npz` with `train` and `test` indices (the paper's 75/25 stratified random split, built once on the 31-class label and shared by all granularities). Diya owns it.
- **Results contract:** every model writes one row to `results/results.csv` with columns `model, granularity, split, balanced_acc, macro_f1, seconds`. Diya's plotting reads only this file.
- Seeds fixed (`SEED = 0`) everywhere.

## 8. Proposed repo layout

```
project/
  README.md              # how to run, one entry point
  PROJECT_CONTEXT.md     # this file
  notebook.ipynb         # end-to-end run
  src/ config.py pcapng.py features.py data.py          # done (Phase 1)
       download_data.py build_features.py inspect_dataset.py
       splits.py metrics.py                              # done (Phase 2, Diya; random split only)
       models.py autogluon_models.py                     # majority + rf done (Phase 3); AutoGluon runner untested
  tests/test_phase1.py test_phase2.py   # pytest tests/ (synthetic data, no dataset needed)
  data/                  # raw/ and features/ are git-ignored; see data/README.md
  splits/                # saved indices
  results/results.csv
  figures/               # class_counts.png exists; gap and importance plots to come
  report/                # report.md (draft), lit_review.md (draft with source-check table)
```

## 9. Decisions

- **Evaluation split, decided 2026-12-05: a single random 75/25 split (the paper's setup); no session-level split.** `src/splits.py` writes `splits/{7,18,31}_random.npz`; the session split code, `_matched` scoring and train-only handling were removed (they are in git history if we want them back). Consequences: the random-vs-session leakage comparison is no longer part of the project, so the report must not claim leakage-free numbers, and should say a random split can overestimate accuracy because related samples (same capture burst) can fall on both sides. The smallest 18- and 31-class labels have 1 test sample, so their per-class numbers are very noisy; report support. **Still describing the session comparison and needing a team rewrite:** sections 1, 2, 4, 5 and 6 of this file and Steps 1.3, 2.2, 3.x and 4.1 of PROJECT_STEPS.md.
- *Superseded by the random-split decision above (kept for the record).* **Session definition (Step 1.3), decided 2026-12-05: the burst proxy.** The dataset has no session or capture identifier, so `groups` = `load_data(..., group_by="burst")` (`capture_bursts` in `src/data.py`): samples of one 31-class label sorted by start time, a new burst after a gap of more than 10 minutes. This is inferred from timestamps, not supplied, and the report must say so. Consequence: 28 of 31 classes have 3 or fewer bursts, so classes that land only in train or only in test under the session split must be recorded and reported (Step 2.2), never dropped silently. Treat the session-split gap as a lower bound on leakage, since a burst can still contain several true sessions.
- **Packets per sample (Step 1.4), decided 2026-12-05: keep 10** (`features.N_PACKETS`), matching the paper's Table 1 for netML Non-VPN (the paper's example commands use 5, which contradicts its table). No payload bytes (`PAYLOAD_BYTES = 0`, the paper's setting for 18 and 31 classes); the published 7-class 81.9 adds 10 payload bytes per packet, so a 7-class comparison against 81.9 needs `PAYLOAD_BYTES = 10` (the 76.1 in the paper matches our default). Most columns are padding (median sample has 2 packets), which makes the matrix large (158,355 x 8,960 int8 after dropping IP/port); subsample if a model is too slow on a laptop, and say so.
- *Superseded by the random-split decision above (kept for the record).* **Split method (Step 2.2), decided 2026-12-05 (Diya to confirm):** keep the custom per-label burst search in `src/splits.py` instead of the plan's `StratifiedGroupKFold`. Whole bursts go to test per 31-class label so the share is closest to 25%, keeping at least one burst in train; single-burst labels go entirely to train ("train only", listed in `splits/summary.csv`, never silently dropped). Splits are built once on the 31-class label and reused at 7 and 18 classes. On our burst groups `StratifiedGroupKFold` (4 folds, shuffled, seed 0) gave a test fold of 0.05% of samples covering 3 classes, so it is not usable here.
- *Superseded by the random-split decision above (kept for the record).* **Session test set is small and covers only some classes:** the session test set is 3.4% of samples (5,397), not 25%, because most classes have 1 to 3 bursts of very uneven size. It can score 5 of 7, 11 of 18 and 16 of 31 classes (7-class `p2p` and `tor` are not scored; file-transfer has 0.9% in test; audio is 72% of the test samples). Report test size and per-class support next to every session-split number and call the scores noisy. The session-split gap is a lower bound on leakage, covering only classes with 2 or more bursts.
- *Superseded by the random-split decision above (kept for the record).* **Matched classes for the headline comparison:** score the random split on the session split's `eval_classes` (`evaluate(..., labels=split.eval_classes)`) so the gap compares the same classes, and also report the random split on all classes (the leaderboard-comparable number). The core table shows both.
- **AutoGluon validation hold-out, decided 2026-12-05:** AutoGluon needs a validation set, so `src/autogluon_models.py` holds out a stratified random 25% of the train indices; the test set is never touched.
- **Feature check, 2026-12-05:** our bit layout (`src/features.py`) was compared with the official nPrint source (github.com/nprint/nprint, `src/packet/*.cpp`): IPv4 480 bits with options padded by the fill value (-1), TCP 480, UDP 64, absent headers all -1; the field order matches. We also decoded 8,180 packets' bits and compared TTL, protocol, source address, ports, UDP fields, TCP window and the -1 padding with an independent parse: 0 mismatches. All 394,482 packets in the first-10 of each sample are Ethernet/IPv4 (nPrint also handles IPv6, which does not occur here). **Not done:** we did not run the official `nprint` binary (building it on macOS needs `brew install argp-standalone autoconf automake`), so equality with its output is checked by reading its source, not by diffing outputs.
- **Features:** the raw pcaps had to be processed ourselves; we use our own nPrint-style bit layout (`src/features.py`), not the official `nprint` binary, and say so in the report.
- **Report format and status (Step 5.2), 2026-12-05:** the report is a Markdown file, `report/report.md`, to be exported to PDF at the end (the proposal promised a PDF); the notebook is the code entry point. The draft has sections 1 to 4 (problem, related work, data and features, evaluation protocol) written from what we know, with the session proxy and its limits stated plainly. Sections 5 to 7 (results, ablations, discussion) are templates with `TODO` markers, plus team contributions, acknowledgments (including AI use) and references. Figure 1 (`figures/class_counts.png`, class sizes at 7, 18 and 31 classes on a log scale) is embedded; its plotting code should move into the notebook. The report's core table uses the layout from Section 4 plus the matched-classes column from the decision above, and compares the 7-class result with the paper's 76.1 (headers only), not 81.9.
- **Lit review sources (Step 5.1), 2026-12-05:** the paragraph in `report/lit_review.md` cites Holland et al. (nPrint, CCS '21), Draper-Gil et al. (ICISSP '16), Barut et al. (netML, arXiv 2004.13006), Arp et al. (USENIX Security '22) and Zhao et al. (SIGCOMM '25). Two further preprints on ISCXVPN2016 and label provenance came up in the search and were left out because their authors and review status were not confirmed. Note that Zhao et al.'s warning is about splitting by packet instead of by flow, while the nPrint split is already by sample, so we cite them for the leakage principle and the baseline advice, not as a criticism of the nPrint split itself.

## 10. Open questions

**Resolved:**
- Features are not precomputed: the data is raw pcapML packets, so we extract the nPrint bits ourselves (20 seconds for the full set).
- The 7, 18 and 31-class labels are the three parts of one `easy_medium_hard` string (rules in Section 1b, documented on the benchmark page).
- The Drive file ID matches the benchmark page's link, so we have the intended file.
- Session definition and packets per sample: see Section 9 (burst proxy; 10 packets).

**Open:**
- **Verify the cited papers (Draper-Gil, netML, Arp et al., Zhao et al.)** by opening them and checking the claims in `report/lit_review.md`; fix or drop any citation that does not hold up. Delete the "how much was read" section from that file before submitting.
- **Fill in the report's results sections** (5 to 7) from `results/results.csv` once models have run, and have each member confirm their line in Team contributions and Acknowledgments.
- **Report entry point:** replace the placeholder reproduction command in `report/report.md` once `notebook.ipynb` exists, and test it on a machine of someone who did not write the code.
- Dataset license and terms (UNB ISCX VPN-nonVPN) are still to be read; the benchmark page says "Disallowed Features: None", so dropping IPs and ports is our choice, not a benchmark rule.
- Which other teams use this dataset? Share the loader and split.
- Does the compute budget allow AutoGluon on 31 classes? Decide after the 7-class timing.
