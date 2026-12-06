# How much of nPrint's accuracy survives a stricter split? Application identification on netML Non-VPN

Chengyue Zhang, Diya Kannan, Anusha Pandey. ML Systems, final project.

> **Draft status.** Sections 1 to 4 are written from what we know now. Sections 5 to 7 are templates: every `TODO` must be replaced with numbers produced by the notebook, and every claim in the draft that depends on results is marked. Delete this box and the HTML comments before submitting.

## 1. Problem and why it matters

Network operators need to know which application produced a traffic flow, for quality of service, security monitoring and policy enforcement. The task gets harder as encryption and VPNs hide payloads, and it has traditionally relied on hand-engineered features and hand-tuned models, which are expensive and rarely transfer to new settings. nPrint (Holland et al., CCS 2021) proposes a single fixed-size, bit-level packet representation that generic machine learning tools can use directly, and reports strong results on application identification with AutoML.

We reproduce those results on one benchmark, netML Non-VPN, at three label granularities (7, 18 and 31 classes), and then ask a question the original evaluation does not answer: **how much of the published balanced accuracy comes from train/test leakage?** The published numbers use a random 75/25 split of samples. If samples from the same capture session appear on both sides, a model can score well by recognizing the session instead of the application. We compare the random split with a stricter split that keeps whole groups of samples captured close together in time on one side. A large gap would be a finding about the benchmark. A small gap would be reassuring, and equally worth reporting.

## 2. Related work

Application identification from encrypted traffic has usually been built on hand-engineered features. Draper-Gil et al. [2] released the ISCX VPN-nonVPN captures together with time-related flow features and showed, with C4.5 and k-NN, that these features can detect VPN traffic and sort encrypted traffic into categories such as browsing and streaming. nPrint [1] takes the opposite approach: a fixed-size, bit-aligned representation of packet headers that a generic AutoML system (AutoGluon) can use without feature engineering. Across eight case studies the authors report that nPrintML outperforms the best hand-tuned models on the netML leaderboard in every task but one [1]. Our benchmark, netML Non-VPN, is their packet-level recreation of a subset of the ISCX data, which the netML challenge [3] had released only as flow features, and their numbers come from a 75/25 random split of samples. The security-ML literature warns about exactly this kind of evaluation. Arp et al. [4] catalogue pitfalls found in 30 papers from top security venues, among them sampling bias, data snooping and spurious correlations, and their example of the last is a detector that learns a specific IP range instead of the behavior it is meant to detect. Zhao et al. [5] make a related point for encrypted traffic classification: splitting by packet rather than by flow lets packets of the same flow appear in both training and test sets, and complex models should be compared against simple baselines. We build on these two points. We reproduce nPrint's random split, then hold out whole groups of samples captured close together in time, and we drop IP addresses and ports, to measure how much of the published balanced accuracy survives a stricter evaluation.

<!-- Source of truth and verification notes: report/lit_review.md. Check refs 2 to 5 against the papers before submitting. -->

## 3. Data and features

### 3.1 The dataset

We use the pcapML version of netML Non-VPN from the nPrint benchmarks page (`traffic.pcapng.gz`, 57 MB). It is derived from the ISCX VPN-nonVPN 2016 captures; the netML challenge released only flow-level features, so the nPrint authors recreated the raw packets with the netML authors' help. Their counts match the original "in the vast majority of cases", and their train/test split is not the original challenge's, so a comparison with the netML leaderboard is approximate.

The file contains 158,355 samples and 529,019 packets. A *sample* is one traffic flow, stored as the packets that share a `sampleID` in a pcapng comment. Samples are small: the median has 2 packets, 82% have 2 or fewer, and 2.8% have 10 or more. 97% of samples are UDP and 3% are TCP. Timestamps span 12 days between 2015-03-30 and 2015-06-05.

Each packet carries a comment `sampleID,easylabel_mediumlabel_hardlabel`, for example `p2p_torrent_torrent`. The three parts give the 7-class (easy), 18-class (medium) and 31-class (hard) label.

| Granularity | Classes | Samples per class (smallest to largest) |
|---|---|---|
| 7 (easy: audio, chat, email, file transfer, P2P, tor, video) | 7 | 109 to 113,150 |
| 18 (medium: by application, e.g. aim, facebook, skype, youtube) | 18 | 5 to 55,618 |
| 31 (hard: application and subtype, e.g. skype-audio) | 31 | 5 to 45,588 |

The classes are heavily imbalanced, which is why the benchmark scores balanced accuracy. The 18-class labels are applications and cut across the 7-class categories (facebook appears under chat, audio, video and tor), so the 18-class labels do not nest inside the 7-class ones. That is how the benchmark defines them.

![Class sizes at 7, 18 and 31 classes (log scale)](../figures/class_counts.png)

*Figure 1. Samples per class at each granularity, on a log scale. The largest classes have tens of thousands of samples and the smallest have 5 or 6 (tor-google, tor-facebook, tor-twitter), so a model can score high plain accuracy while ignoring most classes. Generated by `figures/class_counts.png`; the plotting code should move into the notebook.*

### 3.2 nPrint features

We implemented the nPrint bit layout ourselves (`src/features.py`) instead of using the official `nprint` tool, following the paper's configuration for this dataset: IPv4, TCP and UDP headers, the first 10 packets of each sample. Each packet becomes 1,024 values: 480 bits of IPv4 header, 480 of TCP, 64 of UDP, where a bit is 0 or 1 if the header is present and -1 if it is absent. Samples with fewer than 10 packets are padded with -1. The full matrix has 158,355 rows and 10,240 columns (1.6 GB as int8). We use no payload bytes. This matches the paper's setting for 18 and 31 classes. For 7 classes the paper reports 81.9 with 10 payload bytes per packet and 76.1 without, so our 7-class comparison is against 76.1 unless we rerun with payload.

We checked the implementation on the real file: every first packet has a valid IPv4 header, the TCP and UDP headers appear in the expected proportions, and padding matches each sample's packet count. It is still our own implementation, so small differences from the official tool are possible.

### 3.3 IP addresses and ports

Our default drops all IP address and port bits (1,280 of the 10,240 columns), because they identify the server rather than the application. The nPrint paper removes IP addresses only and keeps ports. So our default is stricter than the published setup, and we run an ablation with ports kept to match it (Section 6.2). The benchmark lists no disallowed features, so this is our choice, not a rule of the benchmark.

## 4. Evaluation protocol

### 4.1 Metrics

Balanced accuracy is our primary metric, as on the benchmark, with macro-F1 alongside it. We also report per-class recall and confusion matrices for the headline cases. Plain accuracy is not comparable on data this imbalanced. The published numbers (81.9, 66.2 and 60.9) are nPrintML's own balanced accuracy; the comparison column in the nPrint paper (67.3, 42.1, 34.9) is the netML leaderboard's balanced F1, which is a different metric.

### 4.2 Random split

A stratified 75/25 split of samples, stratified on the 31-class label so that every class appears on both sides. The same train and test samples are used at all three granularities. This reproduces the published setup.

### 4.3 Session-style split

**The dataset has no session or capture identifier.** The metadata is the label and nothing else, and a flow's 5-tuple is not a session because each sample is already one flow. We therefore built a proxy from the timestamps: samples of one 31-class label are sorted by start time and a new *burst* begins after a gap of more than 10 minutes. A burst approximates one capture file or recording session. It is inferred, not supplied, and one burst may still contain several true sessions, so **the session-split result is a lower bound on leakage**.

Whole bursts go to the test set. For each 31-class label with two or more bursts, we send to test the set of bursts whose sample count is closest to 25% of that label, always keeping at least one burst for training. A label with a single burst cannot appear on both sides and goes entirely to training; we list those classes rather than dropping them silently. As in the random split, the assignment is made once on the 31-class label and reused at 7 and 18 classes, so a test sample always comes from an application and subtype that also appears in training, only from a different burst. A check runs every time a split is loaded and fails if any sample or burst appears on both sides.

The proxy has real costs, which we report next to every session-split number:

- Most classes come from very few bursts: 28 of 31 classes have 3 or fewer, and 19 occur on a single day.
- The session test set is small and uneven. It holds 3.4% of samples (5,397), not 25%, and it can score only 5 of 7, 11 of 18 and 16 of 31 classes. Audio is 72% of the test samples (3,875 of 5,397), and the 7-class categories P2P and tor have a single burst each, so they cannot be scored at all.
- To compare like with like, we also score the random split on only the classes the session split can evaluate, and we report the random split on all classes as the number comparable to the leaderboard.

### 4.4 Models

Every model is trained on a split's training indices and scored once on its test indices, with seed 0 throughout.

- **Majority class.** Always predicts the most frequent training label. Its balanced accuracy is 1/k for k scored classes, which is the floor every other number should be read against.
- **Random forest** (scikit-learn): 200 trees, `class_weight="balanced"`, otherwise default settings (unlimited depth, square-root feature sampling). It is the model that runs everywhere.
- **AutoGluon** 1.6.3 (`TabularPredictor`): `medium_quality` preset, `eval_metric="balanced_accuracy"`, a 20-minute time limit for every run (7 classes first, then 18 and 31 with the same limit). AutoGluon needs a validation set, so it holds out a stratified random 25% of the training rows. On the session split this puts rows from the same burst in both its fit and validation parts, which makes its model selection somewhat optimistic; the test set is not touched. We rejected a whole-burst validation hold-out because it left only 128 samples from 2 of 7 classes. Every run finished within the limit, and the best model was always the weighted ensemble. Some random-forest and extra-trees members were skipped for lack of memory (listed in `results/autogluon/leaderboard_p4_*.csv`).
- **1-nearest neighbour** on Hamming distance (the number of bit positions where two samples differ). It has no parameters to tune, and it answers a direct question: does each test sample have a very similar training sample with the same label?

**Packets per model.** The full matrix (10 packets, 8,960 columns after dropping IPs and ports) did not fit in memory for the random forest and AutoGluon on the laptop that ran Phase 3; it pushed the machine into swap. The headline models therefore use the first 4 packets (3,584 columns) and every training row; 82% of samples have 2 packets or fewer, so 4 packets keeps all packets of most samples. We later reran the random forest with all 10 packets on a larger machine (Section 6.3).

## 5. Results

> Everything in this section is a template. Replace each `TODO` with notebook output.

### 5.1 Headline: random versus session split

| Granularity | Model | Random split, all classes (BA / macro-F1) | Random split, evaluable classes (BA / macro-F1) | Session split (BA / macro-F1) | Gap (evaluable random minus session) | Published BA |
|---|---|---|---|---|---|---|
| 7 | Majority baseline | TODO | TODO | TODO | TODO | 76.1 (headers only) |
| 7 | Random forest | TODO | TODO | TODO | TODO | |
| 7 | AutoGluon | TODO | TODO | TODO | TODO | |
| 18 | Majority baseline | TODO | TODO | TODO | TODO | 66.2 |
| 18 | Random forest | TODO | TODO | TODO | TODO | |
| 18 | AutoGluon | TODO | TODO | TODO | TODO | |
| 31 | Majority baseline | TODO | TODO | TODO | TODO | 60.9 |
| 31 | Random forest | TODO | TODO | TODO | TODO | |
| 31 | AutoGluon | TODO | TODO | TODO | TODO | |

<!-- TODO figure: grouped bar chart, x = granularity, bars = random vs session, one panel per model. Save to figures/gap.png. Owner: Diya. -->

TODO: two to three sentences. How close is our random-split result to the published number? How large is the gap, is it consistent across models, and for which classes is it largest? Report a small gap plainly if that is what we find, and state the test size and per-class support next to the session numbers.

### 5.2 Per-class behavior

TODO: per-class recall under both splits and a confusion matrix for the worst-affected classes (`figures/confusion_*.png`). Say which classes lose the most and why that is plausible given how few bursts they have.

## 6. Ablations and analysis

### 6.1 Which bits matter

TODO: random-forest feature importances aggregated by header field and by packet position (`figures/importance.png`). Does the model lean on a few fields or on the whole representation? This addresses our learning objective: does the model or the nPrint representation drive accuracy?

### 6.2 Keeping ports and IP addresses

We reran the random forest (4 packets, full training set, both splits) with ports kept, which is the paper's setup, and with IP addresses and ports both kept.

*Table 3. Random forest, balanced accuracy (%) at 7 / 18 / 31 classes. Source: `results/analysis/ablation.csv`.*

| Features | Random split, all classes | Random split, matched classes | Session split |
|---|---|---|---|
| IPs and ports dropped (our default) | 50.3 / 54.1 / 50.1 | 56.6 / 66.2 / 60.5 | 28.4 / 43.5 / 12.7 |
| Ports kept (the paper's setup) | 62.5 / 60.9 / 58.2 | 68.6 / 73.3 / 69.5 | 33.9 / 44.6 / 16.6 |
| IPs and ports kept | 75.4 / 67.7 / 63.9 | 85.3 / 82.6 / 77.9 | 35.6 / 43.6 / 17.0 |

On the random split, ports add 7 to 12 points and IP addresses add another 6 to 13. On the session split, ports add 1 to 6 points and IP addresses add essentially nothing (−1.0 to +1.7). In other words, addresses and ports are worth a lot when the test samples come from the same captures as the training samples, and little when they come from a different capture of the same application. That is what one expects if the model is recognizing servers and hosts rather than applications. It supports the choice to drop these fields, and it means that the paper's setup (ports kept) adds some of this leak to the published random-split numbers. These are single runs; the intervals in Table 2 are 1 to 3 points wide on either side, so differences of a point or two here are within noise.

### 6.3 Packets per sample

The paper uses the first 10 packets of each sample; our headline models use 4 (Section 4.4). On the larger machine we reran the random forest with all 10 packets (IPs and ports dropped). On the random split it gains 15, 7 and 8 points at 7, 18 and 31 classes (65.2 / 61.4 / 58.3 over all classes). On the session split it gains much less: +5.6, −0.6 and +3.0 points (34.0 / 42.9 / 15.7). The matched gap stays large (34.4, 30.3 and 53.8 points). So 4 packets cost the random forest a good part of its random-split score, but the headline finding does not depend on the packet count. We did not rerun AutoGluon with 10 packets.

## 7. Discussion and limitations

TODO: what the results say about the benchmark. Limitations we already know about, to be kept or updated:

- The session split rests on a timestamp-based proxy, not a real session identifier, and gives a lower bound on leakage.
- The session test set is small, covers only some classes and is dominated by audio, so its scores are noisy. One seed, no confidence intervals. <!-- TODO: add intervals if time allows. -->
- Our nPrint implementation is not the official tool, and the netML Non-VPN data is a recreation of the original challenge, so exact agreement with published numbers is not guaranteed.
- AutoGluon runs at 18 and 31 classes were time-boxed. <!-- TODO: state what finished. -->
- We ran one dataset. The ISCX captures come from a controlled lab setup, so results may not carry to other networks.

## 8. Reproducing this report

From a fresh clone:

```bash
pip install -r requirements.txt
python -m src.download_data
python -m src.build_features data/raw/traffic.pcapng.gz     # about 20 s, writes 1.6 GB
python -m src.splits
jupyter nbconvert --execute --to notebook notebook.ipynb    # TODO: confirm the entry point
```

<!-- TODO: replace with the final one-click instruction once notebook.ipynb exists; test on a machine of someone who did not write the code. -->

Raw data and features are not stored in git; `data/README.md` explains where they come from and how they are built.

## 9. Team contributions

<!-- TODO: each member confirms and edits their own line. -->

- **Chengyue Zhang:** data and features. Dataset download and inspection, the nPrint bit-level feature extraction, the shared loader, the IP/port handling, feature analysis. TODO: add the majority baseline and anything else you did.
- **Diya Kannan:** splits, metrics, results and charts. The random and session splits and their leakage check, the metrics helper, the results table and gap plots. TODO: confirm.
- **Anusha Pandey:** labels and main models. Label checks, random forest, AutoGluon. TODO: confirm.
- **Shared:** README, report, code review, final run-all test.

## 10. Acknowledgments

<!-- TODO: keep this in sync with ACKNOWLEDGMENTS.md and add anything missing. -->

- **Data and code we built on:** the pcapML version of netML Non-VPN from the nPrint benchmarks page; the ISCX VPN-nonVPN dataset (University of New Brunswick); the netML challenge. TODO: confirm the dataset terms.
- **Papers:** see the references below. TODO: list any further sources actually read.
- **Collaborators and other teams:** TODO (other teams using this dataset, the instructor's feedback on the proposal, office hours).
- **AI tools:** Claude (Anthropic) was used to scaffold the repository, write and test the data pipeline (pcapML reader, nPrint feature extraction, loader, tests), draft the related-work paragraph and this report outline, and summarize the nPrint paper. Its output was run and checked by the team. TODO: add what Diya and Anusha used, and say which parts of the code each author can explain.

## References

1. J. Holland, P. Schmitt, N. Feamster, P. Mittal. "New Directions in Automated Traffic Analysis." ACM CCS 2021. https://doi.org/10.1145/3460120.3484758 (arXiv:2008.02695)
2. G. Draper-Gil, A. H. Lashkari, M. S. I. Mamun, A. A. Ghorbani. "Characterization of Encrypted and VPN Traffic using Time-related Features." ICISSP 2016, pp. 407-414. https://doi.org/10.5220/0005740704070414
3. O. Barut, Y. Luo, T. Zhang, W. Li, P. Li. "NetML: A Challenge for Network Traffic Analytics." arXiv:2004.13006, 2020.
4. D. Arp et al. "Dos and Don'ts of Machine Learning in Computer Security." USENIX Security Symposium 2022, pp. 3971-3988. https://www.usenix.org/conference/usenixsecurity22/presentation/arp
5. Y. Zhao, G. Dettori, M. Boffa, L. Vassio, M. Mellia. "The Sweet Danger of Sugar: Debunking Representation Learning for Encrypted Traffic Classification." ACM SIGCOMM 2025. https://doi.org/10.1145/3718958.3750498 (arXiv:2507.16438)
