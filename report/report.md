# How much of nPrint's accuracy survives a stricter split? Application identification on netML Non-VPN

Chengyue Zhang, Diya Kannan, Anusha Pandey. ML Systems, final project.

## 1. Problem and why it matters

Network operators need to know which application produced a traffic flow, for quality of service, security monitoring and policy enforcement. The task gets harder as encryption and VPNs hide payloads, and it has traditionally relied on hand-engineered features and hand-tuned models, which are expensive and rarely transfer to new settings. nPrint (Holland et al., CCS 2021) proposes a single fixed-size, bit-level packet representation that generic machine learning tools can use directly, and reports strong results on application identification with AutoML.

We reproduce those results on one benchmark, netML Non-VPN, at three label granularities (7, 18 and 31 classes), and then ask a question the original evaluation does not answer: **how much of the published balanced accuracy comes from train/test leakage?** The published numbers use a random 75/25 split of samples. If samples from the same capture session appear on both sides, a model can score well by recognizing the session instead of the application. We compare the random split with a stricter split that keeps whole groups of samples captured close together in time on one side. A large gap would be a finding about the benchmark. A small gap would be reassuring, and equally worth reporting.

## 2. Related work

People have identified applications in encrypted traffic with hand-built features for years. Draper-Gil et al. [2] released the ISCX VPN-nonVPN captures together with timing features for each flow and showed, with C4.5 and k-NN, that those features can spot VPN traffic and sort encrypted traffic into categories like browsing and streaming. nPrint [1] goes the other way: instead of designing features, it turns every packet header into a fixed-length row of bits and lets an AutoML system (AutoGluon) work out the rest. Across eight case studies the authors report that nPrintML beats the best hand-tuned models on the netML leaderboard in every task but one. Our benchmark, netML Non-VPN, is their packet-level recreation of a subset of the ISCX data, which the netML challenge [3] had released only as flow features.

Those results come from a random 75/25 split of samples, and the security-ML literature warns about evaluations like that. Arp et al. [4] reviewed 30 papers from top security venues and found common pitfalls, among them sampling bias, data snooping and spurious correlations. Their example of the last is a detector that learns a particular IP range instead of the behavior it was meant to detect. Zhao et al. [5] make a similar point for encrypted traffic: when packets of one flow end up in both training and test sets, models can exploit hidden identifiers such as TCP sequence and acknowledgment numbers, and fancy models should be compared against simple baselines. We take both lessons seriously. We reproduce nPrint's random split, then hold out whole groups of samples captured close together in time, and we drop IP addresses and ports, to see how much of the published accuracy survives.

## 3. Data and features

### 3.1 The dataset

We use the pcapML version of netML Non-VPN from the nPrint benchmarks page (`traffic.pcapng.gz`, 57 MB). The netML challenge released only flow-level features, so the nPrint authors recreated the raw packets with the netML authors' help. Their counts match the original in the vast majority of cases, but their train/test split is not the original challenge's, so comparisons with the netML leaderboard are only approximate.

The file holds 158,355 samples. A *sample* is one traffic flow: the packets that share a `sampleID`. Most are tiny. The median sample has 2 packets, only 2.8% have 10 or more, and 97% are UDP. The captures come from 12 days between March and June 2015.

Each packet carries a label of the form `easy_medium_hard`, for example `p2p_torrent_torrent`, which gives the 7-, 18- and 31-class labels.

| Granularity | Classes | Samples per class (smallest to largest) |
|---|---|---|
| 7 (easy: audio, chat, email, file transfer, P2P, tor, video) | 7 | 109 to 113,150 |
| 18 (medium: by application, e.g. aim, facebook, skype, youtube) | 18 | 5 to 55,618 |
| 31 (hard: application and subtype, e.g. skype-audio) | 31 | 5 to 45,588 |

The classes are very unbalanced (the smallest has 5 samples, the largest over 113,000), which is why the benchmark scores balanced accuracy. The 18 classes are applications and cut across the 7 categories (facebook appears under chat, audio, video and tor), so they do not nest inside each other. That is how the benchmark defines them.

![Class sizes at 7, 18 and 31 classes (log scale)](../figures/class_counts.png)

*Figure 1. Samples per class at each granularity (log scale). The largest classes have tens of thousands of samples and the smallest have 5 or 6, so a model can look good on plain accuracy while ignoring most classes.*

### 3.2 nPrint features

We wrote our own version of the nPrint bit layout (`src/features.py`) rather than using the official `nprint` tool, and followed the paper's configuration for this dataset: IPv4, TCP and UDP headers, no payload. Each packet becomes 1,024 values (480 bits of IPv4 header, 480 of TCP, 64 of UDP), where a bit is 0 or 1 if the header is present and -1 if it is not. A sample is its first 10 packets laid end to end, padded with -1 when it has fewer, which gives a 158,355 by 10,240 matrix (1.6 GB as int8). The models in Section 5 use only the first 4 packets, for memory reasons explained in Appendix A.

This matches the paper's setting for 18 and 31 classes. For 7 classes the paper reports 81.9 with 10 payload bytes per packet and 76.1 without, so we compare our 7-class results with 76.1.

We checked the encoder on the real file: every first packet has a valid IPv4 header, the TCP and UDP shares match (97% UDP, 3% TCP), and the padding lines up with each sample's packet count. It is still our own implementation, so small differences from the official tool are possible.

### 3.3 IP addresses and ports

Our default drops all IP address and port bits (1,280 of the 10,240 columns), because they identify the server rather than the application. The nPrint paper removes IP addresses only and keeps ports, so our setup is a little stricter than the published one; Section 6.4 shows that keeping ports changes nothing. The benchmark lists no disallowed features, so this is our choice, not a rule.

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

We trained four models. Each is fit on a split's training rows and scored once on its test rows, with seed 0 throughout.

- **Majority class** always predicts the most common training label. Its balanced accuracy is 1/k for k scored classes, the floor every other number should be read against.
- **Random forest** (scikit-learn): 200 trees with balanced class weights and otherwise default settings. It is the model that runs everywhere.
- **AutoGluon** (version 1.6.3), the AutoML tool the paper uses, with a 20-minute limit per run and the same limit at every granularity. The paper used a stronger preset with no time limit, so ours is a scaled-down version of theirs.
- **1-nearest neighbour** on Hamming distance (the number of bit positions where two samples differ). It has nothing to tune, and it asks a direct question: does each test sample have a near-copy in the training set with the same label?

All models use the IP- and port-free features and the first 4 packets of each sample. Two practical details affect how far to trust the numbers: AutoGluon's validation set is somewhat optimistic on the session split, and the random forest gave different results on our two machines. Appendix A explains both, and every random-forest and 1-NN number in this report comes from the second machine.

## 5. Results

### 5.1 Headline: random versus session split

*Table 2. Balanced accuracy (%) at 7, 18 and 31 classes. "Matched" scores the random split only on the classes the session split can score (5 of 7, 11 of 18, 16 of 31), and gap = matched minus session. "Paper" is the headers-only number from the nPrint paper. All models drop IPs and ports and use the first 4 packets. Intervals and macro-F1 are in Appendix B; source: `results/analysis/core_table.csv`.*

| Classes | Model | Random, all classes | Random, matched classes | Session | Gap | Paper |
|---|---|---|---|---|---|---|
| 7 | Majority class | 14.3 | 20.0 | 20.0 | 0.0 | 76.1 |
| 7 | 1-nearest neighbour | 67.4 | 68.7 | 33.6 | 35.1 |  |
| 7 | Random forest | 63.7 | 70.0 | 34.5 | 35.5 |  |
| 7 | AutoGluon | 71.6 | 79.9 | 27.6 | 52.3 |  |
| 18 | Majority class | 5.6 | 9.1 | 9.1 | 0.0 | 66.2 |
| 18 | 1-nearest neighbour | 60.9 | 70.7 | 44.4 | 26.3 |  |
| 18 | Random forest | 61.8 | 74.9 | 43.6 | 31.3 |  |
| 18 | AutoGluon | 64.0 | 76.2 | 39.3 | 36.9 |  |
| 31 | Majority class | 3.2 | 6.2 | 6.2 | 0.0 | 60.9 |
| 31 | 1-nearest neighbour | 56.3 | 64.1 | 16.1 | 48.1 |  |
| 31 | Random forest | 58.1 | 69.4 | 15.4 | 54.0 |  |
| 31 | AutoGluon | 56.2 | 70.2 | 18.0 | 52.2 |  |

![Random vs session split](../figures/gap.png)

*Figure 2. Balanced accuracy on the random split (all classes and matched classes) and on the session split, one panel per model, with bootstrap 95% intervals. The black line is the paper's headers-only number.*

**On the random split we land close to the paper.** AutoGluon scores 71.6 / 64.0 / 56.2 at 7 / 18 / 31 classes against the paper's 76.1 / 66.2 / 60.9, even though we also drop ports, use 4 packets instead of 10 and give AutoGluon 20 minutes instead of no limit.

**On the session split, everything falls apart.** On the same classes, balanced accuracy drops by 26 to 54 points for every model, and no gap interval comes near zero. At 31 classes the session scores (15 to 18%) are only about 10 points above the majority baseline.

Two more things stand out. First, AutoGluon's edge on the random split (79.9 vs 70.0 on matched classes at 7 classes) disappears on the session split, where it scores lowest at 7 and 18 classes; a stronger model mostly learns the sessions better. Second, a plain 1-nearest-neighbour lookup is about as good as the random forest on the random split (67.4 vs 63.7 at 7 classes, 60.9 vs 61.8 at 18, 56.3 vs 58.1 at 31), which suggests the random split mostly rewards finding a near-copy of the test sample in training (Section 6.1). The session test set is small (5,397 samples, 72% audio), so individual session scores are noisy, but a gap this size is not.

### 5.2 Per-class behavior

![Per-class recall](../figures/per_class_gap.png)

*Figure 3. AutoGluon's recall per class on the two splits, for the classes the session split can score, sorted by the drop.*

![Confusion matrices](../figures/confusion_autogluon_p4_18.png)

*Figure 4. AutoGluon at 18 classes: share of each true class (rows, with test support) predicted as each label, on the random split (left) and the session split (right).*

The drop is uneven. At 18 classes, voipbuster, email, icq and aim fall from about 75 to 85% recall on the random split to almost 0 on the session split, while hangouts, gmail and sftp barely change. On the session split aim and icq are mostly predicted as hangouts or skype, and voipbuster as ftps (50%) or torrent (30%), two classes the model knows only from training. These are classes with one or two bursts on each side: a model that has seen a single session of an application has learned that session. The classes that survive are large ones recorded over several bursts.

## 6. Analysis: why the random split scores so well

### 6.1 Test samples have near-copies in the training set

If the random split leaks, a test sample should usually have a very similar training sample from the same session. Exact copies are rare: under 1% of test rows have an identical feature vector in train on either split (0.1% random, 0.6% session), because some fields differ in every packet. So we measured distance instead: for every test row, the number of differing bits to its nearest training row (the same computation as the 1-NN model, 31-class labels).

![Nearest-neighbour distance](../figures/nn_distance.png)

*Figure 5. Cumulative share of test samples by Hamming distance to the nearest training sample (first 4 packets, IPs and ports dropped).*

On the random split, the median test sample differs from its nearest training sample in 16 bits, 15% are within 10 bits, and the nearest neighbour has the same 31-class label 57% of the time. On the session split, the median distance is 35 bits, 1.5% are within 10 bits, and the nearest neighbour has the same label only 8% of the time. Random-split test samples sit right next to training samples of their own class; session-split test samples do not.

### 6.2 Which bits the random forest uses

![Feature importance](../figures/importance.png)

*Figure 6. Random forest (4 packets, random split): impurity-based importance summed over the bits of each header field (left, top 15) and of each packet (right). Source: `results/importance/`.*

The paper shows similar importance maps (its Figures 4, 5 and 8), and in its examples the highlighted fields have a clear meaning: IP TTL and TCP window size for OS detection, header lengths for DTLS. Ours look different. The three fields the forest leans on most are the IP checksum (19 to 22% of total importance across the three granularities), the IP ID (18 to 21%) and the UDP checksum (14 to 18%), and together they carry more than half of it. None of them describes an application. The IP ID is usually a per-host counter, so it encodes when and from which host a packet was sent. The IP checksum is computed over the header including the source and destination addresses, and the UDP checksum over a pseudo-header with the addresses and ports, so both partly carry the very fields we dropped. Add the TCP sequence, acknowledgment and checksum fields and these "identifier" fields hold 59 to 64% of the forest's importance. Lengths and TTL come next, and the first two packets carry 80 to 87% of the importance, which fits samples having 2 packets at the median. Zhao et al. [5] describe the same kind of shortcut. (Impurity importance shows where the trees split, not causal effects.)

### 6.3 Removing the identifier fields closes most of the gap

To test whether those fields carry the leak, we reran the random forest without them (IP ID, IP checksum, TCP sequence, acknowledgment and checksum, UDP checksum; logged as `rf_noid_p4`).

![With and without identifier fields](../figures/id_fields.png)

*Figure 7. The random forest with (left) and without (right) the identifier fields, same layout as Figure 2. Source: `results/analysis/id_fields.csv`.*

Without the identifier fields, the random-split score falls by 10 to 16 points over all classes and by 22 to 34 points on matched classes (to 48.5 / 46.4 / 35.6), while the session score stays the same at 7 classes (34.1) and rises at 18 and 31 classes (51.6 and 27.3, up 8 and 12 points). The gap shrinks from 35.5 / 31.3 / 54.0 points to 14.4 [12.6, 16.2] / −5.2 [−8.1, −2.2] / 8.3 [5.2, 11.5]. In other words, most of the random-split advantage comes from fields that fingerprint the capture session, and removing them makes the model generalize *better* to unseen sessions at 18 and 31 classes. The remaining random-split score (around 50% at 7 classes) is a more honest estimate of what the header bits say about the application on this data.

### 6.4 Keeping ports and IP addresses

*Table 3. Random forest variants, balanced accuracy (%) at 7 / 18 / 31 classes, 4 packets unless stated. Source: `results/analysis/ablation.csv`.*

| Features | Random, all classes | Random, matched classes | Session |
|---|---|---|---|
| IPs and ports dropped (our default) | 63.7 / 61.8 / 58.1 | 70.0 / 74.9 / 69.4 | 34.5 / 43.6 / 15.4 |
| Ports kept (the paper's setup) | 62.5 / 60.9 / 58.2 | 68.6 / 73.3 / 69.5 | 33.9 / 44.6 / 16.6 |
| IPs and ports kept | 75.4 / 67.7 / 63.9 | 85.3 / 82.6 / 77.9 | 35.6 / 43.6 / 17.0 |
| Identifier fields also dropped | 53.9 / 48.7 / 42.4 | 48.5 / 46.4 / 35.6 | 34.1 / 51.6 / 27.3 |
| IPs and ports dropped, 10 packets | 65.2 / 61.4 / 58.3 | 68.4 / 73.2 / 69.5 | 34.0 / 42.9 / 15.7 |

Keeping ports, as the paper does, changes nothing (−1.6 to +1.2 points on either split). Keeping IP addresses as well adds 6 to 12 points on the random split (8 to 15 on matched classes) but only 0 to 2 on the session split. IP addresses are worth a lot when the test samples come from the same captures as the training samples and almost nothing otherwise: the model uses them to recognize hosts, not applications. This supports dropping them, as the instructor recommended and as the paper did. These are single runs; the intervals in Table A1 (Appendix B) are 1 to 3 points wide on either side, so differences of a point or two are within noise.

### 6.5 Packets per sample

The paper uses the first 10 packets of each sample and our models use 4. With all 10 packets the random forest changes by −1.7 to +1.5 points on every split and granularity (last row of Table 3), so the 4-packet choice costs nothing on this data, where most samples have 2 packets. We did not rerun AutoGluon with 10 packets.

## 7. Discussion and limitations

**Is the benchmark inflated?** Yes, substantially. On the paper's random split we get close to the published balanced accuracy even without IP addresses and ports. When whole capture sessions are held out, balanced accuracy on the same classes drops by 26 to 54 points for every model at every granularity, a stronger model stops helping, and a nearest-neighbour lookup does about as well as a random forest. The random split's test samples sit a few bits away from same-class training samples, and the bits the model relies on most are per-packet identifiers (IP ID and checksums) that fingerprint the capture session. Removing those fields closes most of the gap. So most of what the random split measures is how well a model recognizes samples from sessions it has already seen.

This is a finding about the evaluation, not a failure of nPrint. The representation did what the paper says it does: generic models found the informative bits without feature engineering. On this dataset the most informative bits happen to identify sessions, and a random split rewards that. It also shows a practical side of nPrint's "complete" representation: because every header bit is included, fields that are harmless to a human analyst (a checksum) can leak information that was deliberately removed elsewhere (the addresses). We would recommend that benchmarks built on nPrint use a session- or capture-level split and drop the identifier fields as well as IP addresses.

**Limitations.**

- **The session split is a proxy.** The dataset has no session ID, so we inferred bursts from timestamps. A burst can contain several real sessions, so if anything the leakage is underestimated. The gap also mixes leakage with a shift in capture time, which this data cannot separate.
- **The session test set is small and lopsided:** 3.4% of samples, 5 / 11 / 16 of the 7 / 18 / 31 classes, 72% audio. Classes with a single burst (including P2P and tor at 7 classes) could not be tested.
- **One seed, one run per setting.** The bootstrap intervals cover test-set sampling only.
- **Two machines.** The random forest gave different results on the two machines we used, for reasons we could not pin down (Section 4.4). All random-forest and 1-NN comparisons come from one machine, but AutoGluon ran on the other.
- **Not an exact replica of the paper:** our own nPrint encoder, no payload bytes, 4 packets, ports dropped, AutoGluon with a different preset, metric and time limit. The paper's dataset is itself a recreation of the netML data with its own split.
- **One dataset,** recorded in a controlled lab setting; the results may not carry over to other networks.
- **The identifier-field experiment** is one random-forest run. We did not repeat it with AutoGluon or the 1-NN model.

## 8. Reproducing this report

From a fresh clone, with Python 3.12 (the pinned packages do not install on 3.10) and about 8 GB of RAM:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.download_data
python -m src.build_features data/raw/traffic.pcapng.gz     # about 20 s, writes 1.6 GB
python -m src.splits
jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=-1 notebook.ipynb   # or open it and Restart & Run All
```

The notebook downloads the data and builds the features itself if they are missing, so the middle three commands are optional. By default it retrains the majority baseline and the random forest and loads saved results for AutoGluon, the 1-NN model and the ablations (set `RUN_EXPENSIVE = True` at the top to retrain everything, about 2.5 hours). We checked this on a fresh clone on a machine that had not run the notebook before: it finished without errors, and the random-forest scores were within 0.8 points of the tables in Section 5.

Raw data and features are not stored in git; `data/README.md` explains where they come from and how they are built.

## 9. Team contributions

<!-- Drafted from the git history (who committed what) and the project plan. Each member: check your own line, fix anything wrong or missing (commits show who pushed, not always who wrote), then delete this comment. -->

Our roles shifted a little from the plan in the proposal as work moved between us, so this lists what each of us actually did.

- **Chengyue Zhang (data and features, related work).** Downloaded and inspected the dataset and built everything that turns it into model input: the pcapML reader, the nPrint bit-level encoder, the shared loader with its IP and port handling, the capture-burst grouping, the dataset inspection script and the unit tests for them. Found that the dataset has no session identifier, which shaped the session split. Wrote the related-work paragraph, the first outline of this report and the class-size figure.
- **Diya Kannan (setup, splits and baselines, AutoGluon).** Set up the repository (layout, configuration, requirements, README), brought the random and session splits to their final form, ran the majority-class and random-forest baselines, wrote and ran the AutoGluon experiments at all three granularities on both splits, and produced the per-class recall, gap and confusion results. Kept the project notes up to date through the modeling phase.
- **Anusha Pandey (metrics, analysis, notebook).** Wrote the first version of the splits and the metrics helper with their tests. Took over the final analysis: the core table with bootstrap intervals, the ablations (IP and ports, identifier fields, packets per sample), the 1-nearest-neighbour model and nearest-neighbour distance check, the feature importances and the figures. Reran the random forest on a second machine, pinned the package versions, and wrote the notebook and report sections 4.4 to 7.
- **All of us:** the report, the README and code review. Chengyue ran the final run-all test on a fresh clone.

## 10. Acknowledgments

<!-- Keep this in sync with ACKNOWLEDGMENTS.md. -->

- **Data and code we built on:** the pcapML version of netML Non-VPN from the nPrint benchmarks page; the ISCX VPN-nonVPN dataset (University of New Brunswick); the netML challenge. UNB asks that any use of its datasets cite the dataset and its paper (see `data/README.md`); we cite both.
- **Papers:** the references below.
- **Instructor and other teams:** the instructor's feedback on our proposal shaped the main experiment. We did not coordinate with other teams.
- **AI tools:** Claude (Anthropic) was used to scaffold the repository, write and test the data pipeline (pcapML reader, nPrint feature extraction, loader, tests), draft the related-work paragraph and the first outline of this report, and summarize the nPrint paper. Anusha used Claude Code for the analysis code (`src/analysis.py`, `src/importance.py`, the 1-NN model), the figures, the notebook and drafts of report sections 4.4 to 7. Diya used AI tools to help write code for the setup, splits, baselines and AutoGluon experiments. We ran and checked what the tools produced, and each of us can explain the code we own.

## References

1. J. Holland, P. Schmitt, N. Feamster, P. Mittal. "New Directions in Automated Traffic Analysis." ACM CCS 2021. https://doi.org/10.1145/3460120.3484758 (arXiv:2008.02695)
2. G. Draper-Gil, A. H. Lashkari, M. S. I. Mamun, A. A. Ghorbani. "Characterization of Encrypted and VPN Traffic using Time-related Features." ICISSP 2016, pp. 407-414. https://doi.org/10.5220/0005740704070414
3. O. Barut, Y. Luo, T. Zhang, W. Li, P. Li. "NetML: A Challenge for Network Traffic Analytics." arXiv:2004.13006, 2020.
4. D. Arp, E. Quiring, F. Pendlebury, A. Warnecke, F. Pierazzi, C. Wressnegger, L. Cavallaro, K. Rieck. "Dos and Don'ts of Machine Learning in Computer Security." USENIX Security Symposium 2022, pp. 3971-3988. https://www.usenix.org/conference/usenixsecurity22/presentation/arp
5. Y. Zhao, G. Dettori, M. Boffa, L. Vassio, M. Mellia. "The Sweet Danger of Sugar: Debunking Representation Learning for Encrypted Traffic Classification." ACM SIGCOMM 2025. https://doi.org/10.1145/3718958.3750498 (arXiv:2507.16438)

## Appendix A. How the models were run

**AutoGluon.** `TabularPredictor` with the `medium_quality` preset, `eval_metric="balanced_accuracy"` and a 20-minute limit per run (7 classes first, then 18 and 31 with the same limit). The paper used the `high_quality_fast_inference_only_refit` preset with no time limit and optimized macro-F1 (its Section 4.1). AutoGluon needs a validation set, so it holds out a stratified random 25% of the training rows. On the session split this puts rows from the same burst in both its fit and validation parts, which makes its model selection somewhat optimistic; the test set is never touched. We rejected a whole-burst validation hold-out because it left only 128 samples from 2 of 7 classes. Every run finished within the limit and chose the weighted ensemble. Only 5 or 6 models were trained per run, because the laptop ran low on memory (the model lists are in `results/autogluon/leaderboard_p4_*.csv`).

**Packets per model.** The full matrix (10 packets, 8,960 columns after dropping IPs and ports) did not fit in memory for the random forest and AutoGluon on the laptop that ran the first experiments; it pushed the machine into swap. The models therefore use the first 4 packets (3,584 columns) and every training row. Since 82% of samples have 2 packets or fewer, 4 packets keeps all the packets of most samples, and a random-forest rerun with all 10 packets shows that the choice changes nothing (Section 6.5).

**Two machines.** AutoGluon ran on a teammate's laptop. The random forest also ran there first, with an unpinned scikit-learn version. When we reran the identical random-forest code on a second machine (scikit-learn 1.9.1, the same splits), its random-split balanced accuracy was 8 to 13 points higher and the model was much less biased toward the largest class (7 classes: audio recall .99 on the laptop vs .77; file-transfer .16 vs .67); the two runs agreed on only 72% of test predictions. We could not pin down the cause, which is either the library version or a difference in the feature file built on each machine. Every random-forest and 1-NN number in this report comes from the second machine, and all comparisons between them are made on that machine; `requirements.txt` now pins its package versions. AutoGluon was not rerun, so its numbers may be affected by the same difference.

## Appendix B. Full results table

*Table A1. Balanced accuracy (%) with a 95% bootstrap interval, then macro-F1 (%), for the same runs as Table 2. Source: `results/analysis/core_table.csv`.*

| Classes | Model | Random, all classes | Random, matched classes | Session | Gap | Paper |
|---|---|---|---|---|---|---|
| 7 | Majority class | 14.3 / 11.9 | 20.0 / 16.7 | 20.0 / 16.7 | 0.0 | 76.1 |
| 7 | 1-nearest neighbour | 67.4 [64.5, 70.3] / 67.6 | 68.7 [67.8, 69.8] / 69.6 | 33.6 [31.8, 35.4] / 22.5 | 35.1 [33.1, 37.2] | |
| 7 | Random forest | 63.7 [62.2, 65.5] / 60.6 | 70.0 [69.0, 70.9] / 68.0 | 34.5 [33.1, 36.1] / 18.1 | 35.5 [33.7, 37.2] | |
| 7 | AutoGluon | 71.6 [69.0, 74.1] / 74.9 | 79.9 [79.1, 80.8] / 83.6 | 27.6 [26.0, 29.2] / 15.8 | 52.3 [50.4, 54.2] | |
| 18 | Majority class | 5.6 / 2.9 | 9.1 / 4.8 | 9.1 / 2.1 | 0.0 | 66.2 |
| 18 | 1-nearest neighbour | 60.9 [59.2, 62.6] / 61.2 | 70.7 [68.6, 72.6] / 72.0 | 44.4 [42.2, 46.6] / 40.7 | 26.3 [23.2, 29.3] | |
| 18 | Random forest | 61.8 [60.2, 63.5] / 61.3 | 74.9 [72.9, 76.7] / 73.4 | 43.6 [41.6, 45.5] / 38.7 | 31.3 [28.6, 34.0] | |
| 18 | AutoGluon | 64.0 [62.2, 65.7] / 67.4 | 76.2 [74.0, 78.5] / 79.8 | 39.3 [37.0, 41.7] / 29.5 | 36.9 [33.7, 40.1] | |
| 31 | Majority class | 3.2 / 1.4 | 6.2 / 2.9 | 6.2 / 3.3 | 0.0 | 60.9 |
| 31 | 1-nearest neighbour | 56.3 [54.1, 58.7] / 56.7 | 64.1 [61.7, 66.6] / 66.3 | 16.1 [14.5, 17.7] / 12.5 | 48.1 [45.2, 51.1] | |
| 31 | Random forest | 58.1 [56.4, 59.9] / 56.1 | 69.4 [67.2, 71.8] / 66.5 | 15.4 [14.2, 16.7] / 9.8 | 54.0 [51.3, 56.9] | |
| 31 | AutoGluon | 56.2 [54.4, 58.0] / 54.2 | 70.2 [67.9, 72.5] / 69.9 | 18.0 [15.9, 20.4] / 10.4 | 52.2 [48.9, 55.3] | |

The intervals resample test rows within each class (2,000 draws). They cover test-set sampling only, not training randomness or the clustering of session test rows into a few bursts, so the real uncertainty is larger, especially for the session split.
