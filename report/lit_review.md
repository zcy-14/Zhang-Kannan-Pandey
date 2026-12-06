# Related work (draft for the report)

Application identification from encrypted traffic has usually been built on hand-engineered features. Draper-Gil et al. [2] released the ISCX VPN-nonVPN captures together with time-related flow features and showed, with C4.5 and k-NN, that these features can detect VPN traffic and sort encrypted traffic into categories such as browsing and streaming. nPrint [1] takes the opposite approach: a fixed-size, bit-aligned representation of packet headers that a generic AutoML system (AutoGluon) can use without feature engineering. Across eight case studies the authors report that nPrintML outperforms the best hand-tuned models on the netML leaderboard in every task but one [1]. Our benchmark, netML Non-VPN, is their packet-level recreation of a subset of the ISCX data, which the netML challenge [3] had released only as flow features, and their numbers come from a 75/25 random split of samples. The security-ML literature warns about exactly this kind of evaluation. Arp et al. [4] catalogue pitfalls found in 30 papers from top security venues, among them sampling bias, data snooping and spurious correlations, and their example of the last is a detector that learns a specific IP range instead of the behavior it is meant to detect. Zhao et al. [5] make a related point for encrypted traffic classification: splitting by packet rather than by flow lets packets of the same flow appear in both training and test sets, where models can exploit hidden identifiers such as TCP sequence and acknowledgment numbers, and complex models should be compared against simple baselines. We build on these two points. We reproduce nPrint's random split, then hold out whole groups of samples captured close together in time, and we drop IP addresses and ports, to measure how much of the published balanced accuracy survives a stricter evaluation.

## References

1. J. Holland, P. Schmitt, N. Feamster, P. Mittal. "New Directions in Automated Traffic Analysis." ACM CCS 2021. https://doi.org/10.1145/3460120.3484758 (arXiv:2008.02695)
2. G. Draper-Gil, A. H. Lashkari, M. S. I. Mamun, A. A. Ghorbani. "Characterization of Encrypted and VPN Traffic using Time-related Features." ICISSP 2016, pp. 407-414. https://doi.org/10.5220/0005740704070414
3. O. Barut, Y. Luo, T. Zhang, W. Li, P. Li. "NetML: A Challenge for Network Traffic Analytics." arXiv:2004.13006, 2020.
4. D. Arp, E. Quiring, F. Pendlebury, A. Warnecke, F. Pierazzi, C. Wressnegger, L. Cavallaro, K. Rieck. "Dos and Don'ts of Machine Learning in Computer Security." USENIX Security Symposium 2022, pp. 3971-3988. https://www.usenix.org/conference/usenixsecurity22/presentation/arp
5. Y. Zhao, G. Dettori, M. Boffa, L. Vassio, M. Mellia. "The Sweet Danger of Sugar: Debunking Representation Learning for Encrypted Traffic Classification." ACM SIGCOMM 2025. https://doi.org/10.1145/3718958.3750498 (arXiv:2507.16438)

---

**Delete everything below this line before submitting.**

## How much of each source was actually read

The assignment says not to cite anything you have not opened. I could not open web pages in this session (page fetching was disabled), so only the nPrint paper was read in full. Please check the rest yourselves before submitting.

| Ref | What I read | What the paragraph claims from it | Check |
|---|---|---|---|
| 1 nPrint | The full arXiv PDF you uploaded (v6) | Bit-aligned fixed-size representation; nPrintML = nPrint + AutoGluon; eight case studies; outperforms netML leaderboard "in every task but one"; netML data was recreated at the packet level because only features were released; 75/25 split | Read. Confirm the CCS version matches arXiv v6 |
| 2 Draper-Gil | Search-result summary of the abstract only | Time-related flow features; C4.5 and k-NN; VPN detection and categories like browsing and streaming | Open the paper (SciTePress) and confirm; also confirm it is where the ISCX captures were released |
| 3 netML | Not opened. Only cited by the benchmark page and the nPrint paper | Challenge released features only (stated in [1]) | Open arXiv:2004.13006 and confirm the authors and the claim |
| 4 Arp et al. | Search-result summaries of the USENIX page and abstract (two separate searches) | 30 papers; sampling bias, data snooping, spurious correlations; IP-range example. **Now confirmed by search results:** the eight authors, USENIX Security 2022, pp. 3971-3988, 30 top-tier papers, ten pitfalls | Still open the PDF once and check the IP-range example and the pitfall names |
| 5 Zhao et al. | Search-result summaries of the arXiv and ACM pages (two separate searches) | Packet-level (not flow-level) splitting puts packets of one flow in train and test, where models can use hidden identifiers such as TCP sequence and acknowledgment numbers; compare against simple baselines. **Now confirmed by search results:** the five authors (arXiv listing), SIGCOMM 2025 | Still open the paper and check both claims against the text |

Other papers surfaced by the search that you may want to read for the discussion section, none of which I cite: a 2025 SoK on encrypted traffic classifiers (arXiv:2503.20093) that reportedly finds ISCXVPN2016 is about 98.9% unencrypted, and a 2026 SoK on flow-label provenance (arXiv:2609.02140). I do not know their authors or whether they are peer reviewed, so I left them out.

Note on fit: the nPrint split is at the sample (flow) level, so Zhao et al.'s packet-versus-flow point is about a different mistake than the one we test. We cite it for the general principle (leakage across train and test) and for the baseline recommendation. Our own contribution is the stricter group-level hold-out.
