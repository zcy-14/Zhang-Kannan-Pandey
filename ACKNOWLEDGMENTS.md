# Acknowledgments

Collaborators, outside sources and AI tools used in this project. The report has the
same section; keep the two in sync.

## Data and prior work

- **Dataset:** the pcapML version of netML Non-VPN from the nPrint benchmarks page
  (https://nprint.github.io/benchmarks/application_identification/netml_vpn-nonvpn.html).
  It was recreated by the nPrint authors from the netML challenge data, which is built
  on the ISCX VPN-nonVPN 2016 captures from the University of New Brunswick.
- **nPrint paper:** J. Holland, P. Schmitt, N. Feamster, P. Mittal, "New Directions in
  Automated Traffic Analysis", ACM CCS 2021, whose results we reproduce. We wrote our
  own nPrint-style encoder (`src/features.py`) following the paper's layout.
- **Libraries:** scikit-learn, pandas, numpy, matplotlib, AutoGluon, gdown, Jupyter.
- **Papers cited in the related-work section:** Draper-Gil et al. (ICISSP 2016),
  Barut et al. (netML, 2020), Arp et al. (USENIX Security 2022) and Zhao et al.
  (SIGCOMM 2025). Full references are in the report.

## People

- **Instructor:** feedback on our proposal shaped the main experiment (random versus
  session split, balanced accuracy next to the published number, dropping IP addresses
  and ports, time-boxing AutoGluon).
- **Other teams:** we did not coordinate with other teams. (Confirm this is accurate.)

## AI tools

We used Claude (Anthropic) in this project. We ran and checked what it produced, and
each of us is responsible for being able to explain the parts of the code we own.

- **Chengyue Zhang:** used Claude to scaffold the repository structure and step plan,
  write and test the data pipeline (pcapML reader, nPrint feature extraction, loader,
  dataset inspection, unit tests), draft the related-work paragraph and the first
  outline of the report, and read and summarize the nPrint paper.
- **Anusha Pandey:** used Claude Code for the analysis code (`src/analysis.py`,
  `src/importance.py`, the 1-NN model), the figures, the notebook and drafts of report
  sections 4.4 to 7.
- **Diya Kannan:** used AI tools to help write code for the repository setup, splits,
  baselines and AutoGluon experiments. I reviewed the code and can explain it.
