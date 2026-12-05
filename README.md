# Reproducing nPrint for Application Identification (netML VPN-nonVPN)

Team: Chengyue Zhang, Diya Kannan, Anusha Pandey. Background and plan:
[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md), [PROJECT_STEPS.md](PROJECT_STEPS.md).
Grading rubric: [final/RUBRIC.md](final/RUBRIC.md).

Headline question: how much of the published balanced accuracy
(81.9 / 66.2 / 60.9 at 7 / 18 / 31 classes) survives a session-level split?

## How to run

_Entry point: TBD (`notebook.ipynb`, restart kernel and run all)._

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import src.config"   # sanity check
```

## Repo layout

```
src/        config.py data.py splits.py metrics.py models.py
data/       raw data and features (git-ignored; see data/README.md)
splits/     saved train/test indices
results/    results.csv
figures/    plots for the report
report/     written report
final/      rubric and report template
```

## Conventions (the three contracts)

- **Seed:** `SEED = 0` from `src/config.py`, everywhere.
- **Granularity names:** the strings `"7"`, `"18"`, `"31"`.
- **Data (owner: Chengyue):** `load_data(granularity, drop_ip_port=True)`
  returns `X` (no IP/port columns), `y`, `groups` (session id).
- **Splits (owner: Diya):** `splits/{granularity}_{random|session}.npz` with
  `train` and `test` index arrays. Session splits assert that no group is in
  both train and test.
- **Results (owner: Diya):** each model appends one row to
  `results/results.csv` with columns
  `model, granularity, split, balanced_acc, macro_f1, seconds, notes`.
- **Features:** IP addresses and ports are excluded from the nPrint bits
  (a leak, not a feature); the ablation re-adds them.

## Acknowledgments

_To fill in: collaborators, other teams, outside sources, AI tools used
(this scaffold was drafted with Claude Code)._
