# Reproducing nPrint for Application Identification (netML VPN-nonVPN)

Team: Chengyue Zhang, Diya Kannan, Anusha Pandey. Background and plan:
[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md), [PROJECT_STEPS.md](PROJECT_STEPS.md).
Grading rubric: [final/RUBRIC.md](final/RUBRIC.md).

Headline question: how much of the published balanced accuracy
(81.9 / 66.2 / 60.9 at 7 / 18 / 31 classes) survives a session-level split?

## How to run

**Entry point: [notebook.ipynb](notebook.ipynb).** Open it from the repo root and run
Kernel -> Restart & Run All. It downloads the data and builds the features if they are
missing. By default it retrains the majority baseline and the random forest (about 10
minutes) and loads saved results for AutoGluon, the 1-NN model and the ablations; set
`RUN_EXPENSIVE = True` at the top to retrain everything (about 2.5 hours). The written
report is [report/report.md](report/report.md).

```bash
git clone https://github.com/zcy-14/Zhang-Kannan-Pandey.git && cd Zhang-Kannan-Pandey
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: py -3.12 -m venv .venv, then .venv\Scripts\activate
pip install -r requirements.txt                      # versions pinned (see the comment in the file)
jupyter notebook notebook.ipynb                      # then Kernel -> Restart & Run All
python -m pytest tests/                              # unit tests, synthetic data, ~15 s
```

Without a browser, run it headless instead:
`jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=-1 notebook.ipynb`.

**What success looks like:** the notebook finishes with no errors, and the balanced
accuracies in its results tables match Table 2 of the report (the random forest may
differ by a point or two across machines). Outputs are written to `results/` and
`figures/`. If the automatic download fails, download `traffic.pcapng.gz` from the link
in `src/download_data.py` (or the benchmark page) and put it in `data/raw/`, then rerun.

**Use Python 3.12** (the version we ran on). The pinned numpy, scikit-learn and
matplotlib versions do not exist for Python 3.10, so `pip install` fails there. The
default run needs about 8 GB of RAM and 3 GB of disk (raw data 57 MB, feature matrix
1.6 GB, model outputs).

## Repo layout

```
notebook.ipynb  entry point: runs the pipeline and shows every result
src/        config.py data.py pcapng.py features.py splits.py metrics.py models.py
            autogluon_models.py analysis.py importance.py per_class.py
            download_data.py build_features.py inspect_dataset.py
tests/      unit tests (synthetic data, no download needed)
data/       raw data and features (git-ignored; see data/README.md)
splits/     train/test indices, rebuilt by src.splits (git-ignored)
results/    results.csv, saved predictions, analysis tables
figures/    plots for the report
report/     written report (report.md) and related-work notes
final/      course rubric and template
ACKNOWLEDGMENTS.md  collaborators, sources and AI tools
```

## Conventions (the three contracts)

- **Seed:** `SEED = 0` from `src/config.py`, everywhere.
- **Granularity names:** the strings `"7"`, `"18"`, `"31"`.
- **Data (owner: Chengyue):** `load_data(granularity, drop_ip_port=True, group_by="burst")`
  returns `X` (no IP/port columns), `y`, `groups`. The dataset has no session ID,
  so `groups` is a proxy: bursts of same-label samples with gaps of at most 10
  minutes (see `data/README.md` and the report). The 31-class labels are the whole
  `easy_medium_hard` strings.
- **Splits (owner: Diya):** `splits/{granularity}_{random|session}.npz` with
  `train` and `test` index arrays. Session splits assert that no burst is in
  both train and test.
- **Results (owner: Diya):** each model appends one row to
  `results/results.csv` with columns
  `model, granularity, split, balanced_acc, macro_f1, seconds, notes`.
- **Features:** IP addresses and ports are excluded from the nPrint bits
  (a leak, not a feature); the ablation re-adds them.

## Acknowledgments

See [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) for collaborators, outside sources and
the AI tools we used, and the same section in the [report](report/report.md).
