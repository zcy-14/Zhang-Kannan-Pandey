"""AutoGluon runner (Steps 3.3 and 3.4). Heavy: run 7-class first, and read the time and memory.

Usage (from the repo root, after src.build_features and src.splits; needs autogluon.tabular):
    python -m src.autogluon_models --granularities 7                 # random then session split
    python -m src.autogluon_models --granularities 7 --splits random
    python -m src.autogluon_models --granularities 7 --time-limit 600
    python -m src.autogluon_models --granularities 18 31             # same limit for fairness
    python -m src.autogluon_models --granularities 7 --max-train 20000   # smoke test; logs nothing

Protocol, the same for every run:
- Trains on the split's train indices only; the test indices are scored once at the end.
- eval_metric="balanced_accuracy", a fixed --time-limit (seconds) and --presets.
- AutoGluon needs a validation set for model selection and ensembling. We hold out a stratified
  random 25% of the TRAIN indices ourselves (for the session split too), so validation rows never
  come from the test set. For the session split this leaks bursts between AutoGluon's fit and
  validation parts, so its model selection is somewhat optimistic; a whole-burst hold-out would
  be only 128 samples from 2 of 7 classes. Say this in the report.
- Logged as model "autogluon" (and "autogluon_matched" for the random split, see src/models.py),
  with the time limit, preset and best model in `notes`. The leaderboard (validation scores) is
  saved to results/autogluon/leaderboard_{granularity}_{split}.csv.
  A run that hits the time limit is a normal, documented result.
"""
import argparse
import shutil
import time

import numpy as np

from src.config import GRANULARITIES, RESULTS_DIR, SEED, SPLIT_TYPES
from src.data import load_data, load_labels
from src.metrics import evaluate, log_result, save_predictions
from src.splits import load_split, random_split

AUTOGLUON_DIR = RESULTS_DIR / "autogluon"
MODEL_DIR = AUTOGLUON_DIR / "models"          # saved predictors; large, git-ignored below
DEFAULT_TIME_LIMIT = 1200                     # seconds
DEFAULT_PRESETS = "medium_quality"


def run(granularity, split_kind, X, y, time_limit=DEFAULT_TIME_LIMIT, presets=DEFAULT_PRESETS, max_train=None):
    """Fit AutoGluon for one (granularity, split), score the test set, log and save."""
    from autogluon.tabular import TabularPredictor     # imported here: heavy and optional

    s = load_split(granularity, split_kind)
    y31 = load_labels("31")[0].to_numpy()
    y = np.asarray(y)
    train = s.train
    if max_train is not None and max_train < len(train):
        train = np.sort(np.random.default_rng(SEED).choice(train, max_train, replace=False))
    fit_pos, val_pos = random_split(y31[train])          # stratified on the 31-class label
    fit_idx, val_idx = train[fit_pos], train[val_pos]

    def frame(idx):
        df = X.iloc[idx].reset_index(drop=True)
        df["label"] = y[idx]
        return df

    path = MODEL_DIR / f"{granularity}_{split_kind}"
    shutil.rmtree(path, ignore_errors=True)
    start = time.time()
    predictor = TabularPredictor(label="label", eval_metric="balanced_accuracy", path=str(path))
    predictor.fit(frame(fit_idx), tuning_data=frame(val_idx), time_limit=time_limit,
                  presets=presets, verbosity=1)
    y_pred = predictor.predict(X.iloc[s.test].reset_index(drop=True)).to_numpy()
    seconds = time.time() - start

    best = predictor.model_best
    notes = (f"time_limit={time_limit}s preset={presets} best={best} "
             f"fit_rows={len(fit_idx)} val_rows={len(val_idx)}")
    scored = [("autogluon", evaluate(y[s.test], y_pred), notes)]
    if split_kind == "random":
        eval_classes = load_split(granularity, "session").eval_classes
        scored.append(("autogluon_matched", evaluate(y[s.test], y_pred, labels=eval_classes),
                       f"{notes} matched to the {len(eval_classes)} session eval classes"))
    if max_train is None:
        AUTOGLUON_DIR.mkdir(parents=True, exist_ok=True)
        predictor.leaderboard(silent=True).to_csv(
            AUTOGLUON_DIR / f"leaderboard_{granularity}_{split_kind}.csv", index=False)
        for name, m, note in scored:
            log_result(name, granularity, split_kind, m["balanced_acc"], m["macro_f1"], seconds, note)
        save_predictions("autogluon", granularity, split_kind, s.test, y[s.test], y_pred)
    return {"seconds": seconds, "scored": scored, "best": best}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--granularities", nargs="+", default=["7"])
    parser.add_argument("--splits", nargs="+", default=list(SPLIT_TYPES))
    parser.add_argument("--time-limit", type=int, default=DEFAULT_TIME_LIMIT)
    parser.add_argument("--presets", default=DEFAULT_PRESETS)
    parser.add_argument("--max-train", type=int, default=None,
                        help="train on a subsample of this many samples; nothing is logged")
    args = parser.parse_args()
    for g in args.granularities:
        if g not in GRANULARITIES:
            parser.error(f"granularity must be one of {GRANULARITIES}")

    for gran in args.granularities:
        X, y, _ = load_data(gran)
        for split_kind in args.splits:
            out = run(gran, split_kind, X, y, args.time_limit, args.presets, args.max_train)
            for name, m, _ in out["scored"]:
                print(f"{name:<18} {gran:>2}-class {split_kind:<8} BA {m['balanced_acc']:.3f}  "
                      f"macro-F1 {m['macro_f1']:.3f}  ({out['seconds']:.0f}s, best {out['best']})")


if __name__ == "__main__":
    main()
