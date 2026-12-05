"""Models (Steps 3.1 and 3.2): majority-class baseline and random forest.

Usage (from the repo root, after src.build_features and src.splits):
    python -m src.models                          # majority + rf, all granularities and splits
    python -m src.models --models rf --granularities 7
    python -m src.models --models rf --max-train 40000   # train on a subsample (noted in results.csv)
    python -m src.models --models rf --max-train 40000 --features ports   # paper's setup: ports kept
    python -m src.models --models rf --max-train 40000 --features all     # IPs and ports kept (leak)
    python -m src.models --models rf --n-packets 4                        # first 4 packets only, full train set
    python -m src.models --models rf --max-train 5000 --no-log   # quick check; logs nothing

Every run trains on the 75% train indices of the random split and scores the 25% test
indices. One row per (model, granularity) goes to results/results.csv. Test-set predictions are saved to results/predictions/ so any metric can be recomputed
later without retraining.
"""
import argparse
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.config import GRANULARITIES, SEED
from src.data import load_data
from src.metrics import evaluate, log_result, save_predictions
from src.splits import load_split

RF_PARAMS = dict(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=SEED)


class MajorityClass:
    """Always predicts the most frequent class in the training labels."""

    def fit(self, X, y):
        values, counts = np.unique(np.asarray(y), return_counts=True)
        self.majority_ = values[counts.argmax()]
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_, dtype=object)


def make_model(name):
    """`name` is a model plus an optional feature-set suffix, e.g. "rf" or "rf_ports"."""
    base = name.split("_")[0]
    if base == "majority":
        return MajorityClass()
    if base == "rf":
        return RandomForestClassifier(**RF_PARAMS)
    raise ValueError(f"unknown model {name!r}; choose from majority, rf")


FEATURE_SETS = {            # name suffix, load_data(drop_ip_port=...)
    "default": ("", True),          # IP addresses and ports dropped
    "ports": ("_ports", "ip_only"), # IPs dropped, ports kept (the paper's setup)
    "all": ("_ip_port", False),     # IPs and ports kept: how much a host leak is worth
}


def run(model_name, granularity, X, y, max_train=None, log=True):
    """Train on the split's train indices, score on its test indices, log and save.

    X: int8 matrix (n_samples x n_features); y: labels, same row order.
    Returns {"seconds", "metrics"}. With max_train, trains on a seeded random subsample
    of the train indices; the row's notes say so. log=False skips logging and saving.
    """
    s = load_split(granularity)
    train = s.train
    if max_train is not None and max_train < len(train):
        train = np.sort(np.random.default_rng(SEED).choice(train, max_train, replace=False))
    y = np.asarray(y)
    start = time.time()
    model = make_model(model_name).fit(X[train], y[train])
    y_pred = model.predict(X[s.test])
    seconds = time.time() - start

    metrics = evaluate(y[s.test], y_pred)
    if log:
        notes = f"{len(metrics['labels'])} classes scored; trained on {len(train)} of {len(s.train)} train rows"
        log_result(model_name, granularity, "random", metrics["balanced_acc"], metrics["macro_f1"],
                   seconds, notes)
        save_predictions(model_name, granularity, "random", s.test, y[s.test], y_pred)
    return {"seconds": seconds, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=["majority", "rf"])
    parser.add_argument("--granularities", nargs="+", default=list(GRANULARITIES))
    parser.add_argument("--max-train", type=int, default=None,
                        help="train on a seeded subsample of this many train samples")
    parser.add_argument("--features", choices=list(FEATURE_SETS), default="default",
                        help="which address/port bits to keep; non-default sets are logged as rf_ports, rf_ip_port")
    parser.add_argument("--n-packets", type=int, default=None,
                        help="use only the first N packets' columns (default: all 10); logged as rf_pN")
    parser.add_argument("--no-log", action="store_true", help="print results only")
    args = parser.parse_args()

    for gran in args.granularities:
        suffix, drop = FEATURE_SETS[args.features]
        X, y, _ = load_data(gran, drop_ip_port=drop)
        if args.n_packets is not None:        # columns are named p{packet}_{field}_{bit}
            X = X[[c for c in X.columns if int(c.split("_")[0][1:]) < args.n_packets]]
            suffix += f"_p{args.n_packets}"
        X = X.to_numpy()                      # int8; the models see bits in {-1, 0, 1}
        for model_name in args.models:
            out = run(model_name + suffix, gran, X, y, args.max_train, log=not args.no_log)
            m = out["metrics"]
            print(f"{model_name:<9} {gran:>2}-class BA {m['balanced_acc']:.3f}  "
                  f"macro-F1 {m['macro_f1']:.3f}  ({out['seconds']:.0f}s)")
        del X


if __name__ == "__main__":
    main()
