"""Models (Steps 3.1 and 3.2): majority-class baseline and random forest.

Usage (from the repo root, after src.build_features and src.splits):
    python -m src.models                          # majority + rf, all granularities and splits
    python -m src.models --models rf --granularities 7
    python -m src.models --models rf --max-train 40000   # train on a subsample (noted in results.csv)
    python -m src.models --models rf --max-train 40000 --features ports   # paper's setup: ports kept
    python -m src.models --models rf --max-train 40000 --features all     # IPs and ports kept (leak)
    python -m src.models --models rf --n-packets 4                        # first 4 packets only, full train set
    python -m src.models --models rf --n-packets 4 --features no_ids      # also drop IP ID, checksums, TCP seq/ack
    python -m src.models --models rf --max-train 5000 --no-log   # quick check; logs nothing
    python -m src.models --models knn1 --n-packets 4      # 1-nearest neighbour, Hamming distance

Every run trains on a split's train indices and scores its test indices (the random split and
the session split, see src/splits.py). Rows go to results/results.csv; a model name may carry
suffixes for the feature set and packets (rf_ports, rf_p4, ...) and these model names are used:

    majority, rf                 all classes present in the split's test set
    majority_matched, rf_matched random split only, scored on the session split's eval_classes,
                                 so the random-vs-session gap compares the same classes

Test-set predictions are saved to results/predictions/ so any metric can be recomputed
later without retraining.
"""
import argparse
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.config import GRANULARITIES, SEED, SPLIT_TYPES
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


class HammingOneNN:
    """1-nearest-neighbour classifier on Hamming distance: the number of positions where two
    nPrint vectors differ (each position is -1, 0 or 1, so -1 vs 0 counts as one difference).

    Distances come from one-hot encoding each position and a matrix product (agreements =
    onehot(test) @ onehot(train).T), in chunks of test rows. Columns that are constant in the
    training set cannot change which neighbour is nearest, so they are left out of the product
    and added back to the reported distance. Ties go to the lowest training index. After
    predict, `distance_` holds each test row's distance to its nearest training row and
    `neighbour_` that row's position in the training set.
    """

    def __init__(self, chunk=1000):
        self.chunk = chunk

    @staticmethod
    def _onehot(X):
        return np.concatenate([X == v for v in (-1, 0, 1)], axis=1).astype(np.float32)

    def fit(self, X, y):
        X = np.asarray(X)
        self.y_ = np.asarray(y)
        self.keep_ = X.min(axis=0) != X.max(axis=0)
        self.const_ = X[0, ~self.keep_]
        self.train_ = self._onehot(X[:, self.keep_])
        return self

    def predict(self, X):
        X = np.asarray(X)
        n_kept = int(self.keep_.sum())
        neighbours, distances = [], []
        for start in range(0, len(X), self.chunk):
            agree = self._onehot(X[start:start + self.chunk, self.keep_]) @ self.train_.T
            nn = agree.argmax(axis=1)
            neighbours.append(nn)
            distances.append(n_kept - agree[np.arange(len(nn)), nn])
        self.neighbour_ = np.concatenate(neighbours)
        self.distance_ = (np.concatenate(distances).astype(int)
                          + (X[:, ~self.keep_] != self.const_).sum(axis=1))
        return self.y_[self.neighbour_]


def make_model(name):
    """`name` is a model plus an optional feature-set suffix, e.g. "rf" or "rf_ports"."""
    base = name.split("_")[0]
    if base == "majority":
        return MajorityClass()
    if base == "rf":
        return RandomForestClassifier(**RF_PARAMS)
    if base == "knn1":
        return HammingOneNN()
    raise ValueError(f"unknown model {name!r}; choose from majority, rf, knn1")


FEATURE_SETS = {            # name suffix, load_data(drop_ip_port=...)
    "default": ("", True),          # IP addresses and ports dropped
    "ports": ("_ports", "ip_only"), # IPs dropped, ports kept (the paper's setup)
    "all": ("_ip_port", False),     # IPs and ports kept: how much a host leak is worth
    "no_ids": ("_noid", True),      # also drop the per-packet identifier fields below
}
# Fields that change from packet to packet (counters, sequence numbers, checksums) and so can
# tie a sample to its capture session rather than to its application. The IP ID is usually a
# per-host counter; the IP checksum is computed over the header, including the IP addresses.
ID_FIELDS = ("ipv4_id", "ipv4_cksum", "tcp_seq", "tcp_ack", "tcp_cksum", "udp_cksum")


def field_of(col):
    """'p0_ipv4_ttl_3' -> 'ipv4_ttl'."""
    return "_".join(col.split("_")[1:-1])


def run(model_name, granularity, split_kind, X, y, max_train=None, log=True):
    """Train on the split's train indices, score on its test indices, log and save.

    X: int8 matrix (n_samples x n_features); y: labels, same row order.
    Returns {"seconds", "scored"} where scored is a list of (name, metrics, note). With
    max_train, trains on a seeded random subsample of the train indices; the row's notes
    say so. log=False skips logging and saving.
    """
    s = load_split(granularity, split_kind)
    train = s.train
    if max_train is not None and max_train < len(train):
        train = np.sort(np.random.default_rng(SEED).choice(train, max_train, replace=False))
    y = np.asarray(y)
    start = time.time()
    model = make_model(model_name).fit(X[train], y[train])
    y_pred = model.predict(X[s.test])
    seconds = time.time() - start

    base = f"trained on {len(train)} of {len(s.train)} train rows"
    metrics = evaluate(y[s.test], y_pred)
    scored = [(model_name, metrics, f"{len(metrics['labels'])} classes scored; {base}")]
    if split_kind == "random":
        # Same predictions, restricted to the classes the session split can score.
        eval_classes = load_split(granularity, "session").eval_classes
        matched = evaluate(y[s.test], y_pred, labels=eval_classes)
        scored.append((f"{model_name}_matched", matched,
                       f"random split restricted to the {len(eval_classes)} session eval classes; {base}"))
    if log:
        for name, m, note in scored:
            log_result(name, granularity, split_kind, m["balanced_acc"], m["macro_f1"], seconds, note)
        save_predictions(model_name, granularity, split_kind, s.test, y[s.test], y_pred)
    return {"seconds": seconds, "scored": scored}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=["majority", "rf"])
    parser.add_argument("--granularities", nargs="+", default=list(GRANULARITIES))
    parser.add_argument("--splits", nargs="+", default=list(SPLIT_TYPES))
    parser.add_argument("--max-train", type=int, default=None,
                        help="train on a seeded subsample of this many train samples")
    parser.add_argument("--features", choices=list(FEATURE_SETS), default="default",
                        help="which address/port bits to keep (no_ids also drops ID_FIELDS); non-default sets are logged as rf_ports, rf_ip_port, rf_noid")
    parser.add_argument("--n-packets", type=int, default=None,
                        help="use only the first N packets' columns (default: all 10); logged as rf_pN")
    parser.add_argument("--no-log", action="store_true", help="print results only")
    args = parser.parse_args()

    for gran in args.granularities:
        suffix, drop = FEATURE_SETS[args.features]
        X, y, _ = load_data(gran, drop_ip_port=drop)
        if args.features == "no_ids":
            X = X[[c for c in X.columns if field_of(c) not in ID_FIELDS]]
        if args.n_packets is not None:        # columns are named p{packet}_{field}_{bit}
            X = X[[c for c in X.columns if int(c.split("_")[0][1:]) < args.n_packets]]
            suffix += f"_p{args.n_packets}"
        X = X.to_numpy()                      # int8; the models see bits in {-1, 0, 1}
        for split_kind in args.splits:
            for model_name in args.models:
                out = run(model_name + suffix, gran, split_kind, X, y, args.max_train,
                          log=not args.no_log)
                for name, m, note in out["scored"]:
                    print(f"{name:<18} {gran:>2}-class {split_kind:<8} BA {m['balanced_acc']:.3f}  "
                          f"macro-F1 {m['macro_f1']:.3f}  ({out['seconds']:.0f}s)")
        del X


if __name__ == "__main__":
    main()
