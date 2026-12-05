"""Train/test split (Step 2.1): ``splits/{granularity}_random.npz``.

Usage (from the repo root, after src.build_features):
    python -m src.splits          # writes the 3 split files and splits/summary.csv

Then, in any model code:
    from src.splits import load_split
    s = load_split("7", "random")      # checks the split every time it loads
    X_train, y_train = X.iloc[s.train], y.iloc[s.train]

The split is the paper's 75/25 stratified random split of samples. It is built once on
the 31-class label and reused at 7 and 18 classes, so every granularity has the same train
and test samples. Every 31-class label has at least 5 samples, so it appears on both sides,
and the coarser labels are stratified too because they are functions of it.

(We considered a session-level split by capture burst and dropped it; the reasons are in
PROJECT_CONTEXT.md, Decisions.)
"""
from collections import namedtuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import GRANULARITIES, SEED, SPLIT_TYPES, SPLITS_DIR, TEST_SIZE
from src.data import load_labels

Split = namedtuple("Split", "train test")


def random_split(strata, test_size=TEST_SIZE, seed=SEED):
    """Stratified random split of sample indices. Returns sorted (train, test)."""
    idx = np.arange(len(strata))
    train, test = train_test_split(idx, test_size=test_size, stratify=np.asarray(strata),
                                   random_state=seed)
    return np.sort(train), np.sort(test)


def check_split(train, test, n_samples):
    """Raise AssertionError if the split overlaps or does not cover every sample exactly once."""
    assert len(np.intersect1d(train, test)) == 0, "a sample is in both train and test"
    assert len(train) + len(test) == n_samples, "split does not cover every sample exactly once"
    assert np.array_equal(np.union1d(train, test), np.arange(n_samples)), "indices out of range"


def split_path(granularity, kind="random"):
    return SPLITS_DIR / f"{granularity}_{kind}.npz"


def make_splits():
    """Build and save the split files. Returns the per-class summary (see summarize)."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    y31, _ = load_labels("31")
    train, test = random_split(y31)
    for gran in GRANULARITIES:
        n = len(load_labels(gran)[0])
        check_split(train, test, n)
        np.savez_compressed(split_path(gran), train=train.astype(np.int32),
                            test=test.astype(np.int32), n_samples=n)
    summary = summarize()
    summary.to_csv(SPLITS_DIR / "summary.csv", index=False)
    return summary


def load_split(granularity, kind="random"):
    """Load one split and re-check it against the current manifest. Returns Split(train, test)."""
    granularity = str(granularity)
    if granularity not in GRANULARITIES or kind not in SPLIT_TYPES:
        raise ValueError(f"need granularity in {GRANULARITIES} and kind in {SPLIT_TYPES}")
    path = split_path(granularity, kind)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `python -m src.splits`.")
    f = np.load(path)
    n = len(load_labels(granularity)[0])
    if int(f["n_samples"]) != n:
        raise ValueError(f"{path.name} was built for {int(f['n_samples'])} samples but the manifest "
                         f"has {n}. Rebuild with `python -m src.splits`.")
    check_split(f["train"], f["test"], n)
    return Split(f["train"], f["test"])


def summarize():
    """One row per (granularity, class): train and test sample counts and the test fraction."""
    rows = []
    for gran in GRANULARITIES:
        y = load_labels(gran)[0].to_numpy()
        s = load_split(gran)
        df = pd.DataFrame({"label": y, "test": np.isin(np.arange(len(y)), s.test)})
        counts = df.groupby("label")["test"].agg(test_samples="sum", total="size")
        for label, r in counts.iterrows():
            rows.append((gran, label, r.total - r.test_samples, r.test_samples))
    out = pd.DataFrame(rows, columns=["granularity", "label", "train_samples", "test_samples"])
    out["test_frac"] = (out["test_samples"] / (out["train_samples"] + out["test_samples"])).round(3)
    return out


def main():
    summary = make_splits()
    for gran, df in summary.groupby("granularity", sort=False):
        n_test, n = df["test_samples"].sum(), df[["train_samples", "test_samples"]].sum().sum()
        print(f"{gran:>2}-class random   test {n_test:>6} of {n} ({n_test / n:.1%}); "
              f"{len(df)} classes, smallest test count {df['test_samples'].min()}")
    print(f"\nWrote {len(GRANULARITIES)} split files and summary.csv to {SPLITS_DIR}")


if __name__ == "__main__":
    main()
