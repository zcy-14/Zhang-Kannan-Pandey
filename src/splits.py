"""Train/test splits (Steps 2.1 and 2.2): ``splits/{granularity}_{random|session}.npz``.

Usage (from the repo root, after src.build_features):
    python -m src.splits          # writes the 6 split files and splits/summary.csv

Then, in any model code:
    from src.splits import load_split
    s = load_split("7", "session")      # checks for leakage every time it loads
    X_train, y_train = X.iloc[s.train], y.iloc[s.train]

Both split types are built once on the 31-class label and reused at 7 and 18
classes, so every granularity has the same train and test samples:

- random: 75/25 split of samples, stratified on the 31-class label. Every
  31-class label has at least 5 samples, so it appears on both sides, and the
  coarser labels are stratified too because they are functions of it.
- session: whole capture bursts (the group proxy, see data/README.md) go to
  train or test. For each 31-class label with 2 or more bursts we send to test
  the set of bursts whose sample count is closest to TEST_SIZE of that label,
  keeping at least one burst in train. A label with a single burst goes
  entirely to train: it cannot be on both sides, and in test it could only
  score 0. Those classes are recorded as ``train_only_classes`` and are not
  evaluated (Step 2.2: recorded, never silently dropped).

Why per 31-class label rather than per granularity: a test sample then always
comes from an application and subtype that is also in train, just from a
different burst. Assigning bursts per 7-class label instead could hold out a
whole application (e.g. test "tor" only on tor_youtube), which would measure
cross-application generalization, not session leakage.
"""
from collections import namedtuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import GRANULARITIES, SEED, SPLIT_TYPES, SPLITS_DIR, TEST_SIZE
from src.data import load_labels

Split = namedtuple("Split", "train test eval_classes train_only_classes")


def random_split(strata, test_size=TEST_SIZE, seed=SEED):
    """Stratified random split of sample indices. Returns sorted (train, test)."""
    idx = np.arange(len(strata))
    train, test = train_test_split(idx, test_size=test_size, stratify=np.asarray(strata),
                                   random_state=seed)
    return np.sort(train), np.sort(test)


def session_split(strata, groups, test_size=TEST_SIZE, seed=SEED):
    """Group split that keeps every group whole. Returns sorted (train, test).

    Per stratum: with one group, all of it goes to train; with k >= 2 groups, the
    non-empty proper subset of groups whose share of the stratum's samples is
    closest to `test_size` goes to test (ties broken at random with `seed`).
    Groups must not span strata.
    """
    strata, groups = np.asarray(strata), np.asarray(groups)
    spans = pd.DataFrame({"s": strata, "g": groups}).groupby("g")["s"].nunique()
    if (spans > 1).any():
        raise ValueError(f"groups span several strata: {list(spans[spans > 1].index[:5])}")
    rng = np.random.default_rng(seed)
    test_groups = []
    for s in np.unique(strata):                      # sorted, so the result is deterministic
        sizes = pd.Series(groups[strata == s]).value_counts().sort_index()
        k = len(sizes)
        if k < 2:
            continue
        if k > 20:
            raise ValueError(f"stratum {s!r} has {k} groups; subset search is exponential")
        masks = np.arange(1, 2 ** k - 1)                     # every non-empty proper subset
        chosen = ((masks[:, None] >> np.arange(k)) & 1).astype(bool)
        err = np.abs(chosen @ sizes.to_numpy() / sizes.sum() - test_size)
        best = rng.choice(np.flatnonzero(np.isclose(err, err.min())))
        test_groups.extend(sizes.index[chosen[best]])
    is_test = np.isin(groups, test_groups)
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


def check_split(train, test, n_samples, groups=None):
    """Raise AssertionError if the split overlaps, misses samples or leaks a group."""
    assert len(np.intersect1d(train, test)) == 0, "a sample is in both train and test"
    assert len(train) + len(test) == n_samples, "split does not cover every sample exactly once"
    assert np.array_equal(np.union1d(train, test), np.arange(n_samples)), "indices out of range"
    if groups is not None:
        groups = np.asarray(groups)
        shared = set(groups[train]) & set(groups[test])
        assert not shared, f"{len(shared)} groups are in both train and test, e.g. {sorted(shared)[:3]}"


def split_path(granularity, kind):
    return SPLITS_DIR / f"{granularity}_{kind}.npz"


def make_splits():
    """Build and save all 6 split files. Returns the per-class summary (see summarize)."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    y31, groups = load_labels("31")
    built = {"random": random_split(y31), "session": session_split(y31, groups)}
    for gran in GRANULARITIES:
        y = load_labels(gran)[0].to_numpy()
        for kind, (train, test) in built.items():
            check_split(train, test, len(y), groups if kind == "session" else None)
            eval_classes = np.unique(y[test])
            np.savez_compressed(
                split_path(gran, kind), train=train.astype(np.int32), test=test.astype(np.int32),
                n_samples=len(y), eval_classes=eval_classes.astype(str),
                train_only_classes=np.setdiff1d(np.unique(y[train]), eval_classes).astype(str))
    summary = summarize()
    summary.to_csv(SPLITS_DIR / "summary.csv", index=False)
    return summary


def load_split(granularity, kind):
    """Load one split and re-check it against the current manifest (no overlap, no shared group).

    Returns Split(train, test, eval_classes, train_only_classes). eval_classes are the
    classes present in test; train_only_classes have no test samples and are not evaluated.
    """
    granularity = str(granularity)
    if granularity not in GRANULARITIES or kind not in SPLIT_TYPES:
        raise ValueError(f"need granularity in {GRANULARITIES} and kind in {SPLIT_TYPES}")
    path = split_path(granularity, kind)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `python -m src.splits`.")
    f = np.load(path)
    y, groups = load_labels(granularity)
    if int(f["n_samples"]) != len(y):
        raise ValueError(f"{path.name} was built for {int(f['n_samples'])} samples but the manifest "
                         f"has {len(y)}. Rebuild with `python -m src.splits`.")
    check_split(f["train"], f["test"], len(y), groups if kind == "session" else None)
    return Split(f["train"], f["test"], list(f["eval_classes"]), list(f["train_only_classes"]))


def summarize():
    """One row per (granularity, split, class): sample and group counts on each side."""
    rows = []
    for gran in GRANULARITIES:
        y, groups = (a.to_numpy() for a in load_labels(gran))
        for kind in SPLIT_TYPES:
            s = load_split(gran, kind)
            for side, idx in (("train", s.train), ("test", s.test)):
                df = pd.DataFrame({"label": y[idx], "group": groups[idx]})
                counts = df.groupby("label").agg(samples=("group", "size"), groups=("group", "nunique"))
                for label, r in counts.iterrows():
                    rows.append((gran, kind, label, side, r.samples, r.groups))
    long = pd.DataFrame(rows, columns=["granularity", "split", "label", "side", "samples", "groups"])
    out = long.pivot_table(index=["granularity", "split", "label"], columns="side",
                           values=["samples", "groups"], fill_value=0)
    out.columns = [f"{side}_{what}" for what, side in out.columns]
    out = out.astype(int).reset_index()
    out["granularity"] = pd.Categorical(out["granularity"], GRANULARITIES, ordered=True)
    out = out.sort_values(["granularity", "split", "label"])
    out["status"] = np.where(out["test_samples"] > 0, "evaluated", "train only")
    out["test_frac"] = (out["test_samples"] / (out["train_samples"] + out["test_samples"])).round(3)
    cols = ["granularity", "split", "label", "train_samples", "test_samples", "test_frac",
            "train_groups", "test_groups", "status"]
    return out[cols]


def main():
    summary = make_splits()
    for (gran, kind), df in summary.groupby(["granularity", "split"], observed=True):
        n_test, n = df["test_samples"].sum(), df[["train_samples", "test_samples"]].sum().sum()
        only = df.loc[df["status"] == "train only", "label"].tolist()
        print(f"{gran:>2}-class {kind:<8} test {n_test:>6} of {n} ({n_test / n:.1%}); "
              f"evaluated {len(df) - len(only)} of {len(df)} classes"
              + (f"; train only: {', '.join(only)}" if only else ""))
    print(f"\nWrote {len(GRANULARITIES) * len(SPLIT_TYPES)} split files and summary.csv to {SPLITS_DIR}")


if __name__ == "__main__":
    main()
