"""Report what a pcapML capture contains (Steps 1.2 and 1.3).

Usage (from the repo root):
    python -m src.inspect_dataset data/raw/<file>.pcapng

Prints: the comment format, packets per sample, class counts at 7/18/31, whether
the 31 -> 18 -> 7 labels nest consistently, and, for every key=value metadata
field, how many groups it makes and how many groups each class has. Use that to
decide whether a real session identifier exists (see Step 1.3). The report only
describes the data; it never invents a grouping.
"""
import sys
from collections import Counter, defaultdict

import pandas as pd

from src import features
from src.data import labels_from_full
from src.pcapng import group_by_sample


def report(path):
    samples = group_by_sample(path)
    print(f"{len(samples)} samples, {sum(len(p) for _, p in samples.values())} packets\n")

    first = next(iter(samples.items()))
    print("First sample comment fields (after the sample id):", first[1][0], "\n")

    sizes = pd.Series([len(p) for _, p in samples.values()])
    print("Packets per sample:\n", sizes.describe().round(1).to_string(), "\n")

    derived = [labels_from_full(f[0]) for f, _ in samples.values()]
    labels = {g: [d[g] for d in derived] for g in ("7", "18", "31")}
    for g in labels:
        counts = Counter(labels[g])
        print(f"{g}-class: {len(counts)} distinct labels; smallest {min(counts.values())}, "
              f"largest {max(counts.values())} samples")

    stamps = pd.Series([p[0].timestamp for _, p in samples.values()])   # seconds since the epoch
    dates = pd.to_datetime(stamps, unit="s")
    print(f"\nFirst-packet times: {dates.min()} to {dates.max()} "
          f"({dates.dt.date.nunique()} distinct days)")
    by_class = pd.DataFrame({"label": labels["31"], "date": dates.dt.date})
    spans = by_class.groupby("label")["date"].agg(["count", "min", "max", "nunique"])
    spans.columns = ["samples", "first day", "last day", "days"]
    print("Capture days per 31-class label (do classes overlap in time?):\n", spans.to_string(), "\n")
    width = features.IPV4_BITS + features.TCP_BITS + features.UDP_BITS + features.PAYLOAD_BYTES * 8
    print(f"Feature matrix at N_PACKETS={features.N_PACKETS}: "
          f"{len(samples)} x {features.N_PACKETS * width} int8 = "
          f"{len(samples) * features.N_PACKETS * width / 1e9:.1f} GB\n")
    nesting = [("31", "18"), ("18", "7"), ("31", "7")]
    for fine, coarse in nesting:
        children = defaultdict(set)
        for a, b in zip(labels[fine], labels[coarse]):
            children[a].add(b)
        bad = {k: v for k, v in children.items() if len(v) > 1}
        print(f"{fine} -> {coarse} mapping is {'consistent' if not bad else f'NOT consistent: {bad}'}")
    print()

    keys = defaultdict(dict)   # key -> {sample_id: value}
    for sid, (fields, _) in samples.items():
        for f in fields:
            if "=" in f:
                k, v = f.split("=", 1)
                keys[k][sid] = v
    if not keys:
        print("No key=value metadata fields in the comments: the capture carries labels only.")
        print("A session identifier is not available from the supplied metadata (Step 1.3).")
        return
    classes = dict(zip(samples, labels["31"]))
    for k, by_sample in keys.items():
        groups = pd.Series(by_sample)
        per_class = (pd.DataFrame({"group": groups, "label": pd.Series(classes)})
                     .dropna().groupby("label")["group"].nunique())
        print(f"key {k!r}: {groups.nunique()} groups over {len(groups)} samples "
              f"(samples per group: median {groups.value_counts().median():.0f}); "
              f"groups per 31-class label: min {per_class.min()}, median {per_class.median():.0f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    report(sys.argv[1])
