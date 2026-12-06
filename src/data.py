"""Feature building and the shared loader: ``load_data(granularity)`` -> X, y, groups.

Layout of the cached features (all under data/features/, git-ignored):
    X.npy            int8, shape (n_samples, n_features), values -1/0/1
    columns.json     feature names, same order as the columns of X
    manifest.csv     one row per sample: sample_id, label_7, label_18, label_31,
                     group (empty if no session identifier was chosen), n_packets,
                     start_time (epoch seconds of the sample's first packet)
"""
import json
import warnings

import numpy as np
import pandas as pd

from src import features
from src.config import DATA_DIR, GRANULARITIES
from src.pcapng import group_by_sample

FEATURES_DIR = DATA_DIR / "features"

def labels_from_full(label):
    """Split the file's single label into the 7 / 18 / 31-class labels.

    The benchmark page documents the comment format as
    ``sampleID,easylabel_mediumlabel_hardlabel``, e.g. ``p2p_torrent_torrent``.
    Easy (7 classes) is the first part, medium (18) the second, hard (31) the
    third. The medium labels are applications, so one application can sit under
    several easy labels (facebook under chat, audio, video and tor) and 18 -> 7
    does not nest; that is how the benchmark defines them.

    We name the 31 classes by the WHOLE string (e.g. ``p2p_torrent_torrent``)
    rather than by the third part (``torrent``). The two are one-to-one, so the
    classes are the same, but the full names are what every saved prediction,
    split and table in this repo uses. Changing them would change the random
    split (stratified sampling depends on the label names) and no longer match
    the saved results.
    """
    easy, medium, _hard = label.split("_", 2)
    return {"7": easy, "18": medium, "31": label}


def _parse_sample(fields, group_key):
    """Split a comment's fields into (labels by granularity, group id or None)."""
    labels = labels_from_full(fields[0])
    group = None
    if group_key:
        extras = dict(f.split("=", 1) for f in fields if "=" in f)
        group = extras.get(group_key)
    return labels, group


def build_features(pcapng_path, group_key=None, max_samples=None,
                   n_packets=features.N_PACKETS, payload_bytes=features.PAYLOAD_BYTES):
    """Read a pcapML capture and write X.npy, columns.json and manifest.csv to data/features/.

    group_key: name of a ``key=value`` field in the packet comments to use as the
    session group (see scripts/inspect_dataset.py for which keys exist). None means
    the manifest has no group column and load_data returns groups=None.
    """
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    samples = list(group_by_sample(pcapng_path).items())
    if max_samples is not None:
        samples = samples[:max_samples]
    columns = features.feature_columns(n_packets, payload_bytes)
    # Write straight to disk: the full matrix is over 1 GB and should not be held twice in memory.
    X = np.lib.format.open_memmap(FEATURES_DIR / "X.npy", mode="w+", dtype=np.int8,
                                  shape=(len(samples), len(columns)))
    rows = []
    for i, (sample_id, (fields, packets)) in enumerate(samples):
        labels, group = _parse_sample(fields, group_key)
        rows.append({"sample_id": sample_id, "label_7": labels["7"], "label_18": labels["18"],
                     "label_31": labels["31"], "group": group, "n_packets": len(packets),
                     "start_time": packets[0].timestamp})
        X[i] = features.sample_bits(packets, n_packets, payload_bytes)
    X.flush()
    (FEATURES_DIR / "columns.json").write_text(json.dumps(columns))
    pd.DataFrame(rows).to_csv(FEATURES_DIR / "manifest.csv", index=False)
    return X.shape


def capture_bursts(manifest, gap_seconds=600):
    """PROXY for capture sessions: ids of bursts of same-label samples close in time.

    The dataset supplies no session or capture identifier. Samples of one
    31-class label are sorted by start time and a new burst starts after a gap
    longer than `gap_seconds` (default 10 minutes). Different labels never share
    a burst. This is inferred from timestamps, so it only approximates the
    original capture files; say so wherever it is used. In this dataset most
    classes come from only 1 to 4 bursts, so a split by burst leaves many
    classes with a single group.
    """
    m = manifest.assign(t=manifest["start_time"].astype(float)).sort_values(["label_31", "t"])
    new_burst = (m["label_31"] != m["label_31"].shift()) | (m["t"].diff() > gap_seconds)
    return new_burst.cumsum().reindex(manifest.index).astype(str)


def load_labels(granularity, group_by="burst"):
    """Return (y, groups) for one granularity without loading the feature matrix.

    Same y and groups as load_data; the splits (src/splits.py) only need these.
    """
    granularity = str(granularity)
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")
    if not (FEATURES_DIR / "manifest.csv").exists():
        raise FileNotFoundError(
            f"{FEATURES_DIR} is empty. Run `python -m src.download_data`, then `python -m src.build_features`.")
    manifest = pd.read_csv(FEATURES_DIR / "manifest.csv", dtype=str)
    y = manifest[f"label_{granularity}"]
    if group_by == "burst":
        return y, capture_bursts(manifest)
    if group_by is not None:
        raise ValueError(f"group_by must be None or 'burst', got {group_by!r}")
    if manifest["group"].isna().all():
        warnings.warn("No session identifier in the manifest: groups=None, "
                      "so a session-level split cannot be built.", stacklevel=3)
        return y, None
    return y, manifest["group"]


def load_data(granularity, drop_ip_port=True, group_by="burst"):
    """Return (X, y, groups) for one granularity.

    X: DataFrame of int8 nPrint bits (IP address and port bits removed unless
       drop_ip_port=False; drop_ip_port="ip_only" removes IP addresses but keeps
       ports, the paper's setup). y: Series of class labels. groups: by default the
       capture-burst proxy from capture_bursts(), because the dataset has no
       session identifier (Step 1.3). group_by=None uses the manifest's own
       group column instead (empty for this dataset, so groups=None).
    """
    y, groups = load_labels(granularity, group_by)
    if not (FEATURES_DIR / "X.npy").exists():
        raise FileNotFoundError(
            f"{FEATURES_DIR / 'X.npy'} is missing. Run `python -m src.build_features`.")
    columns = json.loads((FEATURES_DIR / "columns.json").read_text())
    bits = np.load(FEATURES_DIR / "X.npy", mmap_mode="r")
    if drop_ip_port == "ip_only":          # the paper's setup: IP addresses removed, ports kept
        keep = ~features.ip_port_mask(columns, features.IP_FIELDS)
    elif drop_ip_port:
        keep = ~features.ip_port_mask(columns)
    else:
        keep = np.ones(len(columns), bool)
    X = pd.DataFrame(np.asarray(bits[:, keep]), columns=[c for c, k in zip(columns, keep) if k])
    return X, y, groups
