"""Phase 4 analysis: core table, confidence intervals, plots and the duplicate check.

Usage (from the repo root):
    python -m src.analysis              # every table and figure below
    python -m src.analysis --no-data    # skip the duplicate check (the only part that needs X)

Everything except `duplicate_overlap` reads saved results (results/results.csv,
results/predictions/, results/per_class/) plus the split files in splits/ (rebuilt in seconds by
`python -m src.splits`), so the report's tables and figures need no retraining. Each function returns one
table or draws one figure, so a notebook section can call it in a single line.

Outputs:
    results/analysis/core_table.csv       random (all classes), random (matched classes) and
                                          session scores per model and granularity, with
                                          bootstrap 95% intervals and the gap
    results/analysis/ablation.csv         IP/port and packet-count variants of the random forest
    results/analysis/duplicates.csv       test rows whose exact feature vector is also in train
    results/analysis/id_fields.csv        the core table for rf_p4 vs rf_noid_p4 (ID fields dropped)
    results/analysis/nn_distance.csv      nearest-neighbour distance summary (+ _rows.csv per test row)
    figures/gap.png                       grouped bars, random vs session, one panel per model
    figures/id_fields.png                 the same for the random forest with and without ID fields
    figures/nn_distance.png               distance from each test row to its nearest training row
    figures/class_counts.png              samples per class at 7, 18 and 31 classes
    figures/per_class_gap.png             per-class recall, random vs session (dumbbells)
    figures/confusion_{model}_{gran}.png  row-normalised confusion matrices, both splits

Scores are fractions; the leaderboard numbers in src/config.py are percentages.
"""
import argparse
import hashlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, GRANULARITIES, LEADERBOARD_BA, RESULTS_CSV, RESULTS_DIR, SEED
from src.metrics import PREDICTIONS_DIR
from src.splits import load_split

OUT_DIR = RESULTS_DIR / "analysis"
NN_ROWS_CSV = OUT_DIR / "nn_distance_rows.csv"

HEADLINE_MODELS = ("majority", "knn1_p4", "rf_p4", "autogluon_p4")
MODEL_NAMES = {"majority": "Majority class", "knn1_p4": "1-nearest neighbour", "rf_p4": "Random forest", "autogluon_p4": "AutoGluon",
               "rf_ports_p4": "RF, ports kept", "rf_ip_port_p4": "RF, IPs and ports kept",
               "rf_noid_p4": "RF, no ID fields", "rf_p10": "RF, 10 packets"}
# The paper's 7-class 81.9 adds 10 payload bytes per packet; with headers only (our setup) it is 76.1.
PAPER_HEADERS_ONLY = {"7": 76.1, "18": LEADERBOARD_BA["18"], "31": LEADERBOARD_BA["31"]}

# Plot style: the dataviz skill's reference palette (validated: blue, orange, aqua in this order).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style():
    plt.rcParams.update({
        "font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


# ---------------------------------------------------------------- tables

def load_results(path=RESULTS_CSV):
    """results/results.csv as a DataFrame with granularity as a string."""
    return pd.read_csv(path, dtype={"granularity": str}, keep_default_na=False)


def load_predictions(model, granularity, split):
    """Saved test-set predictions: columns index, y_true, y_pred."""
    path = PREDICTIONS_DIR / f"{model}_{granularity}_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the model first (src.models or "
                                "src.autogluon_models) to write its predictions")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def bootstrap_ba(y_true, y_pred, labels=None, n_boot=2000, seed=SEED):
    """Bootstrap draws of balanced accuracy, resampling test rows within each true class.

    Resampling within class keeps every class's support fixed, so no class drops out of a
    draw. A class's resampled hit count is then Binomial(support, recall), which is what we
    draw. This covers test-set sampling only: not the training seed, and not the clustering
    of test rows into a few capture bursts, so the intervals are a lower bound on the real
    uncertainty (most of all for the session split).
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.unique(y_true) if labels is None else np.asarray(labels)
    rng = np.random.default_rng(seed)
    recalls = []
    for c in labels:
        rows = y_true == c
        n = int(rows.sum())
        p = float((y_pred[rows] == c).mean())
        recalls.append(rng.binomial(n, p, size=n_boot) / n)
    return np.mean(recalls, axis=0)


def _ci(draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def core_table(models=HEADLINE_MODELS, n_boot=2000):
    """The report's core table: one row per (granularity, model).

    Columns: balanced accuracy (ba) and macro-F1 (f1) on the random split over all classes,
    on the random split over the session split's eval classes (matched), and on the session
    split; 95% bootstrap intervals for the three balanced accuracies and for the gap
    (matched minus session; the two test sets are bootstrapped independently); the session
    test size and number of scored classes; and the paper's headers-only number (percent).
    """
    res = load_results().set_index(["model", "granularity", "split"])
    rows = []
    for gran in GRANULARITIES:
        session = load_split(gran, "session")
        eval_classes = list(session.eval_classes)
        for model in models:
            r = {"granularity": gran, "model": model}
            for col, name, split in [("random_all", model, "random"),
                                     ("random_matched", f"{model}_matched", "random"),
                                     ("session", model, "session")]:
                r[f"{col}_ba"] = res.loc[(name, gran, split), "balanced_acc"]
                r[f"{col}_f1"] = res.loc[(name, gran, split), "macro_f1"]
            draws = {}
            for col, split, labels in [("random_all", "random", None),
                                       ("random_matched", "random", eval_classes),
                                       ("session", "session", None)]:
                p = load_predictions(model, gran, split)
                draws[col] = bootstrap_ba(p.y_true, p.y_pred, labels, n_boot)
                r[f"{col}_ba_lo"], r[f"{col}_ba_hi"] = _ci(draws[col])
                # The bootstrap's point estimate must equal the logged score.
                assert abs(np.mean(draws[col]) - r[f"{col}_ba"]) < 0.02, (model, gran, col)
            r["gap_ba"] = r["random_matched_ba"] - r["session_ba"]
            r["gap_ba_lo"], r["gap_ba_hi"] = _ci(draws["random_matched"] - draws["session"])
            r["session_test_n"] = len(session.test)
            r["session_classes"] = len(eval_classes)
            r["paper_ba_pct"] = PAPER_HEADERS_ONLY[gran]
            rows.append(r)
    return pd.DataFrame(rows)


def format_core_table(table):
    """Core table as Markdown-ready strings: 'BA [lo, hi] / F1', in percent."""
    def cell(r, col):
        return (f"{100 * r[col + '_ba']:.1f} [{100 * r[col + '_ba_lo']:.1f}, "
                f"{100 * r[col + '_ba_hi']:.1f}] / {100 * r[col + '_f1']:.1f}")
    out = pd.DataFrame({
        "Classes": table.granularity,
        "Model": table.model.map(MODEL_NAMES),
        "Random, all classes": [cell(r, "random_all") for _, r in table.iterrows()],
        "Random, matched classes": [cell(r, "random_matched") for _, r in table.iterrows()],
        "Session": [cell(r, "session") for _, r in table.iterrows()],
        "Gap (BA)": [f"{100 * r.gap_ba:.1f} [{100 * r.gap_ba_lo:.1f}, {100 * r.gap_ba_hi:.1f}]"
                     for _, r in table.iterrows()],
        "Paper (BA)": table.paper_ba_pct.map("{:.1f}".format),
    })
    return out


def ablation_table(variants=("rf_p4", "rf_ports_p4", "rf_ip_port_p4", "rf_noid_p4", "rf_p10")):
    """Random-forest variants on both splits: balanced accuracy and macro-F1.

    rf_p4: IPs and ports dropped, 4 packets (the headline setting). rf_ports_p4: ports kept
    (the paper's setup). rf_ip_port_p4: IPs and ports kept (the host leak). rf_noid_p4: also
    without the per-packet identifier fields (src.models.ID_FIELDS). rf_p10: all 10
    packets. Variants that have not been run are left out.
    """
    res = load_results()
    rows = []
    for model in variants:
        for gran in GRANULARITIES:
            r = {"model": model, "granularity": gran}
            for col, name, split in [("random_all", model, "random"),
                                     ("random_matched", f"{model}_matched", "random"),
                                     ("session", model, "session")]:
                hit = res[(res.model == name) & (res.granularity == gran) & (res.split == split)]
                r[f"{col}_ba"] = hit.balanced_acc.iloc[0] if len(hit) else np.nan
                r[f"{col}_f1"] = hit.macro_f1.iloc[0] if len(hit) else np.nan
            if not np.isnan(r["random_all_ba"]):
                r["gap_ba"] = r["random_matched_ba"] - r["session_ba"]
                rows.append(r)
    return pd.DataFrame(rows)


def duplicate_overlap(n_packets=4, drop_ip_port=True):
    """Share of test rows whose exact feature vector also occurs in train, per split.

    Uses the features the headline models see (first `n_packets` packets, IPs and ports
    dropped). Columns: split, test rows, share with an identical train vector, and share
    with an identical train vector that carries the same 31-class label. On this data both
    shares are under 1%: per-packet fields such as the IP ID, checksums and TCP sequence
    numbers make almost every vector unique, so exact copies are not how the random split
    leaks. `nearest_neighbour_distance` measures closeness instead. Needs the built dataset.
    """
    from src.data import load_data
    X, y, _ = load_data("31", drop_ip_port=drop_ip_port)
    X = X[[c for c in X.columns if int(c.split("_")[0][1:]) < n_packets]].to_numpy()
    X = np.ascontiguousarray(X)
    keys = np.array([hashlib.blake2b(row.tobytes(), digest_size=8).hexdigest() for row in X])
    y = np.asarray(y)
    rows = []
    for split in ("random", "session"):
        s = load_split("31", split)
        train_keys = set(keys[s.train])
        train_pairs = set(zip(keys[s.train], y[s.train]))
        in_train = np.array([k in train_keys for k in keys[s.test]])
        same_label = np.array([(k, c) in train_pairs for k, c in zip(keys[s.test], y[s.test])])
        rows.append({"split": split, "test_rows": len(s.test),
                     "distinct_test_vectors": len(set(keys[s.test])),
                     "share_in_train": in_train.mean(),
                     "share_in_train_same_label": same_label.mean()})
    return pd.DataFrame(rows)


def nearest_neighbour_distance(n_packets=4):
    """How close each test sample is to its nearest training sample, per split.

    Fits the Hamming 1-nearest-neighbour model (src.models.HammingOneNN) on the 31-class
    labels with the headline features (first `n_packets` packets, IPs and ports dropped) and
    returns, per split, the test-row distances (number of differing positions) and whether the
    nearest training row has the same 31-class label. Returns (summary DataFrame, distances
    DataFrame with columns split, distance, same_label). If random-split test rows sit much
    closer to a same-label training row than session-split test rows do, the random split's
    score rests on near neighbours from the same capture. Takes a few minutes; needs the data.
    """
    from src.data import load_data
    from src.models import HammingOneNN
    X, y, _ = load_data("31")
    X = X[[c for c in X.columns if int(c.split("_")[0][1:]) < n_packets]].to_numpy()
    y = np.asarray(y)
    rows, dists = [], []
    for split in ("random", "session"):
        s = load_split("31", split)
        model = HammingOneNN().fit(X[s.train], y[s.train])
        same = model.predict(X[s.test]) == y[s.test]
        d = model.distance_
        dists.append(pd.DataFrame({"split": split, "distance": d, "same_label": same}))
        rows.append({"split": split, "test_rows": len(d), "median_distance": float(np.median(d)),
                     "share_within_10": float((d <= 10).mean()),
                     "share_within_50": float((d <= 50).mean()),
                     "nn_same_label": float(same.mean())})
    return pd.DataFrame(rows), pd.concat(dists, ignore_index=True)


def plot_nn_distance(dists, path=FIGURES_DIR / "nn_distance.png"):
    """Cumulative share of test rows by distance to their nearest training row, per split."""
    _style()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for split, color, label in [("random", BLUE, "Random split"), ("session", ORANGE, "Session split")]:
        d = np.sort(dists.loc[dists.split == split, "distance"].to_numpy())
        ax.plot(d, np.arange(1, len(d) + 1) / len(d), color=color, linewidth=2, label=label)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel("Differing bits to the nearest training sample (symlog scale)")
    ax.set_ylabel("Share of test samples")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    ax.set_title("How far is each test sample from the training set?", fontsize=10,
                 color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def load_nn_distances():
    """The per-test-row distances saved by `python -m src.analysis` (columns split, distance,
    same_label), so the distance figure can be redrawn without refitting the 1-NN model."""
    if not NN_ROWS_CSV.exists():
        raise FileNotFoundError(f"{NN_ROWS_CSV} not found; run `python -m src.analysis` first")
    return pd.read_csv(NN_ROWS_CSV)


# ---------------------------------------------------------------- figures

def plot_class_counts(path=FIGURES_DIR / "class_counts.png"):
    """Samples per class at 7, 18 and 31 classes, log scale (Figure 1 of the report).
    31-class labels are shown by their last part (e.g. skype-audio). Needs the manifest."""
    from src.data import load_labels
    _style()
    counts = {g: load_labels(g)[0].value_counts() for g in GRANULARITIES}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), gridspec_kw={"width_ratios": [7, 18, 31]})
    for ax, gran in zip(axes, GRANULARITIES):
        c = counts[gran].sort_values()
        names = [n.split("_")[-1] if gran == "31" else n for n in c.index]
        yy = np.arange(len(c))
        ax.barh(yy, c.values, 0.7, color=BLUE)
        for y_, v in zip(yy, c.values):
            ax.annotate(f"{v:,}", (v, y_), xytext=(2, 0), textcoords="offset points",
                        va="center", fontsize=6, color=TEXT_2)
        ax.set_xscale("log")
        ax.set_xlim(1, c.max() * 8)
        ax.set_yticks(yy, names, fontsize=7)
        ax.set_xlabel("Samples (log scale)")
        ax.set_title(f"{gran} classes", fontsize=10, color=TEXT)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Class sizes in netML Non-VPN ({sum(counts['7']):,} samples)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _bar_labels(ax, bars, values):
    for b, v in zip(bars, values):
        ax.annotate(f"{100 * v:.0f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7, color=TEXT_2)


def plot_gap(table, path=FIGURES_DIR / "gap.png"):
    """Grouped bars: x = granularity, bars = random (all), random (matched), session;
    one panel per model; error bars are the bootstrap 95% intervals; a black tick marks
    the paper's headers-only balanced accuracy."""
    _style()
    models = list(dict.fromkeys(table.model))
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.2), sharey=True)
    series = [("random_all", "Random split, all classes", BLUE),
              ("random_matched", "Random split, matched classes", AQUA),
              ("session", "Session split", ORANGE)]
    width = 0.26
    x = np.arange(len(GRANULARITIES))
    for ax, model in zip(np.atleast_1d(axes), models):
        t = table[table.model == model].set_index("granularity").loc[list(GRANULARITIES)]
        for i, (col, label, color) in enumerate(series):
            vals = t[f"{col}_ba"].to_numpy()
            err = np.clip(np.vstack([vals - t[f"{col}_ba_lo"], t[f"{col}_ba_hi"] - vals]), 0, None)
            bars = ax.bar(x + (i - 1) * width, vals, width * 0.9, color=color, label=label,
                          yerr=err, error_kw=dict(ecolor=TEXT_2, elinewidth=0.8, capsize=0))
            _bar_labels(ax, bars, vals)
        if model != "majority":
            ax.hlines(t.paper_ba_pct / 100, x - 1.5 * width, x + 1.5 * width, color=TEXT,
                      linewidth=1.2, label="Paper, headers only")
        ax.set_title(MODEL_NAMES.get(model, model), fontsize=10, color=TEXT)
        ax.set_xticks(x, [f"{g} classes" for g in GRANULARITIES])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1)
    np.atleast_1d(axes)[0].set_ylabel("Balanced accuracy")
    handles, labels = np.atleast_1d(axes)[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_per_class_gap(model="autogluon_p4", path=FIGURES_DIR / "per_class_gap.png"):
    """Dumbbells per session-evaluable class: recall on the random split (blue) and on the
    session split (orange), one panel per granularity, classes sorted by the drop."""
    _style()
    gap = pd.read_csv(RESULTS_DIR / "per_class" / "per_class_gap.csv", dtype={"granularity": str})
    gap = gap[gap.model == model]
    sizes = [len(gap[gap.granularity == g]) for g in GRANULARITIES]
    fig, axes = plt.subplots(len(GRANULARITIES), 1, figsize=(6.2, 0.22 * sum(sizes) + 2.2),
                             gridspec_kw={"height_ratios": sizes}, sharex=True)
    for ax, gran in zip(axes, GRANULARITIES):
        g = gap[gap.granularity == gran].sort_values("recall_drop")
        yy = np.arange(len(g))
        ax.hlines(yy, g.session_recall, g.random_recall, color=GRID, linewidth=2)
        ax.scatter(g.random_recall, yy, s=28, color=BLUE, edgecolor="white", linewidth=1,
                   zorder=3, label="Random split")
        ax.scatter(g.session_recall, yy, s=28, color=ORANGE, edgecolor="white", linewidth=1,
                   zorder=3, label="Session split")
        ax.set_yticks(yy, g.label, fontsize=7)
        ax.set_title(f"{gran} classes", fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-0.02, 1.02)
    axes[-1].set_xlabel("Recall")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=2)
    fig.suptitle(f"Per-class recall, {MODEL_NAMES.get(model, model)} "
                 "(classes the session split can score)", fontsize=10, y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_confusion(model="autogluon_p4", granularity="18", path=None):
    """Row-normalised confusion matrices on both splits, side by side. Rows are the session
    split's eval classes (so the two panels show the same true classes); columns are every
    class either model predicted for those rows. Cells show the share of the row."""
    _style()
    path = path or FIGURES_DIR / f"confusion_{model}_{granularity}.png"
    eval_classes = list(load_split(granularity, "session").eval_classes)
    mats = {}
    for split in ("random", "session"):
        p = load_predictions(model, granularity, split)
        p = p[p.y_true.isin(eval_classes)]
        mats[split] = pd.crosstab(p.y_true, p.y_pred)
    cols = eval_classes + sorted(set().union(*[m.columns for m in mats.values()]) - set(eval_classes))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    n_r, n_c = len(eval_classes), len(cols)
    fig, axes = plt.subplots(1, 2, figsize=(2 * (0.32 * n_c + 1.6), 0.32 * n_r + 1.8), sharey=True)
    for ax, split in zip(axes, ("random", "session")):
        m = mats[split].reindex(index=eval_classes, columns=cols, fill_value=0)
        support = m.sum(axis=1)
        share = m.div(support, axis=0).to_numpy()
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(n_r):
            for j in range(n_c):
                if share[i, j] >= 0.05:
                    ax.text(j, i, f"{100 * share[i, j]:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if share[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(n_c), cols, rotation=90, fontsize=7)
        ax.set_yticks(range(n_r), [f"{c} (n={support[c]})" for c in eval_classes], fontsize=7)
        ax.grid(False)
        ax.set_title(f"{split.capitalize()} split", fontsize=9, color=TEXT)
        ax.set_xlabel("Predicted label")
    axes[0].set_ylabel("True label")
    fig.suptitle(f"{MODEL_NAMES.get(model, model)}, {granularity} classes: share of each true "
                 "class predicted as each label (%)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-data", action="store_true",
                        help="skip the duplicate check, which needs the built dataset")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    table = core_table()
    table.to_csv(OUT_DIR / "core_table.csv", index=False)
    print(format_core_table(table).to_string(index=False))
    abl = ablation_table()
    abl.to_csv(OUT_DIR / "ablation.csv", index=False)
    print(abl.round(3).to_string(index=False))
    ids = core_table(models=("rf_p4", "rf_noid_p4"))
    ids.to_csv(OUT_DIR / "id_fields.csv", index=False)
    print(format_core_table(ids).to_string(index=False))
    for p in (plot_gap(table), plot_gap(ids, FIGURES_DIR / "id_fields.png"), plot_per_class_gap(),
              plot_confusion("autogluon_p4", "18"), plot_confusion("rf_p4", "18")):
        print("wrote", p)
    if not args.no_data:
        dup = duplicate_overlap()
        dup.to_csv(OUT_DIR / "duplicates.csv", index=False)
        print(dup.round(3).to_string(index=False))
        nn, dists = nearest_neighbour_distance()
        nn.to_csv(OUT_DIR / "nn_distance.csv", index=False)
        dists.to_csv(NN_ROWS_CSV, index=False)
        print(nn.round(3).to_string(index=False))
        print("wrote", plot_nn_distance(dists))
        print("wrote", plot_class_counts())


if __name__ == "__main__":
    main()
