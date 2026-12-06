"""Step 4.3: which nPrint bits the random forest uses.

Usage (from the repo root, after src.build_features and src.splits):
    python -m src.importance                    # 7, 18 and 31 classes, about a minute each
    python -m src.importance --granularities 7

Refits the headline random forest (rf_p4: first 4 packets, IP addresses and ports dropped,
the settings in src/models.py) on the random split's train indices, checks that it reproduces
the logged rf_p4 score, and sums the impurity-based importances (scikit-learn's
feature_importances_, which add up to 1) over the bits of each header field and over the bits
of each packet position. Column names are p{packet}_{field}_{bit}, e.g. p0_tcp_flags_3.

Impurity importance is fast but known to favour features with many distinct split points; here
every column is a bit with at most three values (-1, 0, 1), which limits that bias. Read the
numbers as "where the trees split", not as causal effects.

Writes results/importance/importance.csv (one row per granularity and column),
results/importance/by_field.csv, results/importance/by_packet.csv and figures/importance.png.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.analysis import TEXT, _style, load_results
from src.config import FIGURES_DIR, GRANULARITIES, RESULTS_DIR
from src.data import load_data
from src.metrics import evaluate
from src.models import RF_PARAMS
from src.splits import load_split

OUT_DIR = RESULTS_DIR / "importance"
N_PACKETS = 4
# Ordinal blue ramp (dataviz reference palette, steps 250 / 450 / 650): darker = more classes.
GRAN_COLORS = {"7": "#84b9f3", "18": "#257de0", "31": "#0f4a96"}


def split_column(col):
    """'p0_tcp_flags_3' -> (0, 'tcp_flags')."""
    parts = col.split("_")
    return int(parts[0][1:]), "_".join(parts[1:-1])


def fit_importances(granularity, n_packets=N_PACKETS):
    """Fit rf_p4 on the random split; return (importance Series by column, test balanced acc)."""
    X, y, _ = load_data(granularity)
    X = X[[c for c in X.columns if split_column(c)[0] < n_packets]]
    s = load_split(granularity, "random")
    y = np.asarray(y)
    model = RandomForestClassifier(**RF_PARAMS).fit(X.to_numpy()[s.train], y[s.train])
    ba = evaluate(y[s.test], model.predict(X.to_numpy()[s.test]))["balanced_acc"]
    return pd.Series(model.feature_importances_, index=X.columns), ba


def aggregate(imp):
    """Sum a by-column importance Series over header fields and over packet positions."""
    keys = [split_column(c) for c in imp.index]
    by_field = imp.groupby([k[1] for k in keys]).sum().sort_values(ascending=False)
    by_packet = imp.groupby([k[0] for k in keys]).sum().sort_index()
    return by_field, by_packet


def plot_importance(by_field, by_packet, path=FIGURES_DIR / "importance.png", top=15):
    """Left: importance summed by header field (top fields by mean over granularities).
    Right: importance summed by packet position. One bar per granularity."""
    _style()
    grans = list(by_field.columns)
    fields = by_field.mean(axis=1).sort_values(ascending=False).index[:top][::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 0.28 * top + 1.6),
                                 gridspec_kw={"width_ratios": [1.6, 1]})
    h = 0.8 / len(grans)
    yy = np.arange(len(fields))
    for i, g in enumerate(grans):
        a1.barh(yy + (i - 1) * h, by_field.loc[fields, g], h * 0.9, color=GRAN_COLORS[g],
                label=f"{g} classes")
    a1.set_yticks(yy, fields)
    a1.set_xlabel("Share of total importance")
    a1.set_title(f"By header field (top {top})", fontsize=10, color=TEXT, loc="left")
    a1.grid(axis="y", visible=False)
    xx = np.arange(len(by_packet))
    for i, g in enumerate(grans):
        a2.bar(xx + (i - 1) * h, by_packet[g], h * 0.9, color=GRAN_COLORS[g], label=f"{g} classes")
    a2.set_xticks(xx, [f"packet {p + 1}" for p in by_packet.index])
    a2.set_ylabel("Share of total importance")
    a2.set_title("By packet position", fontsize=10, color=TEXT, loc="left")
    a2.grid(axis="x", visible=False)
    a2.legend(loc="upper right")
    fig.suptitle("Random forest (rf_p4, random split): where the trees split", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--granularities", nargs="+", default=list(GRANULARITIES))
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logged = load_results().set_index(["model", "granularity", "split"])["balanced_acc"]

    cols, fields, packets = [], {}, {}
    for gran in args.granularities:
        imp, ba = fit_importances(gran)
        ref = logged.get(("rf_p4", gran, "random"), np.nan)
        print(f"{gran}-class: refit BA {ba:.4f}, logged rf_p4 BA {ref:.4f}")
        if abs(ba - ref) > 0.01:
            print("  warning: refit differs from the logged score by more than 0.01")
        cols.append(pd.DataFrame({"granularity": gran, "column": imp.index, "importance": imp.values}))
        fields[gran], packets[gran] = aggregate(imp)
    pd.concat(cols).to_csv(OUT_DIR / "importance.csv", index=False)
    by_field = pd.DataFrame(fields).fillna(0.0)
    by_field = by_field.loc[by_field.mean(axis=1).sort_values(ascending=False).index]
    by_packet = pd.DataFrame(packets).fillna(0.0)
    by_field.rename_axis("field").to_csv(OUT_DIR / "by_field.csv")
    by_packet.rename_axis("packet").to_csv(OUT_DIR / "by_packet.csv")
    print(by_field.round(3).head(15).to_string())
    print(by_packet.round(3).to_string())
    print("wrote", plot_importance(by_field, by_packet))


if __name__ == "__main__":
    main()
