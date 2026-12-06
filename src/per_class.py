"""Per-class recall and confusion matrices from saved test-set predictions (Step 3.2, item 4).

Usage (from the repo root, after the models have run and written results/predictions/):
    python -m src.per_class                           # knn1_p4, rf_p4 and autogluon_p4, all granularities
    python -m src.per_class --models rf_p4 --granularities 7

Writes, with no retraining:
    results/per_class/per_class.csv          one row per (model, granularity, split, label):
                                             recall, precision, f1, support, in_session_eval
    results/per_class/per_class_gap.csv      per (model, granularity, label) for the session
                                             split's eval classes: random recall, session recall,
                                             and their difference (the classes that lose most)
    results/per_class/confusion/{model}_{granularity}_{split}.csv
                                             counts; rows = true label, columns = predicted label

`in_session_eval` marks the classes the session split can score; the random-split rows cover all
classes. Recall is a fraction in [0, 1].
"""
import argparse

import pandas as pd

from src.config import GRANULARITIES, RESULTS_DIR, SPLIT_TYPES
from src.metrics import PREDICTIONS_DIR, evaluate
from src.splits import load_split

OUT_DIR = RESULTS_DIR / "per_class"
DEFAULT_MODELS = ("knn1_p4", "rf_p4", "autogluon_p4")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--granularities", nargs="+", default=list(GRANULARITIES))
    args = parser.parse_args()

    (OUT_DIR / "confusion").mkdir(parents=True, exist_ok=True)
    rows = []
    for model in args.models:
        for gran in args.granularities:
            eval_classes = set(load_split(gran, "session").eval_classes)
            for split in SPLIT_TYPES:
                path = PREDICTIONS_DIR / f"{model}_{gran}_{split}.csv"
                if not path.exists():
                    print(f"skipping {path.name}: not found")
                    continue
                p = pd.read_csv(path, dtype=str, keep_default_na=False)
                m = evaluate(p["y_true"], p["y_pred"])
                m["confusion"].to_csv(OUT_DIR / "confusion" / f"{model}_{gran}_{split}.csv")
                pc = m["per_class"].reset_index()
                pc.insert(0, "split", split)
                pc.insert(0, "granularity", gran)
                pc.insert(0, "model", model)
                pc["in_session_eval"] = pc["label"].isin(eval_classes)
                rows.append(pc)
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(OUT_DIR / "per_class.csv", index=False)

    keys = ["model", "granularity", "label"]
    r = table[table.split == "random"].set_index(keys)["recall"]
    s = table[table.split == "session"].set_index(keys)["recall"]
    gap = pd.DataFrame({"random_recall": r, "session_recall": s}).dropna().reset_index()
    gap["recall_drop"] = gap["random_recall"] - gap["session_recall"]
    gap = gap.sort_values(["model", "granularity", "recall_drop"], ascending=[True, True, False])
    gap.to_csv(OUT_DIR / "per_class_gap.csv", index=False)
    print(f"wrote {len(table)} per-class rows, {len(gap)} gap rows and "
          f"{len(list((OUT_DIR / 'confusion').glob('*.csv')))} confusion matrices to results/per_class")


if __name__ == "__main__":
    main()
