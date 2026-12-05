"""Metrics and results logging (Step 2.3).

    from src.metrics import evaluate, log_result, save_predictions
    m = evaluate(y_test, y_pred)                       # balanced_acc, macro_f1, per_class, confusion
    log_result("rf", "7", "session", m["balanced_acc"], m["macro_f1"], seconds)
    save_predictions("rf", "7", "session", s.test, y_test, y_pred)

Scores are fractions in [0, 1] (scikit-learn's convention); the leaderboard
numbers in src/config.py are percentages, so multiply by 100 to compare.

Which classes count: by default the classes present in y_true. A class that is
only predicted (for example a session-split "train only" class, see
src/splits.py) adds no row to the average, but predicting it is still an error
for the true class. Pass `labels` to score a subset, for example the random
split restricted to the session split's eval_classes, so that the
random-vs-session gap compares the same classes.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import GRANULARITIES, RESULTS_COLUMNS, RESULTS_CSV, RESULTS_DIR, SPLIT_TYPES

PREDICTIONS_DIR = RESULTS_DIR / "predictions"


def evaluate(y_true, y_pred, labels=None):
    """Return {"balanced_acc", "macro_f1", "per_class", "confusion", "labels"}.

    balanced_acc: mean recall over `labels` (equals sklearn's balanced_accuracy_score
        when labels=None). macro_f1: mean F1 over `labels`.
    per_class: DataFrame indexed by label with recall, precision, f1 and support.
    confusion: DataFrame of counts, rows = true label (in `labels`), columns = predicted
        label (`labels` first, then any other predicted classes).
    labels: if given, only samples whose true label is in `labels` are scored.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} items but y_pred has {len(y_pred)}")
    if labels is None:
        labels = np.unique(y_true)
    else:
        labels = np.asarray(labels)
        keep = np.isin(y_true, labels)
        y_true, y_pred = y_true[keep], y_pred[keep]
        missing = np.setdiff1d(labels, y_true)
        if len(missing):
            raise ValueError(f"no test samples for labels {list(missing)}")
    extra = np.setdiff1d(np.unique(y_pred), labels)
    confusion = (pd.crosstab(pd.Series(y_true, name="true"), pd.Series(y_pred, name="predicted"))
                 .reindex(index=labels, columns=np.concatenate([labels, extra]), fill_value=0))
    support = confusion.sum(axis=1)
    hits = pd.Series(np.diag(confusion.loc[labels, labels]), index=labels)
    predicted = confusion[labels].sum(axis=0)
    recall = hits / support
    precision = (hits / predicted.where(predicted > 0)).fillna(0.0)
    f1 = pd.Series(f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0), index=labels)
    per_class = pd.DataFrame({"recall": recall, "precision": precision, "f1": f1, "support": support})
    per_class.index.name = "label"
    return {"balanced_acc": float(recall.mean()), "macro_f1": float(f1.mean()),
            "per_class": per_class, "confusion": confusion, "labels": list(labels)}


def log_result(model, granularity, split, balanced_acc, macro_f1, seconds, notes="", path=None):
    """Write one row to results/results.csv, replacing any earlier row for the same
    (model, granularity, split), so re-running a notebook does not duplicate rows.
    Give variants distinct model names (e.g. "rf_with_ip_port") to keep both."""
    path = RESULTS_CSV if path is None else path
    granularity = str(granularity)
    if granularity not in GRANULARITIES or split not in SPLIT_TYPES:
        raise ValueError(f"need granularity in {GRANULARITIES} and split in {SPLIT_TYPES}")
    row = dict(zip(RESULTS_COLUMNS, (model, granularity, split, float(balanced_acc),
                                     float(macro_f1), float(seconds), notes)))
    if path.exists():
        old = pd.read_csv(path, dtype={"granularity": str}, keep_default_na=False)
        same = ((old["model"] == model) & (old["granularity"] == granularity)
                & (old["split"] == split))
        table = pd.concat([old[~same], pd.DataFrame([row])], ignore_index=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame([row], columns=RESULTS_COLUMNS)
    table[list(RESULTS_COLUMNS)].to_csv(path, index=False)
    return row


def save_predictions(model, granularity, split, test_idx, y_true, y_pred, directory=None):
    """Save test-set predictions to results/predictions/{model}_{granularity}_{split}.csv.

    With these, any metric (per-class recall, confusion matrices, scores restricted
    to a class subset) can be recomputed in Phase 4 without retraining.
    """
    directory = PREDICTIONS_DIR if directory is None else directory
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{model}_{granularity}_{split}.csv"
    pd.DataFrame({"index": np.asarray(test_idx), "y_true": np.asarray(y_true),
                  "y_pred": np.asarray(y_pred)}).to_csv(path, index=False)
    return path
