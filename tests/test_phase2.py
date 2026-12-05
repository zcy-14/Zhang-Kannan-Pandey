"""Tests for Phase 2 (random split and metrics).

Synthetic tests always run. The last test checks the real split files and is
skipped unless `python -m src.build_features` and `python -m src.splits` have run.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score

from src import config, data, metrics, splits


# ---------- random split ----------

def test_random_split_is_stratified_disjoint_and_reproducible():
    y = np.repeat(["a", "b", "c"], [400, 80, 20])
    train, test = splits.random_split(y)
    splits.check_split(train, test, len(y))
    assert len(test) == 125
    for c, n in (("a", 400), ("b", 80), ("c", 20)):
        assert (y[test] == c).sum() == pytest.approx(n * config.TEST_SIZE, abs=1)
    again = splits.random_split(y)
    assert np.array_equal(train, again[0]) and np.array_equal(test, again[1])


def test_check_split_catches_overlap_and_gaps():
    with pytest.raises(AssertionError):
        splits.check_split(np.array([0, 1]), np.array([1, 2, 3]), 4)    # sample 1 twice
    with pytest.raises(AssertionError):
        splits.check_split(np.array([0, 1]), np.array([2]), 4)          # sample 3 missing


# ---------- save / load on a synthetic manifest ----------

@pytest.fixture
def toy_features(tmp_path, monkeypatch):
    """A manifest with 3 labels x bursts, written where load_labels looks for it."""
    rows, t, sid = [], 0.0, 0
    bursts = {"video_youtube_youtube": [40, 10], "video_vimeo_vimeo": [30],
              "audio_skype_skype-audio": [20, 20, 20]}
    for label, sizes in bursts.items():
        for n in sizes:
            for _ in range(n):
                cat, app, _ = label.split("_", 2)
                rows.append({"sample_id": sid, "label_7": cat, "label_18": app, "label_31": label,
                             "group": "", "n_packets": 1, "start_time": t})
                sid, t = sid + 1, t + 1
            t += 3600                                            # an hour between bursts
    feats = tmp_path / "features"
    feats.mkdir()
    pd.DataFrame(rows).to_csv(feats / "manifest.csv", index=False)
    monkeypatch.setattr(data, "FEATURES_DIR", feats)
    monkeypatch.setattr(splits, "SPLITS_DIR", tmp_path / "splits")
    return tmp_path


def test_make_and_load_splits(toy_features):
    summary = splits.make_splits()
    assert len(list((toy_features / "splits").glob("*.npz"))) == 3
    s = splits.load_split("31")
    assert len(s.train) + len(s.test) == 140
    # same samples at every granularity
    assert np.array_equal(splits.load_split("7").test, s.test)
    assert np.array_equal(splits.load_split("18").train, s.train)
    row = summary[(summary.granularity == "31") & (summary.label == "video_vimeo_vimeo")].iloc[0]
    assert row.train_samples + row.test_samples == 30 and row.test_samples > 0


def test_load_split_detects_stale_file(toy_features):
    splits.make_splits()
    path = splits.split_path("31")
    f = dict(np.load(path))
    f["n_samples"] = 149                     # file built for a different manifest
    np.savez_compressed(path, **f)
    with pytest.raises(ValueError, match="Rebuild"):
        splits.load_split("31")


# ---------- metrics ----------

def test_majority_baseline_on_balanced_set_scores_one_over_k():
    for k in (2, 7, 31):
        y = np.repeat([f"c{i}" for i in range(k)], 10)
        m = metrics.evaluate(y, np.full(len(y), "c0"))
        assert m["balanced_acc"] == pytest.approx(1 / k)


def test_evaluate_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.choice(list("abcd"), 300, p=[0.6, 0.2, 0.15, 0.05])
    pred = np.where(rng.random(300) < 0.7, y, rng.choice(list("abcde"), 300))   # "e" never true
    m = metrics.evaluate(y, pred)
    assert m["balanced_acc"] == pytest.approx(balanced_accuracy_score(y, pred))
    assert m["macro_f1"] == pytest.approx(f1_score(y, pred, labels=list("abcd"), average="macro"))
    assert list(m["confusion"].columns) == list("abcde")                       # extra predicted class
    assert m["confusion"].to_numpy().sum() == 300
    assert m["per_class"]["support"].tolist() == [(y == c).sum() for c in "abcd"]


def test_evaluate_restricted_to_labels():
    y = np.array(["a", "a", "b", "b", "c", "c"])
    pred = np.array(["a", "b", "b", "b", "a", "a"])
    m = metrics.evaluate(y, pred, labels=["a", "b"])
    assert m["balanced_acc"] == pytest.approx((0.5 + 1.0) / 2)
    assert m["confusion"].index.tolist() == ["a", "b"]
    with pytest.raises(ValueError):
        metrics.evaluate(y, pred, labels=["a", "zzz"])


def test_log_result_writes_header_and_replaces_rows(tmp_path):
    path = tmp_path / "results.csv"
    metrics.log_result("majority", "7", "random", 0.1428, 0.05, 0.01, path=path)
    metrics.log_result("majority", "18", "random", 0.2, 0.06, 0.01, path=path)
    metrics.log_result("majority", "7", "random", 0.15, 0.07, 0.02, notes="rerun", path=path)
    table = pd.read_csv(path, dtype={"granularity": str}, keep_default_na=False)
    assert tuple(table.columns) == config.RESULTS_COLUMNS
    assert len(table) == 2
    assert table.set_index("granularity").loc["7", "balanced_acc"] == 0.15
    with pytest.raises(ValueError):
        metrics.log_result("majority", "7", "bogus", 0, 0, 0, path=path)


def test_save_predictions(tmp_path):
    path = metrics.save_predictions("m", "7", "random", [3, 5], ["a", "b"], ["a", "a"], tmp_path)
    df = pd.read_csv(path)
    assert df.columns.tolist() == ["index", "y_true", "y_pred"] and len(df) == 2


# ---------- real data (skipped if not built) ----------

@pytest.mark.skipif(not all(splits.split_path(g).exists() for g in config.GRANULARITIES)
                    or not (data.FEATURES_DIR / "manifest.csv").exists(),
                    reason="run `python -m src.build_features` and `python -m src.splits` first")
def test_real_splits():
    for gran in config.GRANULARITIES:
        s = splits.load_split(gran)                              # load_split checks coverage and overlap
        y = data.load_labels(gran)[0].to_numpy()
        assert len(s.test) / len(y) == pytest.approx(config.TEST_SIZE, abs=0.001)
        assert set(y[s.test]) == set(y[s.train]) == set(y)       # every class on both sides
