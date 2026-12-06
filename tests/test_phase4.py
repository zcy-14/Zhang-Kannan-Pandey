"""Tests for Phase 4 (analysis helpers and the 1-nearest-neighbour model).

All tests use synthetic data, so they run without the dataset.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score

from src.analysis import bootstrap_ba
from src.importance import aggregate, split_column
from src.models import HammingOneNN


def test_hamming_one_nn_matches_brute_force():
    rng = np.random.default_rng(0)
    X_train = rng.choice([-1, 0, 1], size=(60, 12)).astype(np.int8)
    X_train[:, 3] = 1                                  # constant column: dropped inside fit
    y_train = rng.choice(["a", "b", "c"], size=60)
    X_test = rng.choice([-1, 0, 1], size=(25, 12)).astype(np.int8)
    model = HammingOneNN(chunk=7).fit(X_train, y_train)
    pred = model.predict(X_test)
    dist = (X_test[:, None, :] != X_train[None, :, :]).sum(axis=2)   # 25 x 60
    expected_nn = dist.argmin(axis=1)                  # ties: lowest index, as in the model
    assert np.array_equal(model.neighbour_, expected_nn)
    assert np.array_equal(model.distance_, dist.min(axis=1))
    assert np.array_equal(pred, y_train[expected_nn])


def test_hamming_one_nn_finds_exact_copy():
    X = np.array([[0, 1, -1], [1, 1, 1], [-1, -1, 0]], dtype=np.int8)
    model = HammingOneNN().fit(X, np.array(["x", "y", "z"]))
    assert list(model.predict(X)) == ["x", "y", "z"]
    assert list(model.distance_) == [0, 0, 0]


def test_bootstrap_ba_is_centred_on_balanced_accuracy():
    rng = np.random.default_rng(1)
    y_true = rng.choice(["a", "b", "c"], size=500, p=[0.7, 0.2, 0.1])
    y_pred = np.where(rng.random(500) < 0.6, y_true, "a")
    draws = bootstrap_ba(y_true, y_pred, n_boot=4000)
    assert draws.mean() == pytest.approx(balanced_accuracy_score(y_true, y_pred), abs=0.005)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    assert lo < balanced_accuracy_score(y_true, y_pred) < hi


def test_bootstrap_ba_restricted_labels():
    y_true = np.array(["a"] * 10 + ["b"] * 10 + ["c"] * 10)
    y_pred = np.array(["a"] * 10 + ["a"] * 10 + ["c"] * 10)   # b always wrong
    draws = bootstrap_ba(y_true, y_pred, labels=["a", "b"], n_boot=50)
    assert np.allclose(draws, 0.5)                              # recalls 1 and 0, no variance


def test_importance_aggregation():
    assert split_column("p0_tcp_flags_3") == (0, "tcp_flags")
    assert split_column("p3_ipv4_ttl_7") == (3, "ipv4_ttl")
    imp = pd.Series({"p0_tcp_flags_0": 0.2, "p0_tcp_flags_1": 0.1, "p1_tcp_flags_0": 0.3,
                     "p1_ipv4_ttl_0": 0.4})
    by_field, by_packet = aggregate(imp)
    assert by_field.to_dict() == pytest.approx({"tcp_flags": 0.6, "ipv4_ttl": 0.4})
    assert by_packet.to_dict() == pytest.approx({0: 0.3, 1: 0.7})
