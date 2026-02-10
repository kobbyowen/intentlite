import numpy as np
import pytest

from intentlite.data import stratified_split
from intentlite.metrics import classification_metrics, expected_calibration_error


def test_stratified_split_covers_every_class_without_overlap():
    labels = np.repeat(np.arange(5), [10, 20, 3, 7, 50])
    train, valid = stratified_split(labels, valid_fraction=0.1, seed=0)
    assert set(labels[valid]) == set(range(5))
    assert len(np.intersect1d(train, valid)) == 0
    assert len(train) + len(valid) == len(labels)


def test_stratified_split_is_deterministic():
    labels = np.repeat(np.arange(3), 30)
    a = stratified_split(labels, 0.2, seed=1)
    b = stratified_split(labels, 0.2, seed=1)
    np.testing.assert_array_equal(a[1], b[1])


def test_classification_metrics():
    m = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_ece_zero_for_perfectly_calibrated_confident_model():
    probs = np.eye(3)[[0, 1, 2, 0]]
    assert expected_calibration_error(probs, np.array([0, 1, 2, 0])) == pytest.approx(0.0)


def test_ece_detects_overconfidence():
    probs = np.array([[0.99, 0.01]] * 10)
    labels = np.array([0] * 5 + [1] * 5)  # 50% accurate at 99% confidence
    assert expected_calibration_error(probs, labels) == pytest.approx(0.49)
