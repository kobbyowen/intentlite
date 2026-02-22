import numpy as np
import pytest

from intentlite.calibration import fit_temperature, softmax
from intentlite.metrics import expected_calibration_error


def test_softmax_rows_sum_to_one_and_temperature_flattens():
    logits = np.array([[2.0, 1.0, 0.0]])
    p1, p3 = softmax(logits), softmax(logits, temperature=3.0)
    np.testing.assert_allclose(p1.sum(1), 1.0)
    assert p3.max() < p1.max()
    assert p3.argmax() == p1.argmax()


def test_fit_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    n, k = 4000, 5
    true_logits = rng.normal(size=(n, k)) * 1.5
    labels = np.array([rng.choice(k, p=p) for p in softmax(true_logits)])
    overconfident = true_logits * 4.0  # a model that is 4x too sharp

    t = fit_temperature(overconfident, labels)
    assert t == pytest.approx(4.0, rel=0.15)
    before = expected_calibration_error(softmax(overconfident), labels)
    after = expected_calibration_error(softmax(overconfident, t), labels)
    assert after < before
