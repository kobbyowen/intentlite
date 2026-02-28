"""End-to-end export test on a tiny randomly initialised BERT (runs offline in seconds)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("onnxruntime")

from intentlite.export import check_parity  # noqa: E402
from intentlite.inference import IntentClassifier  # noqa: E402

TEXTS = ["my card has not arrived", "how do i top up", "refund pending", "what is the transfer"]


def test_onnx_matches_pytorch(tiny_model_dir, bundle):
    report = check_parity(tiny_model_dir, bundle, TEXTS, np.array([0, 1, 2, 0]))
    assert report["fp32_max_abs_logit_diff"] < 1e-4
    assert report["fp32_prediction_agreement"] == 1.0


def test_dynamic_batch_and_sequence_lengths(bundle):
    clf = IntentClassifier(bundle, quantized=True)
    assert clf.logits(["card"]).shape == (1, 3)
    assert clf.logits(TEXTS * 5).shape == (20, 3)


def test_quantized_model_is_smaller(bundle):
    assert (bundle / "model.int8.onnx").stat().st_size < (bundle / "model.onnx").stat().st_size


def test_predictions_are_calibrated_probabilities(bundle):
    meta = json.loads((bundle / "inference.json").read_text())
    clf = IntentClassifier(bundle, quantized=False, threshold=0.99)
    preds = clf.predict(TEXTS, top_k=2)
    for p in preds:
        assert p.intent in meta["labels"]
        assert 0.0 < p.confidence <= 1.0
        assert p.top_k[0][0] == p.intent and p.top_k[0][1] >= p.top_k[1][1]
        assert not p.is_confident  # random tiny model is never 99% sure
