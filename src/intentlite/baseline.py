"""TF-IDF + logistic regression baseline.

Word and character n-grams; C is tuned on the validation split. Character n-grams
help with the typos and short queries that are common in support chats.

    python -m intentlite.baseline --out results/baseline.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from intentlite.data import load_banking77
from intentlite.metrics import classification_metrics, expected_calibration_error

logger = logging.getLogger("intentlite.baseline")


def make_pipeline(c: float) -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            (
                "char",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
            ),
        ]
    )
    return Pipeline([("tfidf", features), ("clf", LogisticRegression(C=c, max_iter=2000))])


def run(root: str = "data", grid: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0)) -> dict:
    data = load_banking77(root)
    best_c, best_f1 = None, -1.0
    for c in grid:
        model = make_pipeline(c).fit(data.train.texts, data.train.labels)
        f1 = classification_metrics(data.valid.labels, model.predict(data.valid.texts))["macro_f1"]
        logger.info("C=%-5g valid macro-F1 %.4f", c, f1)
        if f1 > best_f1:
            best_c, best_f1 = c, f1

    start = time.perf_counter()
    model = make_pipeline(best_c).fit(data.train.texts, data.train.labels)
    train_sec = time.perf_counter() - start
    probs = model.predict_proba(data.test.texts)
    result = {
        "model": "tfidf-logreg",
        "C": best_c,
        "train_sec": round(train_sec, 1),
        "test": {
            **classification_metrics(data.test.labels, probs.argmax(1)),
            "ece": expected_calibration_error(probs, data.test.labels),
        },
    }
    logger.info("test: %s", result["test"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data")
    parser.add_argument("--out", default="results/baseline.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s | %(message)s")
    # sklearn >= 1.10 renames C -> alpha; keep C so older versions still work.
    warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)
    result = run(args.root)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
