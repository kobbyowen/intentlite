"""Choose the "route to a human" confidence threshold and analyse errors.

Runs the *deployed* artefact (ONNX INT8 + temperature scaling) on validation and test:

1. Coverage/accuracy trade-off: at threshold t the bot auto-resolves the queries with
   confidence >= t and hands the rest to an agent. The threshold is chosen on
   **validation** as the lowest t whose automated accuracy meets ``--target``, then
   reported on test (never tuned on test).
2. Error analysis: the most frequently confused intent pairs on test, with examples.

    python scripts/threshold_analysis.py --name minilm --target 0.97 --write-threshold
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from intentlite.calibration import softmax  # noqa: E402
from intentlite.data import load_banking77  # noqa: E402
from intentlite.inference import IntentClassifier  # noqa: E402
from intentlite.metrics import expected_calibration_error  # noqa: E402


def logits_for(clf: IntentClassifier, texts: list[str]) -> np.ndarray:
    return np.concatenate([clf.logits(texts[i : i + 128]) for i in range(0, len(texts), 128)])


def coverage_curve(probs: np.ndarray, labels: np.ndarray):
    """Accuracy on the auto-resolved share as the threshold sweeps over every confidence.

    Returns per-query ``(threshold, coverage, accuracy)`` with queries sorted by
    decreasing confidence: accepting the top ``i`` queries means threshold = conf[i-1].
    """
    conf, correct = probs.max(1), probs.argmax(1) == labels
    order = np.argsort(-conf, kind="stable")
    n = np.arange(1, len(conf) + 1)
    return conf[order], n / len(conf), np.cumsum(correct[order]) / n


def at_threshold(probs: np.ndarray, labels: np.ndarray, t: float) -> tuple[float, float]:
    covered = probs.max(1) >= t
    acc = (probs.argmax(1)[covered] == labels[covered]).mean() if covered.any() else 1.0
    return float(covered.mean()), float(acc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="minilm")
    parser.add_argument("--target", type=float, default=0.97)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--write-threshold", action="store_true")
    args = parser.parse_args()

    bundle = args.artifacts / args.name / "onnx"
    clf = IntentClassifier(bundle, quantized=True)
    data = load_banking77()
    valid_logits = logits_for(clf, data.valid.texts)
    test_logits = logits_for(clf, data.test.texts)
    valid_p = softmax(valid_logits, clf.temperature)
    test_p = softmax(test_logits, clf.temperature)

    # Lowest threshold (=> highest coverage) whose validation accuracy meets the target.
    v_thr, v_cov, v_acc = coverage_curve(valid_p, data.valid.labels)
    meets = np.flatnonzero(v_acc >= args.target)
    chosen = round(float(v_thr[meets.max()]), 4) if len(meets) else 0.99
    valid_cov, valid_acc = at_threshold(valid_p, data.valid.labels, chosen)
    test_cov, test_acc = at_threshold(test_p, data.test.labels, chosen)
    _, t_cov, t_acc = coverage_curve(test_p, data.test.labels)

    test_pred = test_p.argmax(1)
    summary = {
        "model": f"{args.name} (onnx-int8)",
        "temperature": clf.temperature,
        "ece_test_raw": expected_calibration_error(softmax(test_logits), data.test.labels),
        "ece_test_calibrated": expected_calibration_error(test_p, data.test.labels),
        "target_automated_accuracy": args.target,
        "chosen_threshold": chosen,
        "valid": {"coverage": valid_cov, "automated_accuracy": valid_acc},
        "test": {
            "coverage": test_cov,
            "automated_accuracy": test_acc,
            "overall_accuracy": float((test_pred == data.test.labels).mean()),
        },
    }

    # Most frequent confusions (true -> predicted) on test.
    names = clf.labels
    wrong = np.flatnonzero(test_pred != data.test.labels)
    pairs = Counter((names[data.test.labels[j]], names[test_pred[j]]) for j in wrong)
    examples: dict[tuple[str, str], list[str]] = {}
    for j in wrong:
        key = (names[data.test.labels[j]], names[test_pred[j]])
        examples.setdefault(key, []).append(data.test.texts[j])

    lines = [
        f"## Selective prediction ({summary['model']})\n",
        f"Temperature T = {clf.temperature:.3f}; test ECE {summary['ece_test_raw']:.4f} -> "
        f"{summary['ece_test_calibrated']:.4f} after scaling.\n",
        f"Threshold chosen on validation for >= {args.target:.0%} automated accuracy: "
        f"**{chosen:.3f}**\n",
        "| Split | Coverage (auto-resolved) | Accuracy on auto-resolved |",
        "|---|---|---|",
        f"| valid | {valid_cov:.1%} | {valid_acc:.2%} |",
        f"| test | {test_cov:.1%} | {test_acc:.2%} |",
        "",
        f"## Most confused intent pairs on test ({len(wrong)} errors / {len(test_pred)})\n",
        "| Count | True intent | Predicted | Example |",
        "|---|---|---|---|",
    ]
    for (true, pred), count in pairs.most_common(10):
        example = examples[(true, pred)][0].replace("|", "/")
        lines.append(f"| {count} | `{true}` | `{pred}` | {example} |")
    report = "\n".join(lines) + "\n"
    (args.out / "threshold_analysis.md").write_text(report)
    (args.out / "threshold_analysis.json").write_text(json.dumps(summary, indent=2))
    print(report)

    fig, ax = plt.subplots(figsize=(6, 4))
    start = int(0.2 * len(t_cov))  # the first few points are too noisy to be informative
    ax.plot(t_cov[start:], t_acc[start:], label="test")
    ax.plot(v_cov[int(0.2 * len(v_cov)) :], v_acc[int(0.2 * len(v_cov)) :], label="validation")
    ax.scatter(
        [test_cov], [test_acc], color="red", zorder=3, label=f"threshold {chosen:.3f} (test)"
    )
    ax.set_xlabel("coverage (share of queries auto-resolved)")
    ax.set_ylabel("accuracy on auto-resolved queries")
    ax.set_title("Coverage vs accuracy as the confidence threshold rises")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "coverage_accuracy.png", dpi=150)

    if args.write_threshold:
        meta_path = bundle / "inference.json"
        meta = json.loads(meta_path.read_text())
        meta["threshold"] = chosen
        meta_path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
