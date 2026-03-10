"""Accuracy / latency / size benchmark across model variants on CPU.

    python -m intentlite.benchmark --names minilm distilbert --threads 4

For every fine-tuned run it measures the PyTorch FP32 model, the ONNX FP32 graph
and the dynamically quantized ONNX INT8 graph, plus the TF-IDF baseline:

* test accuracy / macro-F1 (full 3,080-query test set)
* single-query latency (p50 / p95 / p99, tokenisation included) — the online path
* batch-32 throughput (queries / second) — the offline / backfill path
* on-disk model size

All variants get the same number of intra-op threads for a fair comparison.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from intentlite.data import load_banking77
from intentlite.inference import IntentClassifier
from intentlite.metrics import classification_metrics

logger = logging.getLogger("intentlite.benchmark")

Predictor = Callable[[list[str]], np.ndarray]  # texts -> predicted label ids


def time_single_queries(predict: Predictor, texts: list[str], warmup: int = 20) -> dict:
    for text in texts[:warmup]:
        predict([text])
    times = []
    for text in texts:
        start = time.perf_counter()
        predict([text])
        times.append((time.perf_counter() - start) * 1000)
    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    return {
        "p50_ms": round(float(p50), 2),
        "p95_ms": round(float(p95), 2),
        "p99_ms": round(float(p99), 2),
    }


def time_throughput(predict: Predictor, texts: list[str], batch_size: int = 32) -> float:
    predict(texts[:batch_size])  # warmup
    start = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        predict(texts[i : i + batch_size])
    return round(len(texts) / (time.perf_counter() - start), 1)


def accuracy(predict: Predictor, texts: list[str], labels: np.ndarray) -> dict:
    preds = np.concatenate([predict(texts[i : i + 128]) for i in range(0, len(texts), 128)])
    return {k: round(v, 4) for k, v in classification_metrics(labels, preds).items()}


def torch_predictor(model_dir: Path, max_length: int, threads: int) -> Predictor:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(threads)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    @torch.inference_mode()
    def predict(texts: list[str]) -> np.ndarray:
        enc = tokenizer(
            texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        return model(**enc).logits.argmax(-1).numpy()

    return predict


def onnx_predictor(bundle: Path, quantized: bool, threads: int) -> Predictor:
    clf = IntentClassifier(bundle, quantized=quantized, num_threads=threads)
    return lambda texts: clf.logits(texts).argmax(-1)


def tfidf_predictor(train_texts: list[str], train_labels: np.ndarray, c: float) -> Predictor:
    from intentlite.baseline import make_pipeline

    pipe = make_pipeline(c).fit(train_texts, train_labels)
    return lambda texts: pipe.predict(texts)


def run(names: list[str], threads: int, n_latency: int, artifacts: Path, results: Path) -> list:
    data = load_banking77()
    test_texts, test_labels = data.test.texts, data.test.labels
    latency_texts = test_texts[:n_latency]
    rows = []

    def measure(name: str, variant: str, predict: Predictor, size_mb: float | None) -> None:
        logger.info("benchmarking %s / %s", name, variant)
        row = {
            "model": name,
            "variant": variant,
            **accuracy(predict, test_texts, test_labels),
            **time_single_queries(predict, latency_texts),
            "throughput_qps_b32": time_throughput(predict, test_texts),
            "size_mb": size_mb,
        }
        logger.info("%s", row)
        rows.append(row)

    baseline_cfg = json.loads((results / "baseline.json").read_text())
    measure(
        "tfidf-logreg",
        "sklearn",
        tfidf_predictor(data.train.texts, data.train.labels, baseline_cfg["C"]),
        None,
    )
    for name in names:
        run_dir = artifacts / name
        bundle = run_dir / "onnx"
        meta = json.loads((bundle / "inference.json").read_text())
        size = json.loads((bundle / "parity.json").read_text())["size_mb"]
        measure(
            name,
            "pytorch-fp32",
            torch_predictor(run_dir / "model", meta["max_length"], threads),
            size["pytorch_safetensors"],
        )
        measure(name, "onnx-fp32", onnx_predictor(bundle, False, threads), size["onnx_fp32"])
        measure(name, "onnx-int8", onnx_predictor(bundle, True, threads), size["onnx_int8"])
    return rows


def to_markdown(rows: list[dict]) -> str:
    lines = [
        "| Model | Runtime | Accuracy | Macro-F1 | p50 ms | p95 ms | p99 ms "
        "| QPS (b=32) | Size MB |",
        "|" + "---|" * 9,
    ]
    for r in rows:
        size = "—" if r["size_mb"] is None else f"{r['size_mb']:.1f}"
        lines.append(
            f"| {r['model']} | {r['variant']} | {r['accuracy'] * 100:.2f}% | {r['macro_f1']:.4f} | "
            f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | "
            f"{r['throughput_qps_b32']:.0f} | {size} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=["minilm", "distilbert"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n-latency", type=int, default=500)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s | %(message)s")

    rows = run(args.names, args.threads, args.n_latency, args.artifacts, args.results)
    env = {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "platform": platform.platform(),
        "threads": args.threads,
        "device": "cpu",
    }
    (args.results / "benchmark.json").write_text(json.dumps({"env": env, "rows": rows}, indent=2))
    (args.results / "benchmark.md").write_text(to_markdown(rows) + "\n")
    print(to_markdown(rows))


if __name__ == "__main__":
    main()
