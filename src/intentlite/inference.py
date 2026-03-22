"""Lightweight ONNX Runtime inference.

Depends only on ``onnxruntime``, ``tokenizers`` and ``numpy`` — no torch or
transformers at serving time, which keeps the container image small and cold
starts fast.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from intentlite.calibration import softmax


@dataclass(frozen=True)
class Prediction:
    intent: str
    confidence: float
    is_confident: bool
    top_k: list[tuple[str, float]]


class IntentClassifier:
    """Tokenise -> ONNX forward pass -> temperature-scaled softmax.

    ``bundle_dir`` is produced by ``intentlite.export`` and contains
    ``model.onnx`` / ``model.int8.onnx``, ``tokenizer.json`` and ``inference.json``.
    """

    def __init__(
        self,
        bundle_dir: str | Path,
        quantized: bool = True,
        threshold: float | None = None,
        num_threads: int | None = None,
    ) -> None:
        bundle_dir = Path(bundle_dir)
        meta = json.loads((bundle_dir / "inference.json").read_text())
        self.name: str = meta.get("name", bundle_dir.parent.name)
        self.labels: list[str] = meta["labels"]
        self.temperature: float = meta["temperature"]
        self.max_length: int = meta["max_length"]
        self.threshold = meta.get("threshold", 0.5) if threshold is None else threshold

        self.tokenizer = Tokenizer.from_file(str(bundle_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(self.max_length)
        self.tokenizer.enable_padding(pad_id=meta["pad_token_id"], pad_token=meta["pad_token"])

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads:
            opts.intra_op_num_threads = num_threads
        model_file = "model.int8.onnx" if quantized else "model.onnx"
        self.session = ort.InferenceSession(
            str(bundle_dir / model_file), opts, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts: list[str]) -> dict[str, np.ndarray]:
        batch = self.tokenizer.encode_batch(texts)
        return {
            "input_ids": np.array([e.ids for e in batch], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in batch], dtype=np.int64),
        }

    def logits(self, texts: list[str]) -> np.ndarray:
        return self.session.run(["logits"], self.encode(texts))[0]

    def predict(self, texts: list[str], top_k: int = 3) -> list[Prediction]:
        probs = softmax(self.logits(texts), self.temperature)
        top = np.argsort(-probs, axis=1)[:, :top_k]
        out = []
        for row, idx in zip(probs, top, strict=True):
            confidence = float(row[idx[0]])
            out.append(
                Prediction(
                    intent=self.labels[idx[0]],
                    confidence=confidence,
                    is_confident=confidence >= self.threshold,
                    top_k=[(self.labels[i], float(row[i])) for i in idx],
                )
            )
        return out
