"""Export a fine-tuned checkpoint to ONNX, quantize it to INT8 and verify parity.

    python -m intentlite.export --name minilm

Produces ``artifacts/<name>/onnx/`` with:
    model.onnx        FP32 graph with dynamic batch and sequence axes
    model.int8.onnx   dynamic INT8 quantization (INT8 weights, activations quantized at runtime)
    tokenizer.json    fast tokenizer, used directly by the ``tokenizers`` library
    inference.json    labels, temperature, max_length, padding info
    parity.json       PyTorch vs ONNX agreement on the validation split
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from intentlite.data import load_banking77
from intentlite.inference import IntentClassifier
from intentlite.metrics import classification_metrics

logger = logging.getLogger("intentlite.export")


class LogitsOnly(torch.nn.Module):
    """Expose a plain ``(input_ids, attention_mask) -> logits`` signature to the exporter."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_onnx(model_dir: Path, onnx_path: Path, opset: int = 17) -> None:
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    sample = tokenizer(
        ["how do i top up my card", "my transfer has not arrived yet, what is going on?"],
        padding=True,
        return_tensors="pt",
    )
    batch, seq = torch.export.Dim("batch", min=1), torch.export.Dim("sequence", min=2, max=512)
    torch.onnx.export(
        LogitsOnly(model).eval(),
        (sample["input_ids"], sample["attention_mask"]),
        str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
        opset_version=opset,
        dynamo=True,
        external_data=False,
    )
    onnx.checker.check_model(str(onnx_path))


def quantize(fp32_path: Path, int8_path: Path) -> None:
    """Dynamic INT8 quantization: weights stored as INT8, activations quantized at runtime.

    ``Gather`` is included so the word-embedding table is quantized too. For small
    encoders it dominates the file (MiniLM: 30k x 384 floats = 45 MB of 87 MB), and
    quantizing it took MiniLM from 56 MB to 22 MB with no change in validation accuracy.
    """
    prepped = fp32_path.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_path), str(prepped), skip_symbolic_shape=True)
    # The dynamo exporter records intermediate shapes in value_info. Older ONNX Runtime
    # quantizers (e.g. 1.23, the newest available on Python 3.10) re-run strict shape
    # inference and reject some of these stale annotations, so drop them and let the
    # quantizer infer shapes from scratch.
    model = onnx.load(str(prepped))
    del model.graph.value_info[:]
    onnx.save(model, str(prepped))
    quantize_dynamic(
        str(prepped),
        str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        per_channel=True,
    )
    prepped.unlink()


@torch.no_grad()
def check_parity(model_dir: Path, bundle: Path, texts: list[str], labels: np.ndarray) -> dict:
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    fp32 = IntentClassifier(bundle, quantized=False)
    int8 = IntentClassifier(bundle, quantized=True)

    torch_logits, fp32_logits, int8_logits = [], [], []
    for start in range(0, len(texts), 128):
        chunk = texts[start : start + 128]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=fp32.max_length,
                        return_tensors="pt")  # fmt: skip
        # The serving tokenizer must produce exactly what transformers produces.
        ours = fp32.encode(chunk)
        np.testing.assert_array_equal(ours["input_ids"], enc["input_ids"].numpy())
        torch_logits.append(model(**enc).logits.numpy())
        fp32_logits.append(fp32.logits(chunk))
        int8_logits.append(int8.logits(chunk))
    t, f, q = (np.concatenate(x) for x in (torch_logits, fp32_logits, int8_logits))

    return {
        "n": len(texts),
        "fp32_max_abs_logit_diff": float(np.abs(t - f).max()),
        "int8_max_abs_logit_diff": float(np.abs(t - q).max()),
        "fp32_prediction_agreement": float((t.argmax(1) == f.argmax(1)).mean()),
        "int8_prediction_agreement": float((t.argmax(1) == q.argmax(1)).mean()),
        "torch": classification_metrics(labels, t.argmax(1)),
        "onnx_fp32": classification_metrics(labels, f.argmax(1)),
        "onnx_int8": classification_metrics(labels, q.argmax(1)),
    }


def write_metadata(
    model_dir: Path, bundle: Path, name: str, temperature: float, max_length: int
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    shutil.copy(model_dir / "tokenizer.json", bundle / "tokenizer.json")
    config = json.loads((model_dir / "config.json").read_text())
    labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]
    meta = {
        "name": name,
        "labels": labels,
        "temperature": temperature,
        "max_length": max_length,
        "threshold": 0.5,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
    }
    (bundle / "inference.json").write_text(json.dumps(meta, indent=2))


def build_bundle(name: str, artifacts: Path = Path("artifacts"), data_root: str = "data") -> dict:
    run_dir = artifacts / name
    model_dir, bundle = run_dir / "model", run_dir / "onnx"
    bundle.mkdir(parents=True, exist_ok=True)

    logger.info("exporting %s to ONNX", model_dir)
    export_onnx(model_dir, bundle / "model.onnx")
    logger.info("quantizing to INT8")
    quantize(bundle / "model.onnx", bundle / "model.int8.onnx")

    train_meta = json.loads((run_dir / "inference.json").read_text())
    write_metadata(model_dir, bundle, name, train_meta["temperature"], train_meta["max_length"])

    data = load_banking77(data_root)
    parity = check_parity(model_dir, bundle, data.valid.texts, data.valid.labels)
    parity["size_mb"] = {
        "pytorch_safetensors": round((model_dir / "model.safetensors").stat().st_size / 2**20, 1),
        "onnx_fp32": round((bundle / "model.onnx").stat().st_size / 2**20, 1),
        "onnx_int8": round((bundle / "model.int8.onnx").stat().st_size / 2**20, 1),
    }
    (bundle / "parity.json").write_text(json.dumps(parity, indent=2))
    logger.info("parity: %s", json.dumps(parity, indent=2))
    return parity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="run name under artifacts/")
    parser.add_argument("--artifacts", default="artifacts", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s | %(message)s")
    build_bundle(args.name, args.artifacts)


if __name__ == "__main__":
    main()
