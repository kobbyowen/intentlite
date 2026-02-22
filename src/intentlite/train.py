"""Fine-tune a pretrained encoder for intent classification.

    python -m intentlite.train --config configs/minilm.yaml

Plain PyTorch loop (AdamW, linear warmup/decay, dynamic padding, early stopping on
validation macro-F1). The best checkpoint and tokenizer are saved with
``save_pretrained`` under ``artifacts/<name>/model`` together with a fitted
softmax temperature, ready for ONNX export.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from intentlite.calibration import fit_temperature, softmax
from intentlite.data import Split, load_banking77
from intentlite.metrics import classification_metrics, expected_calibration_error

logger = logging.getLogger("intentlite.train")

DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "max_length": 64,
    "batch_size": 32,
    "eval_batch_size": 128,
    "lr": 5e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "epochs": 10,
    "patience": 3,
    "label_smoothing": 0.0,
    "data_root": "data",
    "artifacts_dir": "artifacts",
    "results_dir": "results",
}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def iterate(split: Split, batch_size: int, shuffle: bool, rng: np.random.Generator | None = None):
    order = rng.permutation(len(split)) if shuffle else np.arange(len(split))
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        yield [split.texts[i] for i in idx], torch.as_tensor(split.labels[idx])


@torch.no_grad()
def predict_logits(model, tokenizer, split: Split, cfg: dict, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    for texts, _ in iterate(split, cfg["eval_batch_size"], shuffle=False):
        enc = tokenizer(
            texts, padding=True, truncation=True, max_length=cfg["max_length"], return_tensors="pt"
        ).to(device)
        out.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(out)


def train(cfg: dict[str, Any]) -> dict[str, Any]:
    seed_everything(cfg["seed"])
    device = get_device()
    data = load_banking77(cfg["data_root"])
    out_dir = Path(cfg["artifacts_dir"]) / cfg["name"]
    model_dir = out_dir / "model"

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"],
        num_labels=data.num_labels,
        id2label=data.id2label(),
        label2id={v: k for k, v in data.id2label().items()},
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("%s | %s params | device %s", cfg["model_name"], f"{n_params:,}", device)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    groups = [
        {
            "params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
            "weight_decay": cfg["weight_decay"],
        },
        {
            "params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(groups, lr=cfg["lr"])
    steps_per_epoch = -(-len(data.train) // cfg["batch_size"])
    total_steps = steps_per_epoch * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(cfg["warmup_ratio"] * total_steps), total_steps
    )
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    rng = np.random.default_rng(cfg["seed"])

    history, best_f1, bad_epochs = [], -1.0, 0
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        epoch_start, running = time.perf_counter(), 0.0
        for texts, labels in iterate(data.train, cfg["batch_size"], shuffle=True, rng=rng):
            enc = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=cfg["max_length"],
                return_tensors="pt",
            ).to(device)
            loss = loss_fn(model(**enc).logits, labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()

        valid_logits = predict_logits(model, tokenizer, data.valid, cfg, device)
        valid = classification_metrics(data.valid.labels, valid_logits.argmax(1))
        row = {
            "epoch": epoch,
            "train_loss": running / steps_per_epoch,
            **{f"valid_{k}": v for k, v in valid.items()},
            "epoch_sec": round(time.perf_counter() - epoch_start, 1),
        }
        history.append(row)
        logger.info(
            "epoch %2d | loss %.4f | valid acc %.4f f1 %.4f | %.0fs",
            epoch, row["train_loss"], valid["accuracy"], valid["macro_f1"], row["epoch_sec"],
        )  # fmt: skip

        if valid["macro_f1"] > best_f1:
            best_f1, bad_epochs = valid["macro_f1"], 0
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                logger.info("early stopping after epoch %d", epoch)
                break
    train_sec = time.perf_counter() - start

    # Reload the best checkpoint, calibrate on validation, evaluate on test once.
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    valid_logits = predict_logits(model, tokenizer, data.valid, cfg, device)
    temperature = fit_temperature(valid_logits, data.valid.labels)
    test_logits = predict_logits(model, tokenizer, data.test, cfg, device)

    result = {
        "name": cfg["name"],
        "model_name": cfg["model_name"],
        "params": n_params,
        "train_sec": round(train_sec, 1),
        "epochs_run": len(history),
        "temperature": temperature,
        "test": {
            **classification_metrics(data.test.labels, test_logits.argmax(1)),
            "ece_raw": expected_calibration_error(softmax(test_logits), data.test.labels),
            "ece_calibrated": expected_calibration_error(
                softmax(test_logits, temperature), data.test.labels
            ),
        },
        "history": history,
    }
    logger.info("test: %s | T=%.3f", result["test"], temperature)

    (out_dir / "inference.json").write_text(
        json.dumps({"temperature": temperature, "max_length": cfg["max_length"]}, indent=2)
    )
    np.save(out_dir / "test_logits.npy", test_logits)
    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{cfg['name']}.json").write_text(json.dumps(result, indent=2))
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        cfg = {**DEFAULTS, **yaml.safe_load(fh)}
    cfg.setdefault("name", Path(path).stem)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune an intent classifier")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s | %(message)s", datefmt="%H:%M:%S"
    )
    train(load_config(args.config))


if __name__ == "__main__":
    main()
