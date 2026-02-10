"""Banking77: 13k customer-support queries across 77 fine-grained banking intents.

Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders" (2020).
The official release only has train/test splits, so we carve a stratified
validation set out of train for model selection and keep test untouched.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BASE_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
FILES = ("train.csv", "test.csv", "categories.json")


def download_banking77(root: str | Path = "data") -> Path:
    target = Path(root) / "banking77"
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = target / name
        if not path.exists():
            logger.info("Downloading %s", name)
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", path)
    return target


@dataclass(frozen=True)
class Split:
    texts: list[str]
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.texts)


@dataclass(frozen=True)
class Banking77:
    train: Split
    valid: Split
    test: Split
    label_names: list[str]

    @property
    def num_labels(self) -> int:
        return len(self.label_names)

    def id2label(self) -> dict[int, str]:
        return dict(enumerate(self.label_names))


def stratified_split(
    labels: np.ndarray, valid_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-class shuffle-and-cut so every intent is represented in validation."""
    rng = np.random.default_rng(seed)
    train_idx, valid_idx = [], []
    for label in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == label))
        n_valid = max(1, round(len(idx) * valid_fraction))
        valid_idx.append(idx[:n_valid])
        train_idx.append(idx[n_valid:])
    return np.sort(np.concatenate(train_idx)), np.sort(np.concatenate(valid_idx))


def load_banking77(
    root: str | Path = "data", valid_fraction: float = 0.1, seed: int = 13
) -> Banking77:
    folder = download_banking77(root)
    label_names = json.loads((folder / "categories.json").read_text())
    label_to_id = {name: i for i, name in enumerate(label_names)}

    def read(name: str) -> Split:
        df = pd.read_csv(folder / name)
        return Split(
            texts=df["text"].astype(str).str.strip().tolist(),
            labels=df["category"].map(label_to_id).to_numpy(dtype=np.int64),
        )

    full_train, test = read("train.csv"), read("test.csv")
    tr, va = stratified_split(full_train.labels, valid_fraction, seed)
    pick = lambda split, idx: Split([split.texts[i] for i in idx], split.labels[idx])  # noqa: E731
    return Banking77(pick(full_train, tr), pick(full_train, va), test, label_names)
