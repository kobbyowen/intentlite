"""Shared fixtures: a tiny randomly initialised BERT and its exported ONNX bundle."""

import pytest

WORDS = [
    "card", "top", "up", "transfer", "arrived", "not", "yet", "my",
    "how", "do", "i", "the", "a", "is", "what", "pending", "refund",
]  # fmt: skip


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    path = tmp_path_factory.mktemp("tiny")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]
    (path / "vocab.txt").write_text("\n".join(vocab))
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(path / "vocab.txt"))
    config = transformers.BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, num_labels=3, id2label={0: "a", 1: "b", 2: "c"},
        label2id={"a": 0, "b": 1, "c": 2},
    )  # fmt: skip
    torch.manual_seed(0)
    transformers.BertForSequenceClassification(config).eval().save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def bundle(tiny_model_dir, tmp_path_factory):
    pytest.importorskip("onnxruntime")
    from intentlite.export import export_onnx, quantize, write_metadata

    out = tmp_path_factory.mktemp("bundle")
    export_onnx(tiny_model_dir, out / "model.onnx")
    quantize(out / "model.onnx", out / "model.int8.onnx")
    write_metadata(tiny_model_dir, out, "tiny", temperature=1.5, max_length=16)
    return out
