# intentlite

[![ci](https://github.com/kobbyowen/intentlite/actions/workflows/ci.yml/badge.svg)](https://github.com/kobbyowen/intentlite/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![onnxruntime](https://img.shields.io/badge/ONNX%20Runtime-INT8-005CED)
![license](https://img.shields.io/badge/license-MIT-green)

**Intent classification for customer-support traffic, taken all the way from fine-tuning to a calibrated, quantized ONNX service.**

A bank's support bot has to map *"my card still hasn't shown up"* to one of 77 intents in a
few milliseconds on a CPU, and it has to know when it *doesn't* know so it can hand the
conversation to a human. This repo does the whole pipeline on
[Banking77](https://arxiv.org/abs/2003.04807):

**fine-tune** (MiniLM / DistilBERT) → **calibrate** (temperature scaling) → **export** (ONNX) →
**quantize** (INT8) → **verify** (parity tests) → **benchmark** (accuracy · latency · size) →
**serve** (FastAPI, no torch at runtime)

<p align="center">
  <img src="results/accuracy_vs_latency.png" width="620" alt="Accuracy vs latency trade-off">
</p>

## Headline

The deployed model, **MiniLM-L6 as INT8 ONNX**, gets **92.6% accuracy** on the 3,080-query
test set in **0.95 ms p50 per query on CPU**, from a **22 MB** file. That's 4× smaller and 2.4× faster
than the same model in PyTorch, at −0.1 pt accuracy. With a confidence threshold chosen on
validation it **auto-resolves 90.5% of test traffic at 96.4% accuracy** and routes the rest to a human.

## Results

### Model quality (test set, 77 classes)

| Model | Params | Accuracy | Macro-F1 | ECE raw → calibrated |
|---|---|---|---|---|
| TF-IDF (word 1–2 + char 2–5 grams) + LogReg | — | 91.17% | 0.912 | 0.099 |
| MiniLM-L6 (`all-MiniLM-L6-v2`) | 22.7 M | 92.66% | 0.927 | 0.060 → **0.019** |
| DistilBERT-base-uncased | 67.0 M | **92.99%** | **0.930** | 0.045 → 0.022 |

- **The baseline is strong.** Character n-grams handle short, typo-heavy queries well, and
  fine-tuning adds only +1.5 to 1.8 pt. That's worth knowing before paying for a transformer.
- **Tuning note.** The first MiniLM run early-stopped at epoch 8 while the learning rate was still
  high (91.88%). A longer schedule, more patience and label smoothing 0.1 gave 92.66%
  ([`configs/minilm.yaml`](configs/minilm.yaml)).
- **Calibration matters for routing.** Raw softmax confidences are miscalibrated (ECE 0.045 to 0.060).
  One temperature parameter fitted on validation cuts ECE 2–3×, so the threshold below means what it says.

### Serving performance (CPU, 4 threads, Apple M5)

Single-query latency includes tokenisation. Measured over 500 test queries after warm-up with
`python -m intentlite.benchmark`.

| Model | Runtime | Accuracy | p50 ms | p95 ms | p99 ms | QPS (batch 32) | Size MB |
|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg | sklearn | 91.17% | 0.46 | 1.02 | 1.66 | 12,592 | — |
| MiniLM | PyTorch FP32 | 92.66% | 2.24 | 2.95 | 3.72 | 1,063 | 86.8 |
| MiniLM | ONNX FP32 | 92.66% | 1.42 | 2.38 | 3.70 | 814 | 86.8 |
| **MiniLM** | **ONNX INT8** | **92.56%** | **0.95** | **1.83** | **2.50** | 798 | **22.0** |
| DistilBERT | PyTorch FP32 | 92.99% | 8.57 | 16.57 | 31.70 | 236 | 255.6 |
| DistilBERT | ONNX FP32 | 92.99% | 3.38 | 5.65 | 7.73 | 290 | 255.7 |
| DistilBERT | ONNX INT8 | 93.02% | 2.06 | 4.54 | 6.82 | 343 | 64.4 |

Observations:

- **INT8 is close to free in accuracy** (−0.1 pt MiniLM, +0.03 pt DistilBERT; 99.8% prediction
  agreement with FP32 on validation) and cuts single-query p50 latency 2.4× (MiniLM) / 4.2× (DistilBERT) versus PyTorch.
- **Quantize the embeddings too.** Weight-only MatMul quantization left MiniLM at 56 MB because
  the 30k × 384 embedding table (45 MB) stayed FP32. Adding `Gather` to the quantized ops brought it
  to 22 MB with identical validation accuracy.
- **Not every number improves.** For MiniLM at batch 32, PyTorch (Accelerate BLAS) has *higher* throughput
  than ONNX Runtime on this ARM CPU. The service is latency-bound (one query per request), so ONNX INT8
  is still the right choice there, but offline batch scoring would be better served differently.
- **MiniLM INT8 vs DistilBERT INT8:** 0.46 pt less accurate, 2.2× faster and 2.9× smaller. For a
  latency-sensitive bot that's the better trade, and it's what the service ships.

### Knowing when not to answer

<img align="right" src="results/coverage_accuracy.png" width="380" alt="Coverage vs accuracy">

The service auto-resolves a query only if its calibrated confidence ≥ *t*. The threshold is picked
on **validation** as the highest-coverage point with ≥ 97% accuracy (*t* = 0.907) and then
checked on test:

| Split | Auto-resolved | Accuracy on auto-resolved |
|---|---|---|
| valid | 89.4% | 97.10% |
| test | 90.5% | 96.38% |

Most remaining errors are between intents that are genuinely ambiguous even to a human
([`results/threshold_analysis.md`](results/threshold_analysis.md)):

| Count | True intent | Predicted | Example |
|---|---|---|---|
| 7 | `pending_transfer` | `transfer_not_received_by_recipient` | Why is my transfer not done yet? |
| 6 | `why_verify_identity` | `verify_my_identity` | What is the need to verify my identity? |
| 4 | `card_arrival` | `card_delivery_estimate` | Is there a way to know when my card will arrive? |
| 4 | `top_up_failed` | `top_up_reverted` | Why didn't my topup go through? |

<br clear="right"/>

## Serving

`intentlite.serve` is a FastAPI app over the INT8 bundle. Low-confidence predictions come back
with `"route": "human"` so the caller can escalate instead of guessing. The Docker image contains
only `onnxruntime`, `tokenizers`, `numpy` and FastAPI. CI asserts that torch is **not** installed in it.

```bash
make export MODEL=minilm && make analysis   # bundle + calibrated threshold
make docker && docker run -p 8000:8000 intentlite
```

```bash
$ curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
    "texts": ["I still have not received my new card",
              "can I pay with apple pay?",
              "the weather is nice today"],
    "top_k": 2}'
```

| Query | Intent | Confidence | Route |
|---|---|---|---|
| I still have not received my new card | `card_arrival` | 0.974 | bot |
| can I pay with apple pay? | `apple_pay_or_google_pay` | 0.973 | bot |
| the weather is nice today *(out of domain)* | `topping_up_by_card` | 0.603 | **human** |

Endpoints: `POST /predict` (1–64 texts per request), `GET /intents`, `GET /health`. Every response
carries an `X-Process-Time-Ms` header.

## Engineering details

- **Data**: official Banking77 train/test; a seeded, *stratified* 10% validation split is carved out of
  train for early stopping, calibration and threshold selection. Test is touched once per model.
- **Training** ([`train.py`](src/intentlite/train.py)): plain PyTorch loop. AdamW with no decay on
  biases/LayerNorm, linear warmup/decay, dynamic per-batch padding, gradient clipping, early
  stopping on validation macro-F1.
- **Export** ([`export.py`](src/intentlite/export.py)): `torch.onnx` dynamo exporter with dynamic
  batch and sequence axes, then ONNX Runtime dynamic quantization (per-channel INT8).
- **Parity checks** run automatically on every export and are written to `parity.json`:
  serving tokenizer output identical to `transformers`; FP32 max |Δlogit| < 2e-5 with 100% prediction
  agreement; INT8 agreement and accuracy reported.
- **Torch-free inference** ([`inference.py`](src/intentlite/inference.py)): only `tokenizers`,
  `onnxruntime` and `numpy`, so the serving image stays small and starts fast.
- **Tests** build a tiny random BERT on the fly and run the full export → quantize → parity path
  offline in a few seconds.

## Quick start

```bash
pip install -e ".[train,serve,dev]"     # or: make install

python -m intentlite.baseline                             # TF-IDF baseline
python -m intentlite.train --config configs/minilm.yaml    # fine-tune + calibrate (~6 min on M-series GPU)
python -m intentlite.export --name minilm                  # ONNX FP32 + INT8 + parity report
python -m intentlite.benchmark --names minilm distilbert   # accuracy / latency / size table
python scripts/threshold_analysis.py --name minilm --write-threshold
pytest
```

## Project layout

```
src/intentlite/
  data.py           Banking77 download, stratified validation split
  baseline.py       TF-IDF + logistic regression
  train.py          fine-tuning loop + temperature calibration
  calibration.py    temperature scaling, softmax
  metrics.py        accuracy, macro-F1, expected calibration error
  export.py         ONNX export, INT8 quantization, parity checks
  inference.py      torch-free ONNX Runtime classifier
  benchmark.py      latency / throughput / size / accuracy harness
  serve.py          FastAPI service with human-handoff routing
scripts/            threshold & error analysis, plots
configs/            one YAML per backbone
results/            committed metrics, benchmark tables and figures
Dockerfile          two-stage, torch-free serving image
```

## References

- Casanueva et al. *Efficient Intent Detection with Dual Sentence Encoders.* NLP4ConvAI 2020 (Banking77).
- Guo et al. *On Calibration of Modern Neural Networks.* ICML 2017 (temperature scaling, ECE).
- Wang et al. *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers.* NeurIPS 2020.
- Sanh et al. *DistilBERT, a distilled version of BERT.* 2019.

## License

MIT
