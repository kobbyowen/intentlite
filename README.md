# intentlite

Intent classification for banking customer-support queries (Banking77, 77 intents).

> Work in progress — training, calibration and ONNX/INT8 export done; benchmarks next.

```bash
pip install -e ".[train,dev]"
python -m intentlite.baseline                          # downloads Banking77, writes results/baseline.json
python -m intentlite.train --config configs/minilm.yaml  # fine-tune + temperature calibration
python -m intentlite.export --name minilm               # ONNX FP32 + INT8 bundle, parity report
pytest
```

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| TF-IDF (word 1-2 + char 2-5) + LogReg | 91.17% | 0.912 |
