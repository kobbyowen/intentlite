# intentlite

Intent classification for banking customer-support queries (Banking77, 77 intents).

> Work in progress — data pipeline and a TF-IDF baseline so far.

```bash
pip install -e ".[dev]"
python -m intentlite.baseline     # downloads Banking77 into ./data, writes results/baseline.json
pytest
```

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| TF-IDF (word 1-2 + char 2-5) + LogReg | 91.17% | 0.912 |
