# Slim CPU serving image: onnxruntime + tokenizers + FastAPI, no torch/transformers.
#   python -m intentlite.export --name minilm   # produces artifacts/minilm/onnx
#   docker build -t intentlite .
#   docker run -p 8000:8000 intentlite
FROM python:3.12-slim AS runtime-deps

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve]"

FROM runtime-deps AS runtime
ARG MODEL=minilm
COPY artifacts/${MODEL}/onnx/model.int8.onnx artifacts/${MODEL}/onnx/tokenizer.json artifacts/${MODEL}/onnx/inference.json /app/bundle/
ENV INTENTLITE_BUNDLE=/app/bundle INTENTLITE_QUANTIZED=1 INTENTLITE_THREADS=2
RUN useradd --create-home app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "intentlite.serve:app", "--host", "0.0.0.0", "--port", "8000"]
