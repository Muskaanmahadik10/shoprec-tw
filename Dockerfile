# Serving image. Downloads the UCI data (checksum-verified), refits the evaluated recommender from the recipe in
# results/recsys.json, checks its test-month Recall@20 lies inside the reported 95 % CI, caches the e5 catalog embeddings,
# and serves /recommend and /search with FastAPI. The experiment itself (tuning, seeds, backtest) is not re-run here.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 HF_HOME=/app/.hf
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY shoprec ./shoprec
COPY data/translation ./data/translation
COPY data/queries ./data/queries
COPY results/recsys.json results/search.json results/recsys_test_predictions_sample.json ./results/
RUN python -m shoprec.data && python -m shoprec.train --check && rm -rf data/raw
RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"
CMD ["uvicorn", "shoprec.api:app", "--host", "0.0.0.0", "--port", "8000"]
