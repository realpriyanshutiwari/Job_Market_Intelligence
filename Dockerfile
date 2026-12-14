# App image: Streamlit UI (default) or FastAPI. Data, models and reports are mounted, not baked in,
# so the image stays small and you never ship the dataset inside it.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) CPU-only PyTorch first: ~200 MB instead of ~2.5 GB for the CUDA build.
#    For GPU training, build a separate image from an nvidia/cuda or pytorch base.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2) Dependencies in their own layer, so code edits don't reinstall everything.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 3) Project code.
COPY pyproject.toml Makefile ./
COPY config ./config
COPY sql ./sql
COPY scripts ./scripts
COPY src ./src
COPY tests ./tests
RUN pip install -e . && mkdir -p data/raw data/processed data/annotations models reports

# Run as a non-root user.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "src/jmi/app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
