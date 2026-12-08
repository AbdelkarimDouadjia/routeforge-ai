FROM python:3.12-slim

WORKDIR /app

# Install system runtime dependencies cleanly
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
COPY configs/ ./configs/

RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir --no-build-isolation .

RUN useradd --create-home --shell /bin/bash routeforge && chown -R routeforge:routeforge /app
USER routeforge

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "routeforge.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
