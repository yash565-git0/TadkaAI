FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    S3_BUCKET=andaaz-se

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
COPY media/ ./media/

RUN if [ -f media/requirements-media.txt ]; then \
        pip install --no-cache-dir -r requirements.txt -r media/requirements-media.txt; \
    else \
        pip install --no-cache-dir -r requirements.txt; \
    fi

COPY services/ ./services/
COPY discourse/ ./discourse/

CMD ["python", "-m", "services.worker"]
