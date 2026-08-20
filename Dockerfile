FROM python:3.11-slim

# Install tesseract-ocr (required by pytesseract for PDF OCR fallback)
# and other system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# Install PyTorch CPU-only first to prevent downloading 1GB+ CUDA dependencies, and set high pip timeout
RUN pip install --no-cache-dir --default-timeout=1000 torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir --default-timeout=1000 -r requirements.txt

COPY . .

# Ensure data directories exist (volumes mount here)
RUN mkdir -p data/raw data/processed data/exports

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
