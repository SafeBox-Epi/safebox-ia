FROM python:3.12-slim-bookworm

WORKDIR /app
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4

COPY requirements-api.txt .
RUN pip install --no-cache-dir torch==2.14.1+cpu torchvision==0.29.1+cpu \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-api.txt

COPY app/__init__.py app/__init__.py
COPY app/src/api.py app/src/inference.py app/src/runtime.py app/src/
COPY models/safebox-yolo26m-v3/best.pt models/safebox-yolo26m-v3/metadata.json models/safebox-yolo26m-v3/

ENV YOLO_OFFLINE=true
EXPOSE 8000
CMD ["uvicorn", "app.src.api:app", "--host", "0.0.0.0", "--port", "8000"]
