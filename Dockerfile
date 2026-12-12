FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/app/model
WORKDIR /app

# CPU-only PyTorch keeps the image ~1 GB instead of ~6 GB
RUN pip install --no-cache-dir --retries 10 --timeout 120 torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt /app/app/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 120 -r /app/app/requirements.txt

COPY app/ /app/app/
# model.pt + metrics.json come from `kaggle kernels output` (see jenkins/build.sh)
COPY model/model.pt model/metrics.json /app/model/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
