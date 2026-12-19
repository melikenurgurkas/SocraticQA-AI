# CPU tabanlı imaj; GPU sürücüsü gerekmez.  Build:  docker build -t socraticqa .
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/app/.hf
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt
COPY configs ./configs
COPY socraticqa ./socraticqa
COPY app.py ./
# Eğitilmiş modeller imaja gömülmez, volume olarak bağlanır: -v $(pwd)/models:/app/models
VOLUME /app/models
EXPOSE 8000 8501
CMD ["uvicorn", "socraticqa.api:app", "--host", "0.0.0.0", "--port", "8000"]
