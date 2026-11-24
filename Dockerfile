FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt .
# PyTorch com CUDA 12.6: o build padrão (CUDA 13) não roda em GPUs Pascal e
# mais antigas (ex.: GTX 1050 Ti). O CUDA 12.6 cobre de Maxwell a Hopper (RTX 40).
RUN python -m pip install --no-cache-dir torch==2.14.1 \
        --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY training.py data_sources.py ./

# Datasets já baixados e preparados (gere antes com:
#   python training.py --dataset all --download-only).
# Assim, quem usa a imagem não precisa baixar nada.
COPY data/ ./data/
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
