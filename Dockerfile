FROM node:22-slim AS node

FROM python:3.12-slim
RUN useradd --system --uid 10001 --no-create-home app && mkdir -p /data /srv/modelos /srv/hf
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ca-certificates ffmpeg && rm -rf /var/lib/apt/lists/*
# yt-dlp resolve os links do YouTube com um runtime de JavaScript
COPY --from=node /usr/local/bin/node /usr/local/bin/node
WORKDIR /srv
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
# Pesos baixados no build: em produção nada é baixado na hora
ENV HF_HOME=/srv/hf YOLO_CONFIG_DIR=/tmp HOME=/tmp
RUN cd /srv/modelos && python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')" \
 && python -c "from transformers import CLIPModel, CLIPProcessor; n='openai/clip-vit-base-patch32'; CLIPModel.from_pretrained(n); CLIPProcessor.from_pretrained(n)" \
 && chmod -R a+rX /srv/hf /srv/modelos
COPY app ./app
ARG GIT_COMMIT=dev
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt SSL_CERT_DIR=/etc/ssl/certs
ENV GIT_COMMIT=${GIT_COMMIT} PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
    VISAO_YOLO=/srv/modelos/yolo11n.pt VISAO_DEMOS=/data/demos VISAO_PORTA=8000 OMP_NUM_THREADS=6
USER 10001
EXPOSE 8000
CMD ["python", "-m", "app.painel"]
