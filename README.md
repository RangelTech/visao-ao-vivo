# Visão ao vivo

Painel com câmeras públicas do mundo (transmissões abertas pelos próprios donos) e uma IA de visão computacional
trocável em cada câmera: contar pessoas, contar veículos, aviões, mapa de calor e "tá chovendo?".

- `app/cameras.py`: lista de câmeras e modos. Só entram transmissões públicas (YouTube, órgão de trânsito, webcam de
  turismo). Nunca câmera particular achada por varredura ou senha padrão.
- `app/painel.py`: servidor (aiohttp). Uma thread lê cada transmissão, outra analisa (YOLO11n para contagem, CLIP para
  clima) e o navegador recebe MJPEG. A câmera só trabalha enquanto alguém está olhando.
- Vídeos já processados (ex.: leitura de placa) ficam em `VISAO_DEMOS` e aparecem numa seção própria.

Rodar local: `pip install torch -r requirements.txt && python -m app.painel` → http://127.0.0.1:8000

Release: workflow **Release** (`version=vX.Y.Z`) publica a imagem e o manifesto. Deploy só pelo `RangelTech/vps_rt_infra`
(`deploy.yml`, `service=visao`).
