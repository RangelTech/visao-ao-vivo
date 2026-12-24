# Visão ao vivo

Painel com câmeras públicas do mundo (transmissões abertas pelos próprios donos) e uma IA de visão computacional
trocável em cada câmera: contar pessoas, contar veículos, aviões, mapa de calor e "tá chovendo?".

- `app/cameras.py`: lista de câmeras e modos. Só entram transmissões públicas (YouTube, órgão de trânsito, webcam de
  turismo). Nunca câmera particular achada por varredura ou senha padrão.
- `app/painel.py`: servidor (aiohttp). Por câmera, uma thread lê a transmissão e guarda os quadros com o tempo dela,
  outra analisa quadros-chave (YOLO11n para contagem, CLIP para clima) e a terceira toca o vídeo num relógio fixo
  `VISAO_ATRASO` s (8) atrás do ao vivo, a 15 quadros/s, com as caixas seguindo o movimento da imagem (fluxo óptico) entre um quadro-chave e outro. O ffmpeg
  empacota em HLS (`/hls/<id>/index.m3u8`, H.264 854x480) e o navegador toca com hls.js; o MJPEG (`/mjpeg/<id>`) fica de
  reserva. O atraso existe porque o YouTube entrega ~5 s de vídeo de uma vez e some por ~5 s: sem ele a imagem trava.
  A câmera só trabalha enquanto alguém está olhando.
- Vídeos já processados (ex.: leitura de placa) ficam em `VISAO_DEMOS` e aparecem numa seção própria.

Rodar local (precisa do ffmpeg no PATH): `pip install torch -r requirements.txt && python -m app.painel` → http://127.0.0.1:8000

Release: workflow **Release** (`version=vX.Y.Z`) publica a imagem e o manifesto. Deploy só pelo `RangelTech/vps_rt_infra`
(`deploy.yml`, `service=visao`).

Gente e carro pequeno: a imagem é cortada numa grade de pedaços (campo `grade` em `app/cameras.py`) e cada pedaço vai ao YOLO
em 640 px, num lote só; as caixas repetidas na divisa dos pedaços são juntadas. `ignora` tira letreiros da transmissão.
Em multidão muito fechada (Shibuya parada no sinal) o YOLO ainda conta menos do que há: gente encoberta não aparece.
