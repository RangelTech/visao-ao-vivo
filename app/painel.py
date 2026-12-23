"""Visão ao vivo: câmeras públicas do mundo com visão computacional trocável por câmera (CPU).

Cada câmera tem uma thread que lê a transmissão (link do YouTube resolvido pelo yt-dlp, HLS lido pelo FFmpeg do
OpenCV) e outra que aplica a IA escolhida e desenha. O navegador recebe MJPEG e o estado em JSON.

Economia: a câmera só lê e analisa enquanto alguém está olhando (MJPEG aberto ou painel consultando nos últimos
VISAO_OCIOSO segundos). Sem ninguém, larga a conexão e a CPU fica livre.

Variáveis: VISAO_PORTA (8000), VISAO_PROXY (ex.: http://visao-warp:1080, saída para o YouTube), VISAO_CAMS
(ids separados por vírgula), VISAO_INTERVALO (s entre análises, 1.0), VISAO_OCIOSO (s, 60), VISAO_YOLO (pesos),
VISAO_DEMOS (pasta com vídeos já processados, ex.: leitura de placa).
"""
import asyncio, json, os, subprocess, threading, time
from collections import deque

import cv2
import numpy as np
from aiohttp import web

from .cameras import CAMERAS, MODOS

AQUI = os.path.dirname(os.path.abspath(__file__))
PROXY = os.environ.get('VISAO_PROXY', '').strip()
INTERVALO = float(os.environ.get('VISAO_INTERVALO', '1.0'))
OCIOSO = float(os.environ.get('VISAO_OCIOSO', '60'))
YOLO_PESOS = os.environ.get('VISAO_YOLO', 'yolo11n.pt')
DEMOS = os.environ.get('VISAO_DEMOS', '/data/demos')
if PROXY:  # o HLS do YouTube só abre do mesmo IP que resolveu o link: leitura também passa pelo proxy
    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = f'http_proxy;{PROXY}'

CORES = {'pessoas': (80, 220, 120), 'carros': (0, 214, 255), 'avioes': (255, 170, 60), 'calor': (80, 220, 120)}
_yolo = None
_yolo_lock = threading.Lock()
_clip = None
_clip_lock = threading.Lock()

CLIMA = [('CHOVENDO', 'a photo of a street in heavy rain with raindrops and umbrellas'),
         ('CHÃO MOLHADO', 'a photo of a wet street with reflections after the rain'),
         ('SOL', 'a photo of a city skyline on a sunny day with blue sky and a few white clouds'),
         ('SECO, DE DIA', 'a photo of a dry street on a sunny day'),
         ('SECO, DE NOITE', 'a photo of a dry street at night with city lights'),
         ('NUBLADO', 'a photo of a city under a cloudy grey sky')]


def yolo():
    global _yolo
    if _yolo is None:
        from ultralytics import YOLO
        _yolo = YOLO(YOLO_PESOS)
    return _yolo


def clip():
    """Classificador por texto (CLIP): olha a imagem e diz qual frase combina mais."""
    global _clip
    with _clip_lock:
        if _clip is None:
            from transformers import CLIPModel, CLIPProcessor
            nome = 'openai/clip-vit-base-patch32'
            _clip = (CLIPModel.from_pretrained(nome).eval(), CLIPProcessor.from_pretrained(nome))
    return _clip


def resolve(url):
    cmd = ['yt-dlp', '-q', '--no-warnings', '--js-runtimes', 'node', '-g', '-f', 'bv*[height<=720]/best[height<=720]/best']
    if PROXY:
        cmd += ['--proxy', PROXY]
    r = subprocess.run(cmd + [url], capture_output=True, text=True, timeout=120)
    linhas = [l for l in r.stdout.splitlines() if l.startswith('http')]
    if not linhas:
        raise RuntimeError(r.stderr.strip()[-200:] or 'sem stream')
    return linhas[0]


class Cam:
    def __init__(self, c):
        self.__dict__.update(c)
        self.modo_padrao = self.modo
        self.quadro = None; self.jpg = None; self.visto = 0.0
        self.estado = dict(status='parada', contagem=None, rotulo='', hist=[])
        self.calor = None; self.hist = deque(maxlen=120)
        threading.Thread(target=self.ler, daemon=True).start()
        threading.Thread(target=self.analisar, daemon=True).start()

    def ativa(self):
        return time.time() - self.visto < OCIOSO

    def ler(self):
        while True:
            if not self.ativa():
                self.estado['status'] = 'parada'; self.quadro = None
                time.sleep(1); continue
            try:
                self.estado['status'] = 'conectando'
                cap = cv2.VideoCapture(resolve(self.url), cv2.CAP_FFMPEG)
                if not cap.isOpened():
                    raise RuntimeError('não abriu a transmissão')
                self.estado['status'] = 'ao vivo'
                while self.ativa():
                    ok, fr = cap.read()
                    if not ok:
                        break
                    h, w = fr.shape[:2]
                    lw = max(960, getattr(self, 'imgsz', 640)); self.quadro = cv2.resize(fr, (lw, int(h * lw / w)))
                cap.release()
                if self.ativa():
                    self.estado['status'] = 'reconectando'
            except Exception as e:  # transmissão caiu ou link mudou: tenta de novo
                self.estado['status'] = f'erro: {str(e)[:80]}'
                time.sleep(10)
            time.sleep(2)

    def analisar(self):
        while True:
            fr = self.quadro
            if fr is None or not self.ativa():
                time.sleep(.5); continue
            t0 = time.time()
            img = fr.copy()
            m = MODOS[self.modo]
            try:
                if m['classes']:
                    with _yolo_lock:
                        r = yolo().predict(img, classes=m['classes'], conf=.2, imgsz=getattr(self, 'imgsz', 640), verbose=False)[0]
                    caixas = r.boxes.xyxy.cpu().numpy().astype(int) if r.boxes is not None else []
                    n = len(caixas)
                    if self.modo == 'calor':
                        if self.calor is None or self.calor.shape[:2] != img.shape[:2]:
                            self.calor = np.zeros(img.shape[:2], np.float32)
                        self.calor *= .985
                        for x1, y1, x2, y2 in caixas:
                            cv2.circle(self.calor, ((x1 + x2) // 2, y2), 18, 1.0, -1)
                        cm = cv2.applyColorMap(np.clip(cv2.GaussianBlur(self.calor, (0, 0), 15) * 40, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                        img = cv2.addWeighted(img, .65, cm, .35, 0)
                    cor = CORES.get(self.modo, (255, 255, 255))
                    for x1, y1, x2, y2 in caixas:
                        cv2.rectangle(img, (x1, y1), (x2, y2), cor, 2)
                    nome = 'pessoas' if self.modo in ('pessoas', 'calor') else 'aviões' if self.modo == 'avioes' else 'veículos'
                    self.estado.update(contagem=n, rotulo=f'{n} {nome} na tela agora')
                    self.hist.append(n)
                elif self.modo == 'clima':
                    import torch
                    mod, proc = clip()
                    ent = proc(text=[t for _, t in CLIMA], images=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), return_tensors='pt', padding=True)
                    with torch.no_grad():
                        p = mod(**ent).logits_per_image.softmax(-1)[0].tolist()
                    i = int(np.argmax(p))
                    self.estado.update(contagem=None, rotulo=f'{CLIMA[i][0]} · {p[i]*100:.0f}% de certeza')
                else:
                    self.estado.update(contagem=None, rotulo='imagem crua, sem IA')
            except Exception as e:
                self.estado['rotulo'] = f'erro na IA: {str(e)[:60]}'
            self.estado['hist'] = list(self.hist)[-60:]
            self.estado['ms'] = int((time.time() - t0) * 1000)
            self.jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 78])[1].tobytes()
            time.sleep(max(0, INTERVALO - (time.time() - t0)))


CAMS = {}


async def index(_):
    return web.FileResponse(os.path.join(AQUI, 'index.html'), headers={'Cache-Control': 'no-cache'})


async def saude(_):
    return web.json_response(dict(ok=True, cams=len(CAMS), ativas=sum(c.ativa() for c in CAMS.values())))


async def lista(_):
    agora = time.time()
    for c in CAMS.values():  # quem está com o painel aberto mantém as câmeras ligadas
        c.visto = agora
    return web.json_response([dict(id=c.id, nome=c.nome, url=c.url, modo=c.modo, **c.estado) for c in CAMS.values()],
                             dumps=lambda o: json.dumps(o, ensure_ascii=False))


async def modos(_):
    return web.json_response({k: v['rotulo'] for k, v in MODOS.items()}, dumps=lambda o: json.dumps(o, ensure_ascii=False))


async def troca(req):
    c = CAMS.get(req.match_info['id']); m = req.match_info['modo']
    if c is None or m not in MODOS:
        raise web.HTTPNotFound()
    c.modo = m; c.hist.clear(); c.calor = None
    return web.json_response(dict(ok=True))


async def mjpeg(req):
    c = CAMS.get(req.match_info['id'])
    if c is None:
        raise web.HTTPNotFound()
    resp = web.StreamResponse(headers={'Content-Type': 'multipart/x-mixed-replace; boundary=f', 'Cache-Control': 'no-cache',
                                       'X-Accel-Buffering': 'no'})
    await resp.prepare(req)
    ult = None
    try:
        while True:
            c.visto = time.time()
            if c.jpg is not None and c.jpg is not ult:
                ult = c.jpg
                await resp.write(b'--f\r\nContent-Type: image/jpeg\r\n\r\n' + ult + b'\r\n')
            await asyncio.sleep(.2)
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    return resp


async def demos(_):
    itens = []
    if os.path.isdir(DEMOS):
        for f in sorted(os.listdir(DEMOS)):
            if f.endswith('.mp4'):
                meta = os.path.join(DEMOS, f[:-4] + '.json')
                info = json.load(open(meta, encoding='utf-8')) if os.path.exists(meta) else {}
                itens.append(dict(arquivo=f, titulo=info.get('titulo', f[:-4].replace('_', ' ')), texto=info.get('texto', '')))
    return web.json_response(itens, dumps=lambda o: json.dumps(o, ensure_ascii=False))


def criar_app(cams=None):
    quero = cams or [x for x in os.environ.get('VISAO_CAMS', '').split(',') if x] or [c['id'] for c in CAMERAS[:6]]
    for c in CAMERAS:
        if c['id'] in quero and c['id'] not in CAMS:
            CAMS[c['id']] = Cam(c)
    app = web.Application()
    app.add_routes([web.get('/', index), web.get('/health', saude), web.get('/api/cams', lista), web.get('/api/modos', modos),
                    web.post('/api/cams/{id}/modo/{modo}', troca), web.get('/mjpeg/{id}', mjpeg), web.get('/api/demos', demos)])
    if os.path.isdir(DEMOS):
        app.router.add_static('/demos/', DEMOS)
    return app


def main():
    web.run_app(criar_app(), host='0.0.0.0', port=int(os.environ.get('VISAO_PORTA', '8000')), print=None)


if __name__ == '__main__':
    main()
