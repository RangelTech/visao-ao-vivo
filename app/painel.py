"""Visão ao vivo: câmeras públicas do mundo com visão computacional trocável por câmera (CPU).

Cada câmera tem três threads: uma lê a transmissão (link do YouTube resolvido pelo yt-dlp, HLS lido pelo FFmpeg do
OpenCV), outra aplica a IA escolhida e a terceira toca o vídeo. O navegador recebe HLS (ou MJPEG) e o estado em JSON.

Economia: a câmera só lê e analisa enquanto alguém está olhando (MJPEG aberto ou painel consultando nos últimos
VISAO_OCIOSO segundos). Sem ninguém, larga a conexão e a CPU fica livre.

Variáveis: VISAO_PORTA (8000), VISAO_PROXY (ex.: http://visao-warp:1080, saída para o YouTube), VISAO_CAMS
(ids separados por vírgula), VISAO_INTERVALO (s entre análises, 1.0), VISAO_OCIOSO (s, 60), VISAO_YOLO (pesos),
VISAO_DEMOS (pasta com vídeos já processados, ex.: leitura de placa), VISAO_ATRASO (s, 8), VISAO_FPS (15), VISAO_HLS,
VISAO_YT_COOKIES (cookies de uma conta logada, formato Netscape).

Vídeo fluido: o YouTube entrega ~5 s de vídeo de uma vez e some por ~5 s. O painel guarda os quadros com o tempo da
transmissão e toca num relógio fixo VISAO_ATRASO s atrás, com as caixas da IA deslizando entre um quadro-chave e outro,
e o ffmpeg empacota em HLS (H.264) para o navegador. O MJPEG continua como reserva.
"""
import asyncio, glob, json, os, shutil, subprocess, tempfile, threading, time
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
ATRASO = float(os.environ.get('VISAO_ATRASO', '8'))  # s atrás do ao vivo: cobre o pedaço de ~5 s que o YouTube entrega de uma vez
FPS = int(os.environ.get('VISAO_FPS', '15'))  # 15 divide os 30 quadros/s das transmissões: sem quadro repetido
SAIDA = (854, 480)
COOKIES = os.environ.get('VISAO_YT_COOKIES', '')  # sessão logada: o YouTube barra IP de datacenter ("não sou robô")
HLS = os.environ.get('VISAO_HLS', os.path.join(os.environ.get('TMPDIR', '/tmp'), 'visao_hls'))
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
    if COOKIES and os.path.exists(COOKIES):  # cópia gravável: o yt-dlp regrava o arquivo e o original é só leitura
        copia = os.path.join(tempfile.gettempdir(), f'yt_cookies_{threading.get_ident()}.txt')
        shutil.copyfile(COOKIES, copia)
        cmd += ['--cookies', copia]
    r = subprocess.run(cmd + [url], capture_output=True, text=True, timeout=120)
    linhas = [l for l in r.stdout.splitlines() if l.startswith('http')]
    if not linhas:
        raise RuntimeError(r.stderr.strip()[-200:] or 'sem stream')
    return linhas[0]


def _casa(a, b):
    """Liga cada caixa de a à caixa mais próxima de b (centro), dentro de um limite proporcional ao tamanho."""
    pares, usados = [], set()
    if len(a) == 0 or len(b) == 0:
        return pares
    ca = (a[:, :2] + a[:, 2:]) / 2; cb = (b[:, :2] + b[:, 2:]) / 2
    d = np.linalg.norm(ca[:, None] - cb[None], axis=2)
    lim = np.maximum(np.hypot(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]) * 1.5, .04)
    for i, j in sorted(((i, j) for i in range(len(a)) for j in range(len(b))), key=lambda ij: d[ij]):
        if d[i, j] > lim[i]:
            break
        if i in usados or ('b', j) in usados:
            continue
        usados.add(i); usados.add(('b', j)); pares.append((i, j))
    return pares


class Cam:
    """Três threads: ler (guarda quadros com o tempo da transmissão), analisar (IA em quadros-chave à frente do que
    está tocando) e tocar (relógio fixo, ATRASO s atrás do ao vivo, caixas interpoladas, sai em HLS pelo ffmpeg)."""

    def __init__(self, c):
        self.__dict__.update(c)
        self.modo_padrao = self.modo
        self.jpg = None; self.visto = 0.0
        self.estado = dict(status='parada', contagem=None, rotulo='', hist=[])
        self.calor = None; self.hist = deque(maxlen=120)
        self.buf = deque(); self.chaves = deque(maxlen=90); self.geracao = 0
        self.relogio = None; self.exibe = None; self.video = False
        threading.Thread(target=self.ler, daemon=True).start()
        threading.Thread(target=self.analisar, daemon=True).start()
        threading.Thread(target=self.tocar, daemon=True).start()

    def ativa(self):
        return time.time() - self.visto < OCIOSO

    def zera(self):
        self.buf.clear(); self.chaves.clear(); self.geracao += 1

    def ler(self):
        while True:
            if not self.ativa():
                self.estado['status'] = 'parada'
                if self.buf:
                    self.zera()
                time.sleep(1); continue
            try:
                self.estado['status'] = 'conectando'
                cap = cv2.VideoCapture(resolve(self.url), cv2.CAP_FFMPEG)
                if not cap.isOpened():
                    raise RuntimeError('não abriu a transmissão')
                self.zera(); quer = None; n = 0
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                while self.ativa():
                    ok, fr = cap.read()
                    if not ok:
                        break
                    n += 1
                    pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 or n / fps
                    if quer is not None and pts < quer - .004:
                        continue
                    quer = (quer + 1 / FPS) if quer is not None and pts - quer < 1 else pts + 1 / FPS
                    h, w = fr.shape[:2]
                    if w > 1280:
                        fr = cv2.resize(fr, (1280, int(h * 1280 / w)))
                    self.buf.append((pts, cv2.imencode('.jpg', fr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()))
                    self.estado['status'] = 'ao vivo'
                    piso = (self.relogio if self.relogio is not None else pts - ATRASO) - 2
                    while self.buf and (self.buf[0][0] < piso or pts - self.buf[0][0] > ATRASO + 20):
                        self.buf.popleft()
                cap.release()
                if self.ativa():
                    self.estado['status'] = 'reconectando'
            except Exception as e:  # transmissão caiu ou link mudou: tenta de novo
                self.estado['status'] = f'erro: {str(e)[:80]}'
                time.sleep(10)
            time.sleep(2)

    def analisar(self):
        prox, ger = None, -1
        while True:
            if not self.ativa() or not self.buf:
                time.sleep(.3); continue
            if ger != self.geracao:
                prox, ger = None, self.geracao
            quadros = list(self.buf)
            novo = quadros[-1][0]
            base = self.relogio if self.relogio is not None else novo - ATRASO
            alvo = max(prox or 0, base + .4)  # sempre à frente do que está tocando
            esc = next((q for q in quadros if q[0] >= alvo), None)
            if esc is None:
                time.sleep(.1); continue
            pts, jpg = esc
            t0 = time.time()
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            m = MODOS[self.modo]; modo = self.modo
            chave = dict(pts=pts, modo=modo, caixas=np.zeros((0, 4), np.float32), calor=None, contagem=None, rotulo='')
            try:
                if m['classes']:
                    with _yolo_lock:
                        r = yolo().predict(img, classes=m['classes'], conf=.2, imgsz=getattr(self, 'imgsz', 640), verbose=False)[0]
                    cx = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
                    n = len(cx)
                    chave['caixas'] = (cx / [w, h, w, h]).astype(np.float32) if n else chave['caixas']
                    if modo == 'calor':
                        if self.calor is None:
                            self.calor = np.zeros((SAIDA[1] // 2, SAIDA[0] // 2), np.float32)
                        self.calor *= .985
                        ch, cw = self.calor.shape
                        for x1, y1, x2, y2 in chave['caixas']:
                            cv2.circle(self.calor, (int((x1 + x2) / 2 * cw), int(y2 * ch)), 9, 1.0, -1)
                        cm = cv2.applyColorMap(np.clip(cv2.GaussianBlur(self.calor, (0, 0), 8) * 40, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                        chave['calor'] = cv2.resize(cm, SAIDA)
                    nome = 'pessoas' if modo in ('pessoas', 'calor') else 'aviões' if modo == 'avioes' else 'veículos'
                    chave.update(contagem=n, rotulo=f'{n} {nome} na tela agora')
                    self.hist.append(n)
                elif modo == 'clima':
                    import torch
                    mod, proc = clip()
                    ent = proc(text=[t for _, t in CLIMA], images=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), return_tensors='pt', padding=True)
                    with torch.no_grad():
                        p = mod(**ent).logits_per_image.softmax(-1)[0].tolist()
                    i = int(np.argmax(p))
                    chave['rotulo'] = f'{CLIMA[i][0]} · {p[i]*100:.0f}% de certeza'
                else:
                    chave['rotulo'] = 'imagem crua, sem IA'
            except Exception as e:
                chave['rotulo'] = f'erro na IA: {str(e)[:60]}'
            if ger == self.geracao:
                self.chaves.append(chave)
            self.estado['hist'] = list(self.hist)[-60:]
            self.estado['ms'] = int((time.time() - t0) * 1000)
            prox = pts + (INTERVALO if m['classes'] else max(INTERVALO, 3))

    def caixas_em(self, t):
        """Caixas no instante t: entre dois quadros-chave, cada caixa desliza da posição antiga para a nova."""
        ch = list(self.chaves)
        k0 = next((k for k in reversed(ch) if k['pts'] <= t), None)
        if k0 is None:
            return None, np.zeros((0, 4), np.float32)
        k1 = next((k for k in ch if k['pts'] > t), None)
        if k1 is None or k1['modo'] != k0['modo']:
            return k0, k0['caixas']
        a = (t - k0['pts']) / max(k1['pts'] - k0['pts'], 1e-3)
        A, B = k0['caixas'], k1['caixas']
        pares = _casa(A, B)
        fora_a = set(range(len(A))) - {i for i, _ in pares}; fora_b = set(range(len(B))) - {j for _, j in pares}
        out = [A[i] * (1 - a) + B[j] * a for i, j in pares]
        out += [A[i] for i in fora_a] if a < .5 else [B[j] for j in fora_b]
        return k0, np.array(out, np.float32).reshape(-1, 4)

    def _ffmpeg(self, pasta):
        for f in glob.glob(os.path.join(pasta, '*')):
            os.remove(f)
        cmd = ['ffmpeg', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SAIDA[0]}x{SAIDA[1]}', '-r', str(FPS),
               '-i', '-', '-c:v', 'libx264', '-preset', 'superfast', '-tune', 'zerolatency', '-crf', '27', '-maxrate', '1200k',
               '-bufsize', '2400k', '-g', str(FPS * 2), '-keyint_min', str(FPS * 2), '-sc_threshold', '0', '-pix_fmt', 'yuv420p',
               '-f', 'hls', '-hls_time', '2', '-hls_list_size', '6', '-hls_flags', 'delete_segments+independent_segments+omit_endlist',
               '-hls_segment_filename', os.path.join(pasta, 's%06d.ts'), os.path.join(pasta, 'index.m3u8')]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def tocar(self):
        pasta = os.path.join(HLS, self.id); os.makedirs(pasta, exist_ok=True)
        proc = None; quadro = None; ger = -1; passo = 1 / FPS; prox = time.time(); n = 0
        while True:
            if not self.ativa():
                if proc:
                    proc.stdin.close(); proc.terminate(); proc = None
                self.relogio = None; self.exibe = None; self.video = False; quadro = None
                time.sleep(.5); prox = time.time(); continue
            if ger != self.geracao:
                ger, self.relogio = self.geracao, None
            quadros = list(self.buf)
            if self.relogio is None and quadros and quadros[-1][0] - quadros[0][0] >= ATRASO:
                self.relogio = quadros[-1][0] - ATRASO
            if self.relogio is None and quadro is None:
                time.sleep(.2); prox = time.time(); continue
            if self.relogio is not None and quadros:
                novo = quadros[-1][0]
                if novo - self.relogio > ATRASO + 8:  # ficou para trás demais (CPU engasgou): pula
                    self.relogio = novo - ATRASO
                if self.relogio + passo < novo - .2:  # só anda se tem quadro guardado (senão segura a imagem)
                    self.relogio += passo
                esc = None
                for q in quadros:
                    if q[0] > self.relogio + passo / 2:
                        break
                    esc = q
                if esc is not None:
                    img = cv2.resize(cv2.imdecode(np.frombuffer(esc[1], np.uint8), cv2.IMREAD_COLOR), SAIDA)
                    k0, cx = self.caixas_em(self.relogio)
                    if k0 is not None:
                        if k0.get('calor') is not None:
                            img = cv2.addWeighted(img, .65, k0['calor'], .35, 0)
                        cor = CORES.get(k0['modo'], (255, 255, 255))
                        for x1, y1, x2, y2 in (cx * [SAIDA[0], SAIDA[1], SAIDA[0], SAIDA[1]]).astype(int):
                            cv2.rectangle(img, (x1, y1), (x2, y2), cor, 2, cv2.LINE_AA)
                        self.exibe = dict(contagem=k0['contagem'], rotulo=k0['rotulo'])
                    quadro = img
            if quadro is None:
                time.sleep(.1); continue
            if proc is None or proc.poll() is not None:
                proc = self._ffmpeg(pasta)
            try:
                proc.stdin.write(quadro.tobytes())
            except (BrokenPipeError, OSError):
                proc = None; continue
            n += 1
            if n % 3 == 0:
                self.jpg = cv2.imencode('.jpg', quadro, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
            if not self.video and os.path.exists(os.path.join(pasta, 'index.m3u8')):
                self.video = True
            prox += passo
            espera = prox - time.time()
            if espera > 0:
                time.sleep(espera)
            elif espera < -1:
                prox = time.time()


CAMS = {}


async def index(_):
    return web.FileResponse(os.path.join(AQUI, 'index.html'), headers={'Cache-Control': 'no-cache'})


async def saude(_):
    return web.json_response(dict(ok=True, cams=len(CAMS), ativas=sum(c.ativa() for c in CAMS.values())))


async def lista(_):
    agora = time.time()
    for c in CAMS.values():  # quem está com o painel aberto mantém as câmeras ligadas
        c.visto = agora
    return web.json_response([dict(id=c.id, nome=c.nome, url=c.url, modo=c.modo, video=c.video, atraso=round(ATRASO + 4),
                                  **{**c.estado, **(c.exibe or {})}) for c in CAMS.values()],
                             dumps=lambda o: json.dumps(o, ensure_ascii=False))


async def modos(_):
    return web.json_response({k: v['rotulo'] for k, v in MODOS.items()}, dumps=lambda o: json.dumps(o, ensure_ascii=False))


async def troca(req):
    c = CAMS.get(req.match_info['id']); m = req.match_info['modo']
    if c is None or m not in MODOS:
        raise web.HTTPNotFound()
    c.modo = m; c.hist.clear(); c.calor = None
    c.chaves.clear()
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


async def hls(req):
    c = CAMS.get(req.match_info['id']); arq = req.match_info['arq']
    if c is None or '/' in arq or '..' in arq or not (arq.endswith('.m3u8') or arq.endswith('.ts')):
        raise web.HTTPNotFound()
    c.visto = time.time()
    p = os.path.join(HLS, c.id, arq)
    if not os.path.exists(p):
        raise web.HTTPNotFound()
    tipo = 'application/vnd.apple.mpegurl' if arq.endswith('.m3u8') else 'video/mp2t'
    return web.FileResponse(p, headers={'Content-Type': tipo, 'Cache-Control': 'no-cache' if arq.endswith('.m3u8') else 'max-age=60'})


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
                    web.post('/api/cams/{id}/modo/{modo}', troca), web.get('/mjpeg/{id}', mjpeg), web.get('/hls/{id}/{arq}', hls),
                    web.get('/api/demos', demos)])
    if os.path.isdir(DEMOS):
        app.router.add_static('/demos/', DEMOS)
    return app


def main():
    web.run_app(criar_app(), host='0.0.0.0', port=int(os.environ.get('VISAO_PORTA', '8000')), print=None)


if __name__ == '__main__':
    main()
