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
transmissão e toca num relógio fixo VISAO_ATRASO s atrás, com as caixas da IA seguindo o movimento (fluxo óptico) entre um quadro-chave e outro,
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


def _recortes(w, h, m, n, sobra=.25):
    """Pedaços de uma grade m x n, cada um 25% maior que a casa para quem está na divisa caber inteiro em algum."""
    if m * n == 1:
        return [(0, 0, w, h)]
    tw, th = min(w, int(w / m * (1 + sobra))), min(h, int(h / n * (1 + sobra)))
    return [(max(0, min(int(i * w / m - (tw - w / m) / 2), w - tw)), max(0, min(int(j * h / n - (th - h / n) / 2), h - th)), tw, th)
            for i in range(m) for j in range(n)]


def detectar(img, classes, grade=(1, 1), conf=.2, ignora=()):
    """YOLO por pedaços (todos num lote) e junção: NMS e, entre duas caixas em que a menor está quase toda dentro da
    maior (pessoa cortada na borda de um pedaço), fica a de maior nota. Devolve caixas em frações da imagem."""
    h, w = img.shape[:2]
    rc = _recortes(w, h, *grade)
    with _yolo_lock:
        rs = yolo().predict([img[y:y + th, x:x + tw] for x, y, tw, th in rc], classes=classes, conf=conf, imgsz=640, verbose=False)
    bx, sc = [], []
    for (x, y, _, _), r in zip(rc, rs):
        if r.boxes is not None and len(r.boxes):
            b = r.boxes.xyxy.cpu().numpy() + [x, y, x, y]
            bx.append(b); sc.append(r.boxes.conf.cpu().numpy())
    if not bx:
        return np.zeros((0, 4), np.float32)
    b = np.concatenate(bx); s = np.concatenate(sc)
    if len(rc) > 1:
        keep = cv2.dnn.NMSBoxes([[float(a), float(c), float(d - a), float(e - c)] for a, c, d, e in b], s.tolist(), conf, .45)
        idx = np.array(keep).reshape(-1)
        b, s = b[idx], s[idx]
        ordem = np.argsort(-s); fica = []
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        for i in ordem:
            ok = True
            for j in fica:
                iw = min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0]); ih = min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1])
                if iw > 0 and ih > 0 and iw * ih / max(min(area[i], area[j]), 1) > .7:
                    ok = False; break
            if ok:
                fica.append(i)
        b = b[fica]
    b = (b / [w, h, w, h]).astype(np.float32)
    if ignora and len(b):
        cx = (b[:, 0] + b[:, 2]) / 2; cy = (b[:, 1] + b[:, 3]) / 2
        fora = np.ones(len(b), bool)
        for x1, y1, x2, y2 in ignora:
            fora &= ~((cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2))
        b = b[fora]
    return b


def seguir(cx, g0, g1):
    """Leva as caixas (frações) do quadro cinza g0 ao g1 pelo fluxo óptico (Lucas-Kanade): 9 pontos no miolo de cada
    caixa, a caixa anda a mediana do que os pontos andaram. Caixa sem ponto achado fica onde estava."""
    if len(cx) == 0:
        return cx
    h, w = g0.shape
    px = cx * [w, h, w, h]
    f = np.array([.3, .5, .7], np.float32)
    xs = px[:, 0:1] + (px[:, 2:3] - px[:, 0:1]) * f; ys = px[:, 1:2] + (px[:, 3:4] - px[:, 1:2]) * f
    pts = np.stack([np.repeat(xs, 3, 1), np.tile(ys, (1, 3))], 2).reshape(-1, 1, 2).astype(np.float32)
    nov, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, winSize=(15, 15), maxLevel=3)
    d = (nov - pts).reshape(len(cx), 9, 2); st = st.reshape(len(cx), 9).astype(bool)
    out = px.copy()
    for i in range(len(cx)):
        if st[i].any():
            dx, dy = np.median(d[i][st[i]], 0)
            out[i] += [dx, dy, dx, dy]
    out /= [w, h, w, h]
    cxm = (out[:, 0] + out[:, 2]) / 2; cym = (out[:, 1] + out[:, 3]) / 2
    return out[(cxm > 0) & (cxm < 1) & (cym > 0) & (cym < 1)].astype(np.float32)


class Cam:
    """Três threads: ler (guarda quadros com o tempo da transmissão), analisar (IA em quadros-chave à frente do que
    está tocando) e tocar (relógio fixo, ATRASO s atrás do ao vivo, sai em HLS pelo ffmpeg). Cada quadro-chave traz as
    caixas daquele instante; entre um e outro, as caixas seguem o movimento da imagem pelo fluxo óptico."""

    def __init__(self, c):
        self.__dict__.update(c)
        self.modo_padrao = self.modo
        self.jpg = None; self.visto = 0.0
        self.estado = dict(status='parada', contagem=None, rotulo='', hist=[])
        self.calor = None; self.hist = deque(maxlen=120)
        self.buf = deque(); self.chaves = deque(maxlen=90); self.geracao = 0
        self.relogio = None; self.exibe = None; self.video = False; self.lat = 1.0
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
                self.zera(); quer = None; n = 0; cheio = -9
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
                    grande = None  # tamanho cheio só a cada 0,4 s, para a IA; o que toca já vai no tamanho de saída
                    if pts - cheio >= .4:
                        cheio = pts; grande = cv2.imencode('.jpg', fr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                    sai = cv2.imencode('.jpg', cv2.resize(fr, SAIDA, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                    self.buf.append((pts, sai, grande))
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
            alvo = max(prox or 0, base + max(.5, 1.5 * self.lat))  # à frente do que toca, com folga do tempo que a IA leva
            esc = next((q for q in quadros if q[0] >= alvo and q[2] is not None), None)
            if esc is None:
                time.sleep(.1); continue
            pts, _, jpg = esc
            t0 = time.time()
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            m = MODOS[self.modo]; modo = self.modo
            chave = dict(pts=pts, modo=modo, caixas=np.zeros((0, 4), np.float32), calor=None, contagem=None, rotulo='')
            try:
                if m['classes']:
                    chave['caixas'] = detectar(img, m['classes'], getattr(self, 'grade', (1, 1)), getattr(self, 'conf', .2),
                                               getattr(self, 'ignora', ()))
                    n = len(chave['caixas'])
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
            self.lat = .7 * self.lat + .3 * (time.time() - t0)
            prox = pts + (INTERVALO if m['classes'] else max(INTERVALO, 15))  # clima muda devagar: poupa CPU

    def chave_em(self, t, desde=-1e9):
        """Quadro-chave mais novo até o instante t (e depois do último corte de cena)."""
        return next((k for k in reversed(list(self.chaves)) if desde <= k['pts'] <= t + .5 / FPS), None)

    def _ffmpeg(self, pasta):
        for f in glob.glob(os.path.join(pasta, '*')):
            os.remove(f)
        cmd = ['ffmpeg', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SAIDA[0]}x{SAIDA[1]}', '-r', str(FPS),
               '-i', '-', '-c:v', 'libx264', '-preset', 'ultrafast', '-tune', 'zerolatency', '-crf', '27', '-maxrate', '1200k',
               '-bufsize', '2400k', '-g', str(FPS * 2), '-keyint_min', str(FPS * 2), '-sc_threshold', '0', '-pix_fmt', 'yuv420p',
               '-f', 'hls', '-hls_time', '2', '-hls_list_size', '6', '-hls_flags', 'delete_segments+independent_segments+omit_endlist',
               '-hls_segment_filename', os.path.join(pasta, 's%06d.ts'), os.path.join(pasta, 'index.m3u8')]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def tocar(self):
        pasta = os.path.join(HLS, self.id); os.makedirs(pasta, exist_ok=True)
        proc = None; quadro = None; ger = -1; passo = 1 / FPS; prox = time.time(); n = 0
        cinzas = deque(maxlen=FPS * 4); base = None; cx = np.zeros((0, 4), np.float32); ult = None; corte = -1e9
        while True:
            if not self.ativa():
                if proc:
                    proc.stdin.close(); proc.terminate(); proc = None
                self.relogio = None; self.exibe = None; self.video = False; quadro = None
                cinzas.clear(); base = None; ult = None; corte = -1e9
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
                if esc is not None and esc[0] != ult:
                    ult = esc[0]
                    img = cv2.imdecode(np.frombuffer(esc[1], np.uint8), cv2.IMREAD_COLOR)
                    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    mini = cv2.resize(g, (107, 60))
                    dif = lambda i: cv2.absdiff(mini, cv2.resize(cinzas[i][1], (107, 60))).mean()
                    # troca seca ou com zoom/fusão (meio segundo); câmera parada fica abaixo de 7 (medido em Shibuya)
                    if cinzas and (dif(-1) > 20 or (len(cinzas) >= 8 and dif(-8) > 20)):
                        corte = esc[0]; cinzas.clear()  # a transmissão trocou de câmera: caixas antigas não valem mais
                    k0 = self.chave_em(esc[0], corte)
                    if k0 is not None and k0 is not base:
                        # quadro-chave novo: caixas do instante dele, levadas pelo fluxo até o quadro que vai sair agora
                        base, cx = k0, k0['caixas']
                        hist = [c for c in cinzas if c[0] >= k0['pts'] - .5 / FPS]
                        for (_, a), (_, b) in zip(hist, hist[1:] + [(esc[0], g)]):
                            cx = seguir(cx, a, b)
                    elif base is not None and cinzas:
                        cx = seguir(cx, cinzas[-1][1], g)
                    cinzas.append((esc[0], g))
                    if k0 is None:
                        base, cx = None, np.zeros((0, 4), np.float32)
                    if k0 is not None:
                        if k0.get('calor') is not None:
                            img = cv2.addWeighted(img, .65, k0['calor'], .35, 0)
                        cor = CORES.get(k0['modo'], (255, 255, 255))
                        velha = esc[0] - k0['pts'] > 4  # o fluxo segura uns segundos; além disso a caixa mais engana que ajuda
                        for x1, y1, x2, y2 in ([] if velha else (cx * [SAIDA[0], SAIDA[1], SAIDA[0], SAIDA[1]]).astype(int)):
                            cv2.rectangle(img, (x1, y1), (x2, y2), cor, 1 if y2 - y1 < 28 else 2, cv2.LINE_AA)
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
