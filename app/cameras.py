# Câmeras públicas ao vivo (publicadas de propósito pelo dono: transmissão no YouTube, órgão de trânsito, webcam de turismo).
# grade: a imagem é cortada em pedaços (com sobra) e cada pedaço vai ao YOLO em 640 px, para achar gente e carro pequeno
# ao longe; ignora: retângulos (frações da tela) com letreiro da própria transmissão, onde caixa nenhuma vale.
# Nunca câmera particular achada por varredura/senha padrão (isso é invasão). Fonte e link ficam visíveis no painel.
CAMERAS = [
    dict(id='shibuya', nome='Tóquio · cruzamento de Shibuya', url='https://www.youtube.com/watch?v=dfVK7ld38Ys', modo='pessoas', grade=(4, 3), conf=.08),
    dict(id='nyc', nome='Nova York · skyline do Brooklyn', url='https://www.youtube.com/watch?v=VGnFLdQW39A', modo='clima'),
    dict(id='goiania', nome='Goiânia · câmera da cidade', url='https://www.youtube.com/watch?v=UTcMIsu_caw', modo='clima'),
    dict(id='bc', nome='Balneário Camboriú · Av. Atlântica', url='https://www.youtube.com/watch?v=UVAMEAzdEaI', modo='carros', grade=(3, 2), conf=.15),
    dict(id='ponte', nome='Ponte da Amizade · fronteira BR/PY', url='https://www.youtube.com/watch?v=SoTSh9bKyaQ', modo='carros', grade=(3, 2), conf=.15,
         ignora=[(0, 0, .46, .09), (.02, .67, .37, .97), (.76, .86, .99, .97)]),
    dict(id='lax', nome='Los Angeles · aeroporto LAX', url='https://www.youtube.com/watch?v=n4I0d44oBEs', modo='avioes'),
    dict(id='itajai', nome='Itajaí · viaduto BR-101', url='https://www.youtube.com/watch?v=NwbOe1Mb__M', modo='carros', grade=(3, 2), conf=.15),
    dict(id='dublin', nome='Dublin · EarthCam', url='https://www.youtube.com/watch?v=3nyPER2kzqk', modo='calor'),
    dict(id='vegas', nome='Las Vegas · Fremont Street', url='https://www.youtube.com/watch?v=ZvYvZLfPatQ', modo='pessoas', grade=(3, 2)),
]

MODOS = {
    'pessoas': dict(rotulo='Contar pessoas', classes=[0]),
    'carros': dict(rotulo='Contar veículos', classes=[2, 3, 5, 7]),
    'avioes': dict(rotulo='Aviões', classes=[4]),
    'calor': dict(rotulo='Mapa de calor', classes=[0]),
    'clima': dict(rotulo='Tá chovendo?', classes=[]),
    'cru': dict(rotulo='Sem IA', classes=[]),
}
