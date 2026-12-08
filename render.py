"""Renderizador del vídeo vertical 9:16 (45,0 s, 1080×1920, 30 fps) para Reox Lab.

Compone la simulación de batalla aleatoria en tablero 20×20 de ``simulacion.py``
(100 torres vs 100 damas, ortogonal con bloqueo vs diagonal y ortogonal con
bloqueo y captura al caer), proyectada en perspectiva 3D inclinada sobre fondo
negro con estelas luminosas que se desvanecen, marcador permanente
«Torres X | Y Damas» con barra proporcional verde/púrpura y contador de
movimientos, desplazamiento completo por el código fuente real, música propia
CC0 1.0 de ``audio.py`` y codificación H.264/AAC.

Fases del vídeo (45,0 s = 1 350 fotogramas):
    0,0–12,0 s: panel de código completo (``simulacion.py``) desplazándose de 0 % a 100 %.
   12,0–14,0 s: tablero 20×20 con los dos ejércitos (100 | 100) y «¿Quién gana?».
   14,0–38,0 s: batalla completa (fase masiva y duelo final) con estelas luminosas.
   38,0–42,0 s: fotograma final con ganador en grande, sobrevivientes, movimientos y semilla.
   42,0–45,0 s: resultados medidos y tarjeta de suscripción exclusiva (``@reoxlab``).
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token

from audio import generar_musica_cc0
from simulacion import (
    ALTO_VIDEO_PX,
    ANCHO_VIDEO_PX,
    DAMA,
    DURACION_BATALLA_S,
    DURACION_CODIGO_S,
    DURACION_FINAL_S,
    DURACION_INICIO_S,
    DURACION_VIDEO_S,
    FPS_VIDEO,
    SEMILLA_DEFECTO,
    TAMANO_TABLERO,
    TORRE,
    MovimientoRegistrado,
    ResultadoBatalla,
    calcular_estado_marcador,
    ejecutar_simulacion,
    generar_instantaneas,
)


BASE = Path(__file__).resolve().parent
RUTA_LOGO = BASE / "assets/logo-v2.png"
RUTA_VIDEO = BASE / "video/ajedrez-torres-damas-9x16-v100.mp4"
RUTA_CODIGO = BASE / "simulacion.py"

FUENTE_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FUENTE_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FUENTE_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

ANCHO = ANCHO_VIDEO_PX
ALTO = ALTO_VIDEO_PX
FPS = FPS_VIDEO
TOTAL_FOTOGRAMAS = int(round(DURACION_VIDEO_S * FPS))

# Dimensiones del tablero 2D de alta resolución previo a la proyección 3D.
MARGEN_MARCO_PX = 40
TAMANO_CASILLA_PX = 50
TABLERO_INT_PX = TAMANO_TABLERO * TAMANO_CASILLA_PX  # 1 000 px
TABLERO_TOTAL_PX = TABLERO_INT_PX + 2 * MARGEN_MARCO_PX  # 1 080 px

# Cantidad máxima de estelas simultáneas visibles con desvanecimiento suave.
VENTANA_ESTELA_MOVS = 18

# Paleta institucional y de tablero (fondo negro, verde oscuro, blanco verdoso pálido).
FONDO_NEGRO = (6, 8, 12)
CASILLA_OSCURA = (33, 84, 53)
CASILLA_CLARA = (220, 234, 214)
MARCO_TABLERO = (13, 16, 21)
BORDE_MARCO = (56, 74, 62)

BORDE_ORO = (204, 167, 87, 255)
ORO_BRILLANTE = (255, 209, 102, 255)
ORO_SUAVE = (223, 196, 130, 255)
CREMA_TITULO = (245, 236, 215, 255)
GRIS_TEXTO = (203, 213, 225, 255)
GRIS_TENUE = (148, 163, 184, 255)
BLANCO_PURO = (255, 255, 255, 255)
VERDE_TORRE = (46, 196, 114, 255)
VERDE_BARRA = (34, 166, 92, 255)
PURPURA_DAMA = (202, 138, 255, 255)
PURPURA_BARRA = (147, 51, 234, 255)
BORDE_PANEL = (42, 54, 80, 255)


@lru_cache(maxsize=24)
def _fuente(ruta: str, tamano: int) -> ImageFont.FreeTypeFont:
    """Carga y memoriza una fuente TrueType para renderizado tipográfico rápido.

    Parámetros:
        ruta: Ruta absoluta al archivo ``.ttf``.
        tamano: Tamaño de fuente en píxeles.

    Devuelve:
        Instancia ``ImageFont.FreeTypeFont``.

    Supuestos y límites:
        El archivo ``ruta`` debe existir en el sistema.
    """
    return ImageFont.truetype(ruta, tamano)


def _fmt_entero(valor: int) -> str:
    """Formatea un entero con separador de miles de espacio fino en estilo métrico.

    Parámetros:
        valor: Número entero a formatear.

    Devuelve:
        Cadena formateada (por ejemplo ``'4 063'``).

    Supuestos y límites:
        Evita puntos o comas ambiguas en separadores de miles.
    """
    return f"{valor:,}".replace(",", " ")


def _texto_centrado(
    dib: ImageDraw.ImageDraw,
    centro_xy: Tuple[float, float],
    texto: str,
    fuente: ImageFont.FreeTypeFont,
    relleno: Tuple[int, int, int, int],
) -> None:
    """Dibuja texto centrado horizontal y verticalmente respecto a ``centro_xy``.

    Parámetros:
        dib: Contexto de dibujo ``ImageDraw`` sobre capa RGBA.
        centro_xy: Coordenadas ``(cx, cy)`` en píxeles.
        texto: Cadena Unicode en español a dibujar.
        fuente: Fuente TrueType cargada.
        relleno: Color RGBA de 8 bits.

    Devuelve:
        ``None``.

    Supuestos y límites:
        Utiliza ``anchor='mm'`` de Pillow para alineación exacta.
    """
    dib.text(centro_xy, texto, font=fuente, fill=relleno, anchor="mm")


@lru_cache(maxsize=4)
def cargar_logo(tamano: int = 148) -> Image.Image:
    """Carga ``assets/logo-v2.png`` y recorta sus esquinas con radio proporcional.

    Parámetros:
        tamano: Lado en píxeles de la imagen cuadrada resultante.

    Devuelve:
        Imagen Pillow ``RGBA`` de tamaño ``(tamano, tamano)``.

    Supuestos y límites:
        ``tamano`` debe ser mayor que 16 píxeles.
    """
    img = (
        Image.open(RUTA_LOGO)
        .convert("RGBA")
        .resize((tamano, tamano), Image.Resampling.LANCZOS)
    )
    mascara = Image.new("L", img.size, 0)
    dib = ImageDraw.Draw(mascara)
    radio = max(12, int(round(tamano * 0.16)))
    dib.rounded_rectangle((0, 0, tamano - 1, tamano - 1), radius=radio, fill=255)
    img.putalpha(mascara)
    return img


def _color_token(tipo: object) -> Tuple[int, int, int]:
    """Asigna colores de alto contraste para resaltado sintáctico de Python.

    Parámetros:
        tipo: Tipo de token emitido por ``pygments.lexers.PythonLexer``.

    Devuelve:
        Tupla RGB en enteros de 8 bits.

    Supuestos y límites:
        Tokens no clasificados utilizan gris claro legible ``(226, 232, 240)``.
    """
    if tipo in Token.Comment:
        return (110, 127, 155)
    if tipo in Token.Keyword:
        return (244, 114, 182)
    if tipo in Token.Name.Function or tipo in Token.Name.Class:
        return (255, 209, 102)
    if tipo in Token.Name.Builtin:
        return (116, 212, 255)
    if tipo in Token.Literal.String:
        return (167, 243, 208)
    if tipo in Token.Literal.Number:
        return (253, 186, 116)
    if tipo in Token.Operator:
        return (147, 197, 253)
    return (226, 232, 240)


@lru_cache(maxsize=1)
def prerenderizar_codigo() -> Tuple[Image.Image, int]:
    """Rasteriza todo ``simulacion.py`` con resaltado de sintaxis y líneas numeradas.

    Parámetros:
        Ninguno.

    Devuelve:
        Tupla ``(imagen_rgb, total_de_lineas)`` lista para recortar y desplazar.

    Supuestos y límites:
        Lee el archivo ``RUTA_CODIGO`` completo en UTF-8.
    """
    codigo = RUTA_CODIGO.read_text(encoding="utf-8")
    lineas = codigo.splitlines()
    n_lineas = len(lineas)

    fuente = _fuente(FUENTE_MONO, 14)
    fuente_num = _fuente(FUENTE_MONO, 13)
    alto_linea = 20
    margen_sup = 20
    margen_inf = 32
    ancho_img = 976
    alto_img = margen_sup + n_lineas * alto_linea + margen_inf

    img = Image.new("RGB", (ancho_img, alto_img), (11, 17, 32))
    dib = ImageDraw.Draw(img)
    lexer = PythonLexer()

    for idx, linea in enumerate(lineas):
        y = margen_sup + idx * alto_linea
        if idx % 2 == 0:
            dib.rectangle((0, y - 2, ancho_img, y + alto_linea - 3), fill=(14, 22, 41))
        dib.text((12, y + 2), f"{idx + 1:3d}", font=fuente_num, fill=(75, 91, 120))

        x = 60
        for ttype, texto in lex(linea, lexer):
            limpio = texto.replace("\n", "")
            if not limpio:
                continue
            dib.text((x, y), limpio, font=fuente, fill=_color_token(ttype))
            bbox = dib.textbbox((x, y), limpio, font=fuente)
            x = bbox[2]
            if x > ancho_img - 14:
                break

    return img, n_lineas


@lru_cache(maxsize=1)
def _plantilla_cabecera_y_pie() -> Image.Image:
    """Construye la capa fija RGBA con el logo v2 arriba y «Simulado con Python» abajo.

    Parámetros:
        Ninguno.

    Devuelve:
        Imagen ``RGBA`` transparente de ``1080 × 1920``.

    Supuestos y límites:
        Se compone al final sobre todas las fases para garantizar presencia constante.
    """
    capa = Image.new("RGBA", (ANCHO, ALTO), (0, 0, 0, 0))
    dib = ImageDraw.Draw(capa)

    dib.rounded_rectangle(
        (38, 38, 1042, 212),
        radius=24,
        fill=(10, 14, 22, 238),
        outline=BORDE_ORO,
        width=3,
    )
    logo = cargar_logo(148)
    capa.alpha_composite(logo, (48, 51))

    _texto_centrado(
        dib,
        (618, 96),
        "100 Torres vs 100 Damas",
        _fuente(FUENTE_SANS_BOLD, 34),
        CREMA_TITULO,
    )
    _texto_centrado(
        dib,
        (618, 152),
        "Tablero 20×20 · Ortogonal vs dama · Python",
        _fuente(FUENTE_SANS_BOLD, 21),
        ORO_SUAVE,
    )

    dib.rounded_rectangle(
        (320, 1838, 760, 1902),
        radius=18,
        fill=(8, 12, 18, 236),
        outline=(42, 54, 80, 225),
        width=2,
    )
    _texto_centrado(
        dib,
        (540, 1870),
        "Simulado con Python",
        _fuente(FUENTE_SANS_BOLD, 28),
        GRIS_TEXTO,
    )
    return capa


@lru_cache(maxsize=1)
def _sprite_torre() -> Image.Image:
    """Genera el sprite RGBA 3D de la torre verde oscuro con borde esmeralda.

    Parámetros:
        Ninguno.

    Devuelve:
        Imagen ``RGBA`` de ``50 × 50 px`` renderizada con supermuestreo 2×.

    Supuestos y límites:
        Mantiene el color fijo verde oscuro con aro esmeralda asignado a la torre.
    """
    s = TAMANO_CASILLA_PX * 2
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    dib = ImageDraw.Draw(img)
    cx = s // 2

    # Sombra proyectada 3D.
    dib.ellipse((14, 20, s - 8, s - 6), fill=(0, 0, 0, 125))
    # Borde exterior oscuro y aro esmeralda nítido para separar de casillas oscuras.
    dib.ellipse((10, 10, s - 10, s - 10), fill=(8, 28, 17, 255))
    dib.ellipse((13, 13, s - 13, s - 13), fill=(52, 176, 102, 255))
    dib.ellipse((19, 19, s - 19, s - 19), fill=(19, 76, 44, 255))
    # Reflejo superior sutil.
    dib.arc((19, 19, s - 19, s - 19), start=205, end=335, fill=(134, 239, 172, 220), width=3)

    # Silueta almenada de la torre en verde pálido luminoso.
    almenas = (
        (cx - 15, 29),
        (cx - 9, 29),
        (cx - 9, 36),
        (cx - 3, 36),
        (cx - 3, 29),
        (cx + 3, 29),
        (cx + 3, 36),
        (cx + 9, 36),
        (cx + 9, 29),
        (cx + 15, 29),
        (cx + 15, 42),
        (cx + 11, 46),
        (cx + 11, 63),
        (cx + 16, 71),
        (cx - 16, 71),
        (cx - 11, 63),
        (cx - 11, 46),
        (cx - 15, 42),
    )
    dib.polygon(almenas, fill=(198, 246, 214, 255))

    return img.resize((TAMANO_CASILLA_PX, TAMANO_CASILLA_PX), Image.Resampling.LANCZOS)


@lru_cache(maxsize=1)
def _sprite_dama() -> Image.Image:
    """Genera el sprite RGBA 3D de la dama púrpura con anillo dorado.

    Parámetros:
        Ninguno.

    Devuelve:
        Imagen ``RGBA`` de ``50 × 50 px`` renderizada con supermuestreo 2×.

    Supuestos y límites:
        Mantiene el color fijo púrpura con anillo dorado asignado a la dama.
    """
    s = TAMANO_CASILLA_PX * 2
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    dib = ImageDraw.Draw(img)
    cx = s // 2

    # Sombra proyectada 3D.
    dib.ellipse((14, 20, s - 8, s - 6), fill=(0, 0, 0, 125))
    # Contorno oscuro y anillo dorado exterior.
    dib.ellipse((10, 10, s - 10, s - 10), fill=(46, 26, 52, 255))
    dib.ellipse((13, 13, s - 13, s - 13), fill=(236, 184, 58, 255))
    dib.arc((15, 15, s - 15, s - 15), start=200, end=340, fill=(255, 236, 156, 255), width=4)
    # Disco interior púrpura intenso con reflejo superior.
    dib.ellipse((20, 20, s - 20, s - 20), fill=(114, 42, 168, 255))
    dib.arc((21, 21, s - 21, s - 21), start=205, end=335, fill=(208, 148, 255, 220), width=3)

    # Silueta de corona real de cinco puntas en crema luminoso.
    corona = (
        (cx - 16, 65),
        (cx + 16, 65),
        (cx + 18, 39),
        (cx + 10, 49),
        (cx, 30),
        (cx - 10, 49),
        (cx - 18, 39),
    )
    dib.polygon(corona, fill=(250, 240, 255, 255))
    dib.rectangle((cx - 15, 67, cx + 15, 72), fill=(255, 218, 114, 255))
    # Perlas doradas en las puntas principales de la corona.
    for px, py in ((cx - 18, 36), (cx, 27), (cx + 18, 36)):
        dib.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(255, 214, 96, 255))

    return img.resize((TAMANO_CASILLA_PX, TAMANO_CASILLA_PX), Image.Resampling.LANCZOS)


@lru_cache(maxsize=1)
def _tablero_base_2d() -> Image.Image:
    """Construye el tablero ajedrezado 20×20 de 1 080×1 080 px con marco negro.

    Parámetros:
        Ninguno.

    Devuelve:
        Imagen ``RGBA`` estática del tablero vacío lista para copiar por cuadro.

    Supuestos y límites:
        Casillas alternadas entre verde oscuro y blanco verdoso pálido.
    """
    img = Image.new("RGBA", (TABLERO_TOTAL_PX, TABLERO_TOTAL_PX), MARCO_TABLERO + (255,))
    dib = ImageDraw.Draw(img)

    dib.rounded_rectangle(
        (6, 6, TABLERO_TOTAL_PX - 7, TABLERO_TOTAL_PX - 7),
        radius=18,
        outline=(34, 42, 38, 255),
        width=3,
    )
    dib.rectangle(
        (
            MARGEN_MARCO_PX - 3,
            MARGEN_MARCO_PX - 3,
            MARGEN_MARCO_PX + TABLERO_INT_PX + 2,
            MARGEN_MARCO_PX + TABLERO_INT_PX + 2,
        ),
        outline=BORDE_MARCO + (255,),
        width=3,
    )

    for fila in range(TAMANO_TABLERO):
        y0 = MARGEN_MARCO_PX + fila * TAMANO_CASILLA_PX
        for col in range(TAMANO_TABLERO):
            x0 = MARGEN_MARCO_PX + col * TAMANO_CASILLA_PX
            color = CASILLA_CLARA if (fila + col) % 2 == 0 else CASILLA_OSCURA
            dib.rectangle(
                (x0, y0, x0 + TAMANO_CASILLA_PX - 1, y0 + TAMANO_CASILLA_PX - 1),
                fill=color + (255,),
            )
    return img


def _centro_casilla_2d(fila: float, col: float) -> Tuple[float, float]:
    """Convierte coordenadas fraccionarias ``(fila, col)`` a píxeles del tablero 2D.

    Parámetros:
        fila: Coordenada vertical de fila en ``[0, 19]``.
        col: Coordenada horizontal de columna en ``[0, 19]``.

    Devuelve:
        Tupla ``(x_px, y_px)`` centrada en la casilla sobre ``TABLERO_TOTAL_PX``.

    Supuestos y límites:
        Admite valores reales para interpolar la trayectoria de la pieza activa.
    """
    x = MARGEN_MARCO_PX + (col + 0.5) * TAMANO_CASILLA_PX
    y = MARGEN_MARCO_PX + (fila + 0.5) * TAMANO_CASILLA_PX
    return x, y


def _puntos_trayectoria(
    mov: MovimientoRegistrado,
    frac_hasta: float = 1.0,
) -> List[Tuple[float, float]]:
    """Calcula los vértices 2D de la trayectoria recta (ortogonal o diagonal).

    Parámetros:
        mov: Movimiento registrado con origen, destino y bando.
        frac_hasta: Progreso normalizado en ``[0, 1]`` del recorrido actual.

    Devuelve:
        Lista ordenada de puntos ``(x_px, y_px)`` hasta ``frac_hasta``.

    Supuestos y límites:
        Tanto la torre (ortogonal) como la dama (diagonal u ortogonal) se deslizan
        en línea recta continua sin saltos.
    """
    frac = float(np.clip(frac_hasta, 0.0, 1.0))
    of, oc = mov.origen
    df, dc = mov.destino
    ox, oy = _centro_casilla_2d(of, oc)
    dx, dy = _centro_casilla_2d(df, dc)

    px = ox + (dx - ox) * frac
    py = oy + (dy - oy) * frac
    return [(ox, oy), (px, py)]


def _dibujar_estela_movimiento(
    dib_estela: ImageDraw.ImageDraw,
    mov: MovimientoRegistrado,
    puntos: Sequence[Tuple[float, float]],
    factor_fade: float,
) -> None:
    """Dibuja el halo y núcleo luminoso de una estela sobre el tablero 2D.

    Parámetros:
        dib_estela: Contexto ``ImageDraw`` de la capa de estelas.
        mov: Movimiento asociado al trazo.
        puntos: Secuencia de puntos 2D de la trayectoria.
        factor_fade: Factor de intensidad en ``[0, 1]``.

    Devuelve:
        ``None``.

    Supuestos y límites:
        Usa tonos verde esmeralda para la torre y púrpura/violeta luminoso para la dama.
    """
    if len(puntos) < 2 or factor_fade <= 0.0:
        return

    if mov.bando == TORRE:
        col_halo = (58, 214, 126, int(round(140 * factor_fade)))
        col_centro = (214, 255, 232, int(round(240 * factor_fade)))
    else:
        col_halo = (178, 86, 255, int(round(145 * factor_fade)))
        col_centro = (244, 224, 255, int(round(242 * factor_fade)))

    dib_estela.line(puntos, fill=col_halo, width=18, joint="curve")
    dib_estela.line(puntos, fill=col_centro, width=7, joint="curve")


def _coeficientes_perspectiva(
    origen_pts: List[Tuple[float, float]],
    destino_pts: List[Tuple[float, float]],
) -> Tuple[float, ...]:
    """Calcula la homografía proyectiva para ``Image.Transform.PERSPECTIVE``.

    Parámetros:
        origen_pts: Cuatro vértices ``(u, v)`` en la imagen fuente 2D.
        destino_pts: Cuatro vértices ``(x, y)`` correspondientes en el lienzo 9:16.

    Devuelve:
        Tupla de 8 coeficientes ``(a, b, c, d, e, f, g, h)`` de Pillow.

    Supuestos y límites:
        Los 4 puntos deben ser no colineales. Resuelve el mapeo inverso
        ``destino -> origen`` exigido por ``Image.transform``.
    """
    matriz = []
    for (u, v), (x, y) in zip(origen_pts, destino_pts):
        matriz.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        matriz.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
    a = np.asarray(matriz, dtype=np.float64)
    b = np.asarray([val for uv in origen_pts for val in uv], dtype=np.float64)
    res = np.linalg.solve(a, b)
    return tuple(float(v) for v in res)


def _proyectar_tablero_3d(
    tablero_2d: Image.Image,
    t_video: float,
    acercar_final: float = 0.0,
) -> Tuple[Image.Image, List[Tuple[float, float]]]:
    """Proyecta el tablero 2D en una vista 3D inclinada con movimiento suave de cámara.

    Parámetros:
        tablero_2d: Imagen ``RGBA`` de ``1 080 × 1 080 px`` con piezas y estelas.
        t_video: Instante del vídeo en segundos para modular inclinación y giro leve.
        acercar_final: Factor ``[0, 1]`` de acercamiento progresivo en el duelo final.

    Devuelve:
        Tupla ``(imagen_proyectada_1080x1920, cuatro_esquinas_destino)``.

    Supuestos y límites:
        Mantiene todo el tablero 20×20 dentro del cuadro visible sin recortar bordes.
    """
    sway_x = 18.0 * math.sin(2.0 * math.pi * (t_video / 14.0))
    sway_y = 10.0 * math.cos(2.0 * math.pi * (t_video / 11.0))
    zoom = 1.0 + 0.075 * acercar_final

    cx = ANCHO * 0.5
    cy = 1046.0 - 18.0 * acercar_final

    ancho_sup = 876.0 * zoom
    ancho_inf = 1016.0 * zoom
    alto_tablero = 950.0 * zoom

    y_sup = cy - alto_tablero * 0.50
    y_inf = cy + alto_tablero * 0.50

    tl = (cx - ancho_sup * 0.5 + sway_x, y_sup + sway_y)
    tr = (cx + ancho_sup * 0.5 + sway_x, y_sup - sway_y)
    br = (cx + ancho_inf * 0.5 - sway_x * 0.45, y_inf - sway_y * 0.35)
    bl = (cx - ancho_inf * 0.5 - sway_x * 0.45, y_inf + sway_y * 0.35)
    esquinas = [tl, tr, br, bl]

    w = float(TABLERO_TOTAL_PX)
    origen = [(0.0, 0.0), (w, 0.0), (w, w), (0.0, w)]
    coeffs = _coeficientes_perspectiva(origen, esquinas)

    proyectado = tablero_2d.transform(
        (ANCHO, ALTO),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
    )
    return proyectado, esquinas


def _renderizar_tablero_en_progreso(
    resultado: ResultadoBatalla,
    instantaneas: np.ndarray,
    progreso_mov: float,
) -> Image.Image:
    """Dibuja el tablero 2D con todas las piezas vivas, estelas y deslizamiento lineal.

    Parámetros:
        resultado: Datos completos de la corrida ``ResultadoBatalla``.
        instantaneas: Arreglo ``(N+1, 20, 20)`` con el estado tras cada movimiento.
        progreso_mov: Índice continuo de movimiento en ``[0, movimientos_totales]``.

    Devuelve:
        Imagen ``RGBA`` de ``1 080 × 1 080 px`` lista para proyectar en 3D.

    Supuestos y límites:
        La parte fraccionaria de ``progreso_mov`` anima el deslizamiento suave por su
        línea recta para el movimiento ``floor(progreso_mov) + 1``.
    """
    board_img = _tablero_base_2d().copy()
    estela_capa = Image.new("RGBA", (TABLERO_TOTAL_PX, TABLERO_TOTAL_PX), (0, 0, 0, 0))
    dib_estela = ImageDraw.Draw(estela_capa)

    total = resultado.movimientos_totales
    p_ac = float(np.clip(progreso_mov, 0.0, float(total)))
    idx_base = int(math.floor(p_ac))
    frac = p_ac - idx_base

    # Estelas recientes desvaneciéndose exponencialmente.
    primer_estela = max(1, idx_base - VENTANA_ESTELA_MOVS + 1)
    for m_idx in range(primer_estela, idx_base + 1):
        mov = resultado.historial[m_idx - 1]
        edad = (p_ac - m_idx) / float(VENTANA_ESTELA_MOVS)
        decae = math.exp(-3.4 * max(0.0, edad))
        puntos = _puntos_trayectoria(mov, 1.0)
        _dibujar_estela_movimiento(dib_estela, mov, puntos, decae)

        if mov.captura and edad < 0.45:
            dx, dy = _centro_casilla_2d(*mov.destino)
            pulso = 1.0 - edad / 0.45
            radio = 16.0 + 18.0 * (1.0 - pulso)
            col_anillo = (
                (110, 245, 168, int(round(215 * pulso)))
                if mov.bando == TORRE
                else (204, 138, 255, int(round(215 * pulso)))
            )
            dib_estela.ellipse(
                (dx - radio, dy - radio, dx + radio, dy + radio),
                outline=col_anillo,
                width=4,
            )

    # Movimiento activo en curso (frac > 0): desliza la pieza por su línea con estela.
    pieza_deslizante: Tuple[int, float, float] | None = None
    matriz = instantaneas[idx_base]
    if idx_base < total and frac > 0.02:
        mov_act = resultado.historial[idx_base]
        s = frac * frac * (3.0 - 2.0 * frac)
        puntos_act = _puntos_trayectoria(mov_act, s)
        _dibujar_estela_movimiento(dib_estela, mov_act, puntos_act, 1.12)
        px, py = puntos_act[-1]
        pieza_deslizante = (mov_act.bando, px, py)

    board_img.alpha_composite(estela_capa)

    spr_t = _sprite_torre()
    spr_d = _sprite_dama()
    ocultar_origen = resultado.historial[idx_base].origen if pieza_deslizante is not None else None

    for fila in range(TAMANO_TABLERO):
        y0 = MARGEN_MARCO_PX + fila * TAMANO_CASILLA_PX
        for col in range(TAMANO_TABLERO):
            if ocultar_origen is not None and (fila, col) == ocultar_origen:
                continue
            celda = int(matriz[fila, col])
            if celda == TORRE:
                x0 = MARGEN_MARCO_PX + col * TAMANO_CASILLA_PX
                board_img.alpha_composite(spr_t, (x0, y0))
            elif celda == DAMA:
                x0 = MARGEN_MARCO_PX + col * TAMANO_CASILLA_PX
                board_img.alpha_composite(spr_d, (x0, y0))

    if pieza_deslizante is not None:
        bando, px, py = pieza_deslizante
        spr = spr_t if bando == TORRE else spr_d
        board_img.alpha_composite(
            spr,
            (int(round(px - TAMANO_CASILLA_PX * 0.5)), int(round(py - TAMANO_CASILLA_PX * 0.5))),
        )

    return board_img


def _progreso_batalla(t_local: float, movimientos_totales: int) -> float:
    """Mapea el tiempo dentro de la fase de batalla ``[0, 24 s]`` a índice de movimiento.

    Parámetros:
        t_local: Segundos transcurridos desde el inicio de la batalla (``t - 14,0 s``).
        movimientos_totales: Total de movimientos de la corrida simulada.

    Devuelve:
        Valor continuo en ``[0, movimientos_totales]``.

    Supuestos y límites:
        Dedica ``3,5 s`` a la apertura, ``13,0 s`` al choque masivo y ``7,5 s`` al
        duelo final de los últimos sobrevivientes.
    """
    u = float(np.clip(t_local / DURACION_BATALLA_S, 0.0, 1.0))
    if movimientos_totales <= 300:
        return u * movimientos_totales

    m_apertura = min(150.0, 0.08 * movimientos_totales)
    m_duelo = min(float(movimientos_totales) * 0.81, float(movimientos_totales) - 550.0)
    if m_duelo <= m_apertura:
        m_duelo = 0.78 * movimientos_totales

    u1 = 3.5 / DURACION_BATALLA_S
    u2 = 16.5 / DURACION_BATALLA_S
    if u <= u1:
        s = u / u1
        return m_apertura * (s ** 1.25)
    if u <= u2:
        s = (u - u1) / (u2 - u1)
        return m_apertura + (m_duelo - m_apertura) * s

    s = (u - u2) / (1.0 - u2)
    s_suave = 1.0 - (1.0 - s) ** 1.35
    return m_duelo + (movimientos_totales - m_duelo) * s_suave


def _crear_escena_3d(
    resultado: ResultadoBatalla,
    instantaneas: np.ndarray,
    progreso_mov: float,
    t_video: float,
    acercar_final: float = 0.0,
    oscurecer_fondo: float = 0.0,
) -> Image.Image:
    """Compone el cuadro 9:16 con halo atmosférico, tablero 3D y grosor de bisel.

    Parámetros:
        resultado: Datos completos de la corrida simulada.
        instantaneas: Arreglo ``(N+1, 20, 20)`` precomputado.
        progreso_mov: Índice continuo de movimiento mostrado en el tablero.
        t_video: Tiempo actual del vídeo en segundos.
        acercar_final: Factor de acercamiento de cámara en ``[0, 1]``.
        oscurecer_fondo: Factor de velo oscuro ``[0, 1]`` para paneles superpuestos.

    Devuelve:
        Lienzo Pillow ``RGBA`` de ``1 080 × 1 920 px``.

    Supuestos y límites:
        Llena el formato vertical 9:16 con iluminación ambiental sutil acorde al tablero.
    """
    lienzo = Image.new("RGBA", (ANCHO, ALTO), FONDO_NEGRO + (255,))
    dib = ImageDraw.Draw(lienzo)

    for radio, alpha_g in ((560, 22), (430, 32), (300, 40)):
        dib.ellipse(
            (540 - radio, 1050 - radio, 540 + radio, 1050 + radio),
            fill=(28, 56, 54, alpha_g),
        )

    tablero_2d = _renderizar_tablero_en_progreso(resultado, instantaneas, progreso_mov)
    proy, esquinas = _proyectar_tablero_3d(tablero_2d, t_video, acercar_final=acercar_final)

    _, _, br, bl = esquinas
    grosor = 24.0
    canto = (
        bl,
        br,
        (br[0] - 6.0, br[1] + grosor),
        (bl[0] + 6.0, bl[1] + grosor),
    )
    dib.polygon(canto, fill=(10, 14, 18, 255), outline=(42, 56, 48, 255))
    lienzo.alpha_composite(proy)

    if oscurecer_fondo > 0.0:
        velo = Image.new("RGBA", (ANCHO, ALTO), (6, 8, 12, int(round(255 * oscurecer_fondo))))
        lienzo.alpha_composite(velo)

    return lienzo


def _dibujar_marcador_superior(
    dib: ImageDraw.ImageDraw,
    torres: int,
    damas: int,
    movimientos: int,
    etiqueta_extra: str | None = None,
    color_extra: Tuple[int, int, int, int] = ORO_BRILLANTE,
) -> None:
    """Dibuja el marcador permanente «Torres X | Y Damas», barra y movimientos.

    Parámetros:
        dib: Contexto de dibujo ``ImageDraw`` sobre capa RGBA.
        torres: Cantidad actual de torres vivas.
        damas: Cantidad actual de damas vivas.
        movimientos: Contador actual de movimientos.
        etiqueta_extra: Mensaje opcional debajo (por ejemplo ``'¿Quién gana?'``).
        color_extra: Color RGBA para ``etiqueta_extra``.

    Devuelve:
        ``None``.

    Supuestos y límites:
        Mantiene legible la barra proporcional verde/púrpura incluso en extremos ``0 | N``.
    """
    estado = calcular_estado_marcador(torres, damas, movimientos)

    dib.rounded_rectangle(
        (54, 232, 1026, 396),
        radius=20,
        fill=(10, 14, 22, 238),
        outline=BORDE_PANEL,
        width=2,
    )

    _texto_centrado(
        dib,
        (296, 268),
        f"Torres {estado.torres}",
        _fuente(FUENTE_SANS_BOLD, 34),
        VERDE_TORRE,
    )
    _texto_centrado(
        dib,
        (536, 268),
        "|",
        _fuente(FUENTE_SANS_BOLD, 34),
        GRIS_TENUE,
    )
    _texto_centrado(
        dib,
        (774, 268),
        f"{estado.damas} Damas",
        _fuente(FUENTE_SANS_BOLD, 34),
        PURPURA_DAMA,
    )

    # Barra proporcional verde (Torres) / púrpura (Damas) de x=94 a x=986.
    bx0, bx1 = 94, 986
    by0, by1 = 304, 330
    ancho_b = bx1 - bx0
    corte = int(round(bx0 + estado.proporcion_torres * ancho_b))

    dib.rounded_rectangle((bx0, by0, bx1, by1), radius=10, fill=PURPURA_BARRA)
    if corte > bx0 + 4:
        dib.rounded_rectangle((bx0, by0, min(corte, bx1), by1), radius=10, fill=VERDE_BARRA)
        if corte < bx1 - 4:
            dib.rectangle((corte - 6, by0, corte, by1), fill=VERDE_BARRA)
            dib.line((corte, by0, corte, by1), fill=BLANCO_PURO, width=3)
    dib.rounded_rectangle((bx0, by0, bx1, by1), radius=10, outline=(180, 195, 210, 170), width=2)

    _texto_centrado(
        dib,
        (540, 364),
        estado.texto_movimientos,
        _fuente(FUENTE_SANS_BOLD, 25),
        CREMA_TITULO,
    )

    if etiqueta_extra:
        dib.rounded_rectangle(
            (230, 414, 850, 480),
            radius=18,
            fill=(12, 18, 30, 236),
            outline=color_extra,
            width=3,
        )
        _texto_centrado(
            dib,
            (540, 447),
            etiqueta_extra,
            _fuente(FUENTE_SANS_BOLD, 34),
            color_extra,
        )


def _dibujar_pie_informativo(dib: ImageDraw.ImageDraw, texto: str) -> None:
    """Dibuja una pastilla informativa discreta encima de «Simulado con Python».

    Parámetros:
        dib: Contexto de dibujo ``ImageDraw`` sobre capa RGBA.
        texto: Mensaje técnico corto en español sin referencias externas.

    Devuelve:
        ``None``.

    Supuestos y límites:
        Se ubica entre ``y = 1752`` y ``y = 1820`` sobre la franja inferior.
    """
    dib.rounded_rectangle(
        (54, 1752, 1026, 1820),
        radius=14,
        fill=(10, 14, 22, 232),
        outline=BORDE_PANEL,
        width=2,
    )
    _texto_centrado(dib, (540, 1786), texto, _fuente(FUENTE_SANS, 20), GRIS_TEXTO)


def _superponer_fase_codigo(
    lienzo: Image.Image,
    t_video: float,
    img_codigo: Image.Image,
    total_lineas: int,
) -> None:
    """Compone el panel de código desplazándose por todo ``simulacion.py`` (0–12 s).

    Parámetros:
        lienzo: Imagen RGBA base de ``1 080 × 1 920``.
        t_video: Tiempo actual del vídeo en segundos dentro de ``[0, 12)``.
        img_codigo: Imagen rasterizada completa de ``simulacion.py``.
        total_lineas: Número total de líneas reales de ``simulacion.py``.

    Devuelve:
        ``None``.

    Supuestos y límites:
        Desplaza del ``0 %`` al ``100 %`` entre ``0,40 s`` y ``11,55 s``.
    """
    overlay = Image.new("RGBA", (ANCHO, ALTO), (0, 0, 0, 0))
    dib = ImageDraw.Draw(overlay)

    dib.rounded_rectangle(
        (38, 240, 1042, 1812),
        radius=22,
        fill=(11, 17, 32, 238),
        outline=BORDE_PANEL,
        width=3,
    )
    dib.rounded_rectangle(
        (38, 240, 1042, 330),
        radius=22,
        fill=(19, 29, 54, 248),
        outline=BORDE_PANEL,
        width=2,
    )
    dib.rectangle((38, 302, 1042, 330), fill=(19, 29, 54, 248))
    dib.line((38, 330, 1042, 330), fill=BORDE_PANEL, width=2)

    progreso = float(np.clip((t_video - 0.40) / 11.15, 0.0, 1.0))
    dib.text(
        (64, 264),
        f"simulacion.py · Código real ({total_lineas} líneas)",
        font=_fuente(FUENTE_SANS_BOLD, 24),
        fill=ORO_BRILLANTE,
    )
    dib.text(
        (64, 296),
        "Batalla 20×20 · 100 torres vs 100 damas · bloqueo ortogonal y diagonal",
        font=_fuente(FUENTE_SANS, 18),
        fill=GRIS_TENUE,
    )
    dib.text(
        (1018, 274),
        f"{int(round(progreso * 100)):3d} %",
        font=_fuente(FUENTE_SANS_BOLD, 22),
        fill=GRIS_TEXTO,
        anchor="rm",
    )

    ventana_w = 976
    ventana_h = 1448
    recorrido_max = max(0, img_codigo.height - ventana_h)
    y_crop = int(round(progreso * recorrido_max))
    recorte = img_codigo.crop((0, y_crop, ventana_w, y_crop + ventana_h)).convert("RGBA")
    overlay.paste(recorte, (52, 344))

    if img_codigo.height > ventana_h:
        barra_h = max(60, int(round(ventana_h * (ventana_h / img_codigo.height))))
        barra_y = 344 + int(round(progreso * (ventana_h - barra_h)))
        dib.rounded_rectangle(
            (1030, barra_y, 1036, barra_y + barra_h),
            radius=3,
            fill=ORO_BRILLANTE,
        )

    lienzo.alpha_composite(overlay)


def _formatear_muestras_resumen(res: ResultadoBatalla, limite: int = 5) -> str:
    """Construye una cadena compacta con hitos de marcador realmente alcanzados.

    Parámetros:
        res: Objeto ``ResultadoBatalla`` con el diccionario ``muestras``.
        limite: Cantidad máxima de hitos a incluir en la línea resumen.

    Devuelve:
        Cadena legible con las muestras del marcador en orden creciente.

    Supuestos y límites:
        Incluye el movimiento ``0`` y el movimiento final si caben en el límite.
    """
    claves = sorted(res.muestras.keys())
    if len(claves) > limite:
        preferidas = [0, 20, 120, 1000, res.movimientos_totales]
        elegidas = [c for c in preferidas if c in res.muestras]
        if len(elegidas) < limite:
            for c in claves:
                if c not in elegidas:
                    elegidas.append(c)
                    if len(elegidas) >= limite:
                        break
        claves = sorted(elegidas)
    partes = [f"{_fmt_entero(c)} ({res.muestras[c][0]}|{res.muestras[c][1]})" for c in claves]
    return " · ".join(partes)


def _superponer_fase_resultado_final(
    lienzo: Image.Image,
    res: ResultadoBatalla,
) -> None:
    """Superpone el cartel grande del vencedor y las métricas medidas (38–42 s).

    Parámetros:
        lienzo: Imagen RGBA base con el tablero en su estado final.
        res: Objeto ``ResultadoBatalla`` de la corrida oficial.

    Devuelve:
        ``None``.

    Supuestos y límites:
        Muestra el ganador real de nuestra corrida sin tarjeta de suscripción aún.
    """
    overlay = Image.new("RGBA", (ANCHO, ALTO), (0, 0, 0, 0))
    dib = ImageDraw.Draw(overlay)

    _dibujar_marcador_superior(dib, res.torres_final, res.damas_final, res.movimientos_totales)

    es_torres = res.ganador == "Torres"
    color_gan = VERDE_TORRE if es_torres else PURPURA_DAMA
    titulo_gan = "¡GANAN LAS TORRES!" if es_torres else "¡GANAN LAS DAMAS!"
    if es_torres:
        unidad_sob = "torre" if res.sobrevivientes == 1 else "torres"
    else:
        unidad_sob = "dama" if res.sobrevivientes == 1 else "damas"

    dib.rounded_rectangle(
        (74, 424, 1006, 704),
        radius=24,
        fill=(10, 15, 25, 240),
        outline=color_gan,
        width=4,
    )
    _texto_centrado(dib, (540, 488), titulo_gan, _fuente(FUENTE_SANS_BOLD, 50), color_gan)
    _texto_centrado(
        dib,
        (540, 560),
        f"Torres {res.torres_final} | {res.damas_final} Damas  ·  {res.sobrevivientes} {unidad_sob}",
        _fuente(FUENTE_SANS_BOLD, 29),
        BLANCO_PURO,
    )
    _texto_centrado(
        dib,
        (540, 616),
        f"{_fmt_entero(res.movimientos_totales)} movimientos totales  ·  Semilla {res.semilla}",
        _fuente(FUENTE_SANS_BOLD, 24),
        CREMA_TITULO,
    )

    hitos_cortos = [c for c in (0, 120, 1000) if c in res.muestras]
    if len(hitos_cortos) < 3 and res.movimientos_totales not in hitos_cortos:
        hitos_cortos.append(res.movimientos_totales)
    txt_muestras = " · ".join(
        f"{_fmt_entero(c)} ({res.muestras[c][0]}|{res.muestras[c][1]})" for c in hitos_cortos
    )
    _texto_centrado(
        dib,
        (540, 666),
        f"Muestras: {txt_muestras}",
        _fuente(FUENTE_SANS, 20),
        GRIS_TEXTO,
    )

    _dibujar_pie_informativo(
        dib,
        f"Resultado real de semilla {res.semilla} con alternancia de turnos y bloqueo estricto",
    )
    lienzo.alpha_composite(overlay)


_CACHE_TARJETA: dict[Tuple[int, int], Image.Image] = {}


def _plantilla_tarjeta_final(res: ResultadoBatalla) -> Image.Image:
    """Construye la pantalla final (42–45 s) con cifras medidas y tarjeta de suscripción.

    Parámetros:
        res: Objeto ``ResultadoBatalla`` con los resultados medidos de nuestra corrida.

    Devuelve:
        Capa ``RGBA`` de ``1 080 × 1 920 px``.

    Supuestos y límites:
        La tarjeta de suscripción aparece exclusivamente en los últimos 3 s (``t >= 42,0 s``)
        y omite por completo cualquier crédito o enlace externo.
    """
    clave = (res.semilla, res.movimientos_totales)
    if clave in _CACHE_TARJETA:
        return _CACHE_TARJETA[clave]

    capa = Image.new("RGBA", (ANCHO, ALTO), (0, 0, 0, 0))
    dib = ImageDraw.Draw(capa)

    dib.rounded_rectangle(
        (38, 240, 1042, 1296),
        radius=26,
        fill=(10, 15, 25, 242),
        outline=BORDE_PANEL,
        width=3,
    )
    _texto_centrado(
        dib,
        (540, 300),
        "Resultados medidos · Corrida oficial",
        _fuente(FUENTE_SANS_BOLD, 34),
        ORO_BRILLANTE,
    )

    es_torres = res.ganador == "Torres"
    color_gan = VERDE_TORRE if es_torres else PURPURA_DAMA

    filas = (
        (
            "CONFIGURACIÓN DEL TABLERO",
            "20×20 casillas · 100 torres abajo · 100 damas arriba · 10 filas vacías",
            CREMA_TITULO,
        ),
        (
            "REGLAS VERIFICADAS",
            "Torre ortogonal y dama diagonal+ortogonal · bloqueo estricto y captura",
            GRIS_TEXTO,
        ),
        (
            "MUESTRAS DE MARCADOR",
            _formatear_muestras_resumen(res, limite=5),
            ORO_SUAVE,
        ),
        (
            f"DESENLACE REAL (SEMILLA {res.semilla})",
            f"Ganan {res.ganador} · Torres {res.torres_final} | {res.damas_final} Damas · {_fmt_entero(res.movimientos_totales)} movs",
            color_gan,
        ),
        (
            "REPRODUCIBILIDAD E INTEGRIDAD",
            f"Resultado exacto de la corrida semilla {res.semilla} sin forzar desenlace",
            PURPURA_DAMA,
        ),
    )

    y_f = 356
    for etq, txt, col in filas:
        dib.rounded_rectangle(
            (68, y_f, 1012, y_f + 162),
            radius=18,
            fill=(14, 21, 36, 246),
            outline=BORDE_PANEL,
            width=2,
        )
        dib.text((94, y_f + 32), etq, font=_fuente(FUENTE_SANS_BOLD, 19), fill=GRIS_TENUE)
        dib.text((94, y_f + 88), txt, font=_fuente(FUENTE_SANS_BOLD, 21), fill=col)
        y_f += 180

    # Tarjeta de suscripción exclusiva de los últimos 3 s (t >= 42,0 s).
    dib.rounded_rectangle(
        (38, 1322, 1042, 1790),
        radius=28,
        fill=(15, 22, 40, 248),
        outline=ORO_BRILLANTE,
        width=4,
    )
    logo_sub = cargar_logo(224)
    capa.alpha_composite(logo_sub, (64, 1444))

    dib.text(
        (324, 1448),
        "@reoxlab",
        font=_fuente(FUENTE_SANS_BOLD, 48),
        fill=ORO_BRILLANTE,
    )
    dib.text(
        (324, 1528),
        "Ciencia y tecnología sin humo",
        font=_fuente(FUENTE_SANS_BOLD, 34),
        fill=BLANCO_PURO,
    )
    dib.text(
        (324, 1604),
        "Audio propio CC0 1.0 · Simulado íntegramente en Python",
        font=_fuente(FUENTE_SANS, 22),
        fill=GRIS_TEXTO,
    )
    _CACHE_TARJETA[clave] = capa
    return capa


def componer_fotograma(
    cuadro: int,
    res: ResultadoBatalla,
    instantaneas: np.ndarray,
    img_codigo: Image.Image,
    total_lineas: int,
) -> np.ndarray:
    """Compone el fotograma RGB ``1 080 × 1 920`` correspondiente al índice ``cuadro``.

    Parámetros:
        cuadro: Índice de fotograma en ``[0, TOTAL_FOTOGRAMAS)``.
        res: Resultados reproducibles de la batalla.
        instantaneas: Arreglo ``(N+1, 20, 20)`` con el estado tras cada movimiento.
        img_codigo: Imagen rasterizada completa de ``simulacion.py``.
        total_lineas: Número total de líneas reales de ``simulacion.py``.

    Devuelve:
        Arreglo NumPy ``uint8`` de dimensiones ``(1920, 1080, 3)`` en espacio RGB.

    Supuestos y límites:
        Respeta exactamente los límites temporales definidos en ``SPEC.md``.
    """
    t_video = cuadro / float(FPS)
    t_inicio = DURACION_CODIGO_S
    t_batalla = t_inicio + DURACION_INICIO_S
    t_final = t_batalla + DURACION_BATALLA_S
    t_suscripcion = t_final + DURACION_FINAL_S

    if t_video < t_inicio:
        lienzo = _crear_escena_3d(
            res,
            instantaneas,
            progreso_mov=0.0,
            t_video=t_video,
            oscurecer_fondo=0.45,
        )
        _superponer_fase_codigo(lienzo, t_video, img_codigo, total_lineas)
    elif t_video < t_batalla:
        lienzo = _crear_escena_3d(res, instantaneas, progreso_mov=0.0, t_video=t_video)
        dib = ImageDraw.Draw(lienzo)
        _dibujar_marcador_superior(
            dib,
            100,
            100,
            0,
            etiqueta_extra="¿Quién gana?",
            color_extra=ORO_BRILLANTE,
        )
        _dibujar_pie_informativo(
            dib,
            f"100 torres abajo · 100 damas arriba · 10 filas centrales vacías · Semilla {res.semilla}",
        )
    elif t_video < t_final:
        t_loc = t_video - t_batalla
        progreso_mov = _progreso_batalla(t_loc, res.movimientos_totales)
        idx_mov = int(math.floor(progreso_mov))
        if idx_mov <= 0:
            c_t, c_d = 100, 100
        else:
            mov = res.historial[min(idx_mov, res.movimientos_totales) - 1]
            c_t, c_d = mov.torres_restantes, mov.damas_restantes

        acercar = float(np.clip((t_loc - 16.5) / 6.0, 0.0, 1.0))
        lienzo = _crear_escena_3d(
            res,
            instantaneas,
            progreso_mov=progreso_mov,
            t_video=t_video,
            acercar_final=acercar,
        )
        dib = ImageDraw.Draw(lienzo)
        _dibujar_marcador_superior(dib, c_t, c_d, idx_mov)
        _dibujar_pie_informativo(
            dib,
            "Movimiento aleatorio legal · Torre ortogonal · Dama diagonal y ortogonal",
        )
    elif t_video < t_suscripcion:
        lienzo = _crear_escena_3d(
            res,
            instantaneas,
            progreso_mov=float(res.movimientos_totales),
            t_video=t_video,
            acercar_final=1.0,
            oscurecer_fondo=0.16,
        )
        _superponer_fase_resultado_final(lienzo, res)
    else:
        lienzo = _crear_escena_3d(
            res,
            instantaneas,
            progreso_mov=float(res.movimientos_totales),
            t_video=t_video,
            acercar_final=1.0,
            oscurecer_fondo=0.45,
        )
        lienzo.alpha_composite(_plantilla_tarjeta_final(res))

    lienzo.alpha_composite(_plantilla_cabecera_y_pie())
    return np.asarray(lienzo.convert("RGB"), dtype=np.uint8)


def renderizar_fotograma_aislado(t_video: float, ruta_png: Path) -> Path:
    """Renderiza un único fotograma PNG en ``t_video`` s para inspección visual rápida.

    Parámetros:
        t_video: Instante objetivo del vídeo en segundos dentro de ``[0, 45,0]``.
        ruta_png: Ruta destino del archivo PNG.

    Devuelve:
        Objeto ``Path`` del archivo PNG generado.

    Supuestos y límites:
        Emplea la corrida oficial ``SEMILLA_DEFECTO`` y el mismo motor que el vídeo final.
    """
    cuadro = int(np.clip(round(t_video * FPS), 0, TOTAL_FOTOGRAMAS - 1))
    res = ejecutar_simulacion(SEMILLA_DEFECTO)
    instantaneas = generar_instantaneas(res)
    img_codigo, total_lineas = prerenderizar_codigo()
    rgb = componer_fotograma(cuadro, res, instantaneas, img_codigo, total_lineas)
    ruta_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(ruta_png)
    return ruta_png


def renderizar_video(ruta_salida: Path = RUTA_VIDEO) -> Path:
    """Renderiza los 1 350 fotogramas y multiplexa el MP4 H.264/AAC con audio CC0 1.0.

    Parámetros:
        ruta_salida: Ruta destino del archivo MP4 final.

    Devuelve:
        Objeto ``Path`` apuntando al archivo MP4 completado.

    Supuestos y límites:
        Requiere ``ffmpeg`` en ``PATH`` con soporte para ``libx264`` y ``aac``.
        Escribe primero en ``.part.mp4`` y lo renombra al concluir correctamente.
    """
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_tmp = ruta_salida.with_suffix(".part.mp4")

    res = ejecutar_simulacion(SEMILLA_DEFECTO)
    instantaneas = generar_instantaneas(res)
    img_codigo, total_lineas = prerenderizar_codigo()

    with TemporaryDirectory() as tmpdir:
        ruta_wav = Path(tmpdir) / "musica_cc0.wav"
        generar_musica_cc0(ruta_wav, duracion_s=DURACION_VIDEO_S)

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{ANCHO}x{ALTO}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(ruta_wav),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(ruta_tmp),
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for cuadro in range(TOTAL_FOTOGRAMAS):
                rgb = componer_fotograma(cuadro, res, instantaneas, img_codigo, total_lineas)
                proc.stdin.write(rgb.tobytes())
        finally:
            proc.stdin.close()

        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg finalizó con código de error {ret}")

    ruta_tmp.replace(ruta_salida)
    return ruta_salida


if __name__ == "__main__":
    salida = renderizar_video()
    print(f"Vídeo renderizado correctamente en: {salida}")
