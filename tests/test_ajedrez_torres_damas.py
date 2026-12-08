"""Suite de pruebas para ajedrez-torres-damas v1.0.0 (Reox Lab).

Verifica los 10 requisitos de ``SPEC.md`` más la integridad documental:
1. Tablero 20×20 inicial con 100 torres abajo, 100 damas arriba y 10 filas vacías.
2. Torre solo ortogonal; dama en diagonal y en ortogonal.
3. Bloqueo estricto para ambas piezas (ninguna salta sobre otra).
4. Captura al caer elimina la pieza enemiga y reduce el contador.
5. Fin de batalla con un ejército en cero y el otro con sobrevivientes.
6. Actualización del marcador, barra proporcional y contador en cada movimiento.
7. Reproducibilidad exacta con semilla fija.
8. Vídeo MP4 de 45,0 s, 1080×1920, 30 fps y audio real.
9. Presencia por píxeles (NCC) de logo v2 y «Simulado con Python».
10. Tarjeta de suscripción exclusiva en los últimos 3 s (``t >= 42,0 s``).
11. Todas las funciones documentadas en español y sin leyendas de crédito.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from render import FUENTE_SANS_BOLD, RUTA_LOGO, RUTA_VIDEO, cargar_logo
from simulacion import (
    DAMA,
    FILAS_EJERCITO,
    PIEZAS_POR_EJERCITO,
    SEMILLA_DEFECTO,
    TAMANO_TABLERO,
    TORRE,
    VACIO,
    aplicar_movimiento,
    calcular_estado_marcador,
    contar_ejercitos,
    crear_tablero_inicial,
    ejecutar_simulacion,
    movimientos_legales_pieza,
)


BASE = Path(__file__).resolve().parent.parent


def _extraer_fotograma_rgb(ruta_video: Path, t_s: float) -> np.ndarray:
    """Extrae un fotograma RGB exacto del MP4 en el instante ``t_s``.

    Parámetros:
        ruta_video: Ruta al archivo MP4 renderizado.
        t_s: Marca temporal en segundos.

    Devuelve:
        Arreglo NumPy ``uint8`` de dimensiones ``(1920, 1080, 3)``.

    Supuestos y límites:
        Requiere ``ffmpeg`` en ``PATH`` y resolución ``1080×1920``.
    """
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{t_s:.3f}",
        "-i",
        str(ruta_video),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    bruto = subprocess.check_output(cmd)
    return np.frombuffer(bruto, dtype=np.uint8).reshape((1920, 1080, 3))


def _correlacion_normalizada_max(imagen: np.ndarray, plantilla: np.ndarray) -> float:
    """Calcula la correlación cruzada normalizada (NCC) máxima por FFT.

    Parámetros:
        imagen: Arreglo 2D en escala de grises donde buscar.
        plantilla: Arreglo 2D de la plantilla a localizar.

    Devuelve:
        Valor máximo de NCC dentro de ``[-1,0, 1,0]``.

    Supuestos y límites:
        Devuelve ``0,0`` si ``plantilla`` supera el tamaño de ``imagen`` o tiene varianza nula.
    """
    img = imagen.astype(np.float64)
    tpl = plantilla.astype(np.float64)
    tpl = tpl - np.mean(tpl)
    norm_tpl = float(np.sqrt(np.sum(tpl**2)))
    if norm_tpl < 1e-9:
        return 0.0

    h, w = img.shape
    th, tw = tpl.shape
    if th > h or tw > w:
        return 0.0

    fh = int(2 ** np.ceil(np.log2(h + th - 1)))
    fw = int(2 ** np.ceil(np.log2(w + tw - 1)))

    cor = np.fft.irfft2(
        np.fft.rfft2(img, (fh, fw)) * np.conj(np.fft.rfft2(tpl, (fh, fw))),
        (fh, fw),
    )
    cor = cor[: h - th + 1, : w - tw + 1]

    pad_img = np.pad(img, ((1, 0), (1, 0)), mode="constant")
    pad_sq = np.pad(img**2, ((1, 0), (1, 0)), mode="constant")
    s1 = np.cumsum(np.cumsum(pad_img, axis=0), axis=1)
    s2 = np.cumsum(np.cumsum(pad_sq, axis=0), axis=1)

    suma = s1[th:, tw:] - s1[:-th, tw:] - s1[th:, :-tw] + s1[:-th, :-tw]
    suma2 = s2[th:, tw:] - s2[:-th, tw:] - s2[th:, :-tw] + s2[:-th, :-tw]
    area = float(th * tw)
    var = np.maximum(suma2 - (suma**2) / area, 1e-6)
    ncc = cor / (np.sqrt(var) * norm_tpl)
    return float(np.max(ncc))


def _plantilla_texto_gris(
    texto: str,
    tamano: int,
    fondo: tuple[int, int, int],
    color: tuple[int, int, int],
) -> np.ndarray:
    """Rasteriza un texto en escala de grises como plantilla para búsqueda por NCC.

    Parámetros:
        texto: Cadena de texto a renderizar.
        tamano: Tamaño de la fuente ``DejaVuSans-Bold`` en píxeles.
        fondo: Color RGB de fondo coincidente con el cartel objetivo.
        color: Color RGB del texto.

    Devuelve:
        Arreglo NumPy 2D ``float64`` en escala de grises.

    Supuestos y límites:
        Añade un pequeño margen alrededor de la caja tipográfica.
    """
    fuente = ImageFont.truetype(FUENTE_SANS_BOLD, tamano)
    dummy = Image.new("RGB", (800, 120), fondo)
    dib_d = ImageDraw.Draw(dummy)
    l, t, r, b = dib_d.textbbox((0, 0), texto, font=fuente)
    w = (r - l) + 16
    h = (b - t) + 16
    img = Image.new("RGB", (w, h), fondo)
    dib = ImageDraw.Draw(img)
    dib.text((8 - l, 8 - t), texto, font=fuente, fill=color)
    return np.asarray(img.convert("L"), dtype=np.float64)


def test_01_tablero_inicial_20x20_y_ejercitos() -> None:
    """Verifica el tamaño 20×20 y la colocación inicial 100 abajo, 100 arriba, 10 vacías."""
    tablero = crear_tablero_inicial()
    assert len(tablero) == TAMANO_TABLERO == 20
    assert all(len(fila) == 20 for fila in tablero)

    for fila in range(FILAS_EJERCITO):
        assert all(c == DAMA for c in tablero[fila])
    for fila in range(FILAS_EJERCITO, TAMANO_TABLERO - FILAS_EJERCITO):
        assert all(c == VACIO for c in tablero[fila])
    for fila in range(TAMANO_TABLERO - FILAS_EJERCITO, TAMANO_TABLERO):
        assert all(c == TORRE for c in tablero[fila])

    torres, damas = contar_ejercitos(tablero)
    assert torres == PIEZAS_POR_EJERCITO == 100
    assert damas == PIEZAS_POR_EJERCITO == 100


def test_02_torre_solo_ortogonal_y_dama_diagonal_y_ortogonal() -> None:
    """Verifica geometría estricta de movimientos de torre (ortogonal) y dama (diagonal+ortogonal)."""
    tablero = [[VACIO for _ in range(TAMANO_TABLERO)] for _ in range(TAMANO_TABLERO)]
    tablero[9][9] = TORRE
    movs_torre = movimientos_legales_pieza(tablero, 9, 9)
    assert len(movs_torre) == 38
    for df, dc, cap in movs_torre:
        assert not cap
        dr = abs(df - 9)
        dc_abs = abs(dc - 9)
        assert (dr == 0) != (dc_abs == 0)

    tablero[9][9] = DAMA
    movs_dama = movimientos_legales_pieza(tablero, 9, 9)
    assert len(movs_dama) == 75
    diagonales = 0
    ortogonales = 0
    for df, dc, cap in movs_dama:
        assert not cap
        dr = abs(df - 9)
        dc_abs = abs(dc - 9)
        es_diag = dr == dc_abs > 0
        es_ort = (dr == 0) != (dc_abs == 0)
        assert es_diag or es_ort
        if es_diag:
            diagonales += 1
        else:
            ortogonales += 1
    assert diagonales == 37
    assert ortogonales == 38

    res = ejecutar_simulacion(SEMILLA_DEFECTO)
    for mov in res.historial:
        df = abs(mov.destino[0] - mov.origen[0])
        dc = abs(mov.destino[1] - mov.origen[1])
        if mov.bando == TORRE:
            assert (df == 0) != (dc == 0)
        else:
            assert (df == dc > 0) or ((df == 0) != (dc == 0))


def test_03_bloqueo_estricto_torre_y_dama() -> None:
    """Comprueba que ni la torre ni la dama saltan por encima de piezas aliadas o enemigas."""
    tablero = [[VACIO for _ in range(TAMANO_TABLERO)] for _ in range(TAMANO_TABLERO)]
    # Torre en (10, 10) bloqueada ortogonalmente por aliadas y enemigas.
    tablero[10][10] = TORRE
    tablero[7][10] = TORRE    # Aliada arriba
    tablero[13][10] = DAMA    # Enemiga abajo
    tablero[10][8] = TORRE    # Aliada izquierda
    tablero[10][12] = DAMA    # Enemiga derecha

    destinos_torre = {(r, c): cap for r, c, cap in movimientos_legales_pieza(tablero, 10, 10)}
    assert (8, 10) in destinos_torre and destinos_torre[(8, 10)] is False
    assert (7, 10) not in destinos_torre
    assert (6, 10) not in destinos_torre   # No salta sobre aliada arriba
    assert (12, 10) in destinos_torre and destinos_torre[(12, 10)] is False
    assert (13, 10) in destinos_torre and destinos_torre[(13, 10)] is True
    assert (14, 10) not in destinos_torre  # No salta sobre enemiga abajo
    assert (10, 9) in destinos_torre
    assert (10, 8) not in destinos_torre and (10, 7) not in destinos_torre
    assert (10, 12) in destinos_torre and destinos_torre[(10, 12)] is True
    assert (10, 13) not in destinos_torre

    # Dama en (10, 10) con bloqueo en diagonales y ortogonales.
    tablero_dama = [[VACIO for _ in range(TAMANO_TABLERO)] for _ in range(TAMANO_TABLERO)]
    tablero_dama[10][10] = DAMA
    tablero_dama[8][8] = DAMA      # Aliada diagonal
    tablero_dama[12][12] = TORRE   # Enemigo diagonal
    tablero_dama[10][7] = DAMA     # Aliada ortogonal izquierda
    tablero_dama[10][13] = TORRE   # Enemigo ortogonal derecha
    tablero_dama[7][10] = TORRE    # Enemigo ortogonal arriba
    tablero_dama[12][10] = DAMA    # Aliada ortogonal abajo

    dest_dama = {(r, c): cap for r, c, cap in movimientos_legales_pieza(tablero_dama, 10, 10)}
    # Diagonal: no salta ni aliada (8, 8) ni enemigo (12, 12).
    assert (9, 9) in dest_dama and dest_dama[(9, 9)] is False
    assert (8, 8) not in dest_dama and (7, 7) not in dest_dama
    assert (12, 12) in dest_dama and dest_dama[(12, 12)] is True
    assert (13, 13) not in dest_dama
    # Ortogonal: no salta aliadas ni enemigos en ninguna dirección.
    assert (10, 8) in dest_dama and (10, 7) not in dest_dama and (10, 6) not in dest_dama
    assert (10, 13) in dest_dama and dest_dama[(10, 13)] is True
    assert (10, 14) not in dest_dama
    assert (7, 10) in dest_dama and dest_dama[(7, 10)] is True
    assert (6, 10) not in dest_dama
    assert (11, 10) in dest_dama and (12, 10) not in dest_dama and (13, 10) not in dest_dama


def test_04_captura_al_caer_elimina_enemigo_y_baja_contador() -> None:
    """Verifica que capturar al caer elimina al rival y reduce el conteo en 1."""
    tablero = [[VACIO for _ in range(TAMANO_TABLERO)] for _ in range(TAMANO_TABLERO)]
    tablero[5][5] = TORRE
    tablero[5][8] = DAMA
    tablero[10][10] = DAMA
    tablero[14][14] = TORRE

    bando, cap = aplicar_movimiento(tablero, (5, 5), (5, 8))
    assert bando == TORRE and cap is True
    assert tablero[5][5] == VACIO
    assert tablero[5][8] == TORRE
    assert contar_ejercitos(tablero) == (2, 1)

    bando2, cap2 = aplicar_movimiento(tablero, (10, 10), (14, 14))
    assert bando2 == DAMA and cap2 is True
    assert tablero[10][10] == VACIO
    assert tablero[14][14] == DAMA
    assert contar_ejercitos(tablero) == (1, 1)


def test_05_batalla_termina_con_un_ejercito_en_cero_y_sobrevivientes() -> None:
    """Comprueba que la simulación concluye con un bando en 0 y el otro vivo."""
    res = ejecutar_simulacion(SEMILLA_DEFECTO)
    assert res.movimientos_totales == len(res.historial) > 0
    assert (res.torres_final == 0) != (res.damas_final == 0)
    assert res.sobrevivientes == max(res.torres_final, res.damas_final) > 0
    assert contar_ejercitos(res.tablero_final) == (res.torres_final, res.damas_final)
    if res.torres_final > 0:
        assert res.ganador == "Torres"
    else:
        assert res.ganador == "Damas"


def test_06_marcador_barra_y_contador_actualizados_en_cada_movimiento() -> None:
    """Verifica marcador, proporciones de barra y contador en todos los movimientos."""
    res = ejecutar_simulacion(SEMILLA_DEFECTO)
    prev_t, prev_d = 100, 100

    est0 = calcular_estado_marcador(100, 100, 0)
    assert est0.texto_marcador == "Torres 100 | 100 Damas"
    assert est0.texto_movimientos == "0 movimientos"
    assert est0.proporcion_torres == pytest.approx(0.5)

    for mov in res.historial:
        if mov.captura:
            if mov.bando == TORRE:
                assert mov.damas_restantes == prev_d - 1
                assert mov.torres_restantes == prev_t
            else:
                assert mov.torres_restantes == prev_t - 1
                assert mov.damas_restantes == prev_d
        else:
            assert mov.torres_restantes == prev_t
            assert mov.damas_restantes == prev_d

        est = calcular_estado_marcador(mov.torres_restantes, mov.damas_restantes, mov.numero)
        assert est.texto_marcador == f"Torres {mov.torres_restantes} | {mov.damas_restantes} Damas"
        assert est.movimientos == mov.numero
        total = mov.torres_restantes + mov.damas_restantes
        assert est.proporcion_torres == pytest.approx(mov.torres_restantes / float(total))
        assert est.proporcion_torres + est.proporcion_damas == pytest.approx(1.0)

        prev_t, prev_d = mov.torres_restantes, mov.damas_restantes


def test_07_semilla_fija_reproduce_misma_corrida() -> None:
    """Verifica determinismo bit a bit al repetir una simulación con la misma semilla."""
    ejecutar_simulacion.cache_clear()
    corrida_1 = ejecutar_simulacion(SEMILLA_DEFECTO)
    ejecutar_simulacion.cache_clear()
    corrida_2 = ejecutar_simulacion(SEMILLA_DEFECTO)

    assert corrida_1.ganador == corrida_2.ganador
    assert corrida_1.movimientos_totales == corrida_2.movimientos_totales
    assert corrida_1.torres_final == corrida_2.torres_final
    assert corrida_1.damas_final == corrida_2.damas_final
    assert corrida_1.tablero_final == corrida_2.tablero_final
    assert corrida_1.historial == corrida_2.historial


def test_08_video_45s_1080x1920_30fps_con_audio_real() -> None:
    """Comprueba duración 45,0 s, resolución 1080×1920, 30 fps y audio real no silencioso."""
    assert RUTA_VIDEO.exists(), f"No existe el vídeo esperado en {RUTA_VIDEO}"
    cmd_probe = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(RUTA_VIDEO),
    ]
    info = json.loads(subprocess.check_output(cmd_probe).decode("utf-8"))
    dur = float(info["format"]["duration"])
    assert 44.9 <= dur <= 45.1

    streams_v = [s for s in info["streams"] if s["codec_type"] == "video"]
    streams_a = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert len(streams_v) == 1
    assert len(streams_a) == 1

    sv = streams_v[0]
    assert int(sv["width"]) == 1080
    assert int(sv["height"]) == 1920
    num, den = (int(p) for p in sv["r_frame_rate"].split("/"))
    assert num / den == pytest.approx(30.0, abs=0.05)

    # Extrae PCM del stream de audio para confirmar señal real no silenciosa.
    cmd_audio = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(RUTA_VIDEO),
        "-vn",
        "-f",
        "s16le",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-",
    ]
    pcm = np.frombuffer(subprocess.check_output(cmd_audio), dtype=np.int16).astype(np.float64)
    rms = float(np.sqrt(np.mean(pcm**2)))
    assert rms > 400.0


def test_09_logo_v2_y_simulado_con_python_presentes_por_pixeles() -> None:
    """Verifica por NCC en fotogramas reales el logo v2 arriba y «Simulado con Python» abajo."""
    assert RUTA_VIDEO.exists()
    assert RUTA_LOGO.exists()

    logo_gris = np.asarray(cargar_logo(148).convert("L"), dtype=np.float64)
    pie_tpl = _plantilla_texto_gris(
        "Simulado con Python",
        28,
        fondo=(8, 12, 18),
        color=(203, 213, 225),
    )

    for t_s in (1.0, 13.0, 22.0, 40.0, 44.0):
        frame = _extraer_fotograma_rgb(RUTA_VIDEO, t_s)
        gris = np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float64)

        cabecera = gris[35:215, 35:220]
        pie = gris[1830:1910, 315:765]

        ncc_logo = _correlacion_normalizada_max(cabecera, logo_gris)
        ncc_pie = _correlacion_normalizada_max(pie, pie_tpl)
        assert ncc_logo > 0.85, f"Logo v2 ausente en t={t_s}s (NCC={ncc_logo:.3f})"
        assert ncc_pie > 0.85, f"«Simulado con Python» ausente en t={t_s}s (NCC={ncc_pie:.3f})"


def test_10_tarjeta_suscripcion_solo_en_ultimos_3s() -> None:
    """Verifica por píxeles que la tarjeta de suscripción aparece solo en t >= 42,0 s."""
    assert RUTA_VIDEO.exists()
    sub_tpl = _plantilla_texto_gris(
        "Ciencia y tecnología sin humo",
        34,
        fondo=(15, 22, 40),
        color=(255, 255, 255),
    )
    reox_tpl = _plantilla_texto_gris(
        "@reoxlab",
        48,
        fondo=(15, 22, 40),
        color=(255, 209, 102),
    )

    for t_antes in (1.0, 13.0, 22.0, 40.0, 41.9):
        frame = _extraer_fotograma_rgb(RUTA_VIDEO, t_antes)
        zona = np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float64)[1320:1800, 35:1045]
        ncc_sub = _correlacion_normalizada_max(zona, sub_tpl)
        ncc_reox = _correlacion_normalizada_max(zona, reox_tpl)
        assert ncc_sub < 0.65 and ncc_reox < 0.50, (
            f"La tarjeta apareció antes de tiempo en t={t_antes}s "
            f"(NCC sub={ncc_sub:.3f}, reox={ncc_reox:.3f})"
        )

    for t_fin in (42.1, 42.5, 44.0):
        frame = _extraer_fotograma_rgb(RUTA_VIDEO, t_fin)
        zona = np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float64)[1320:1800, 35:1045]
        ncc_sub = _correlacion_normalizada_max(zona, sub_tpl)
        ncc_reox = _correlacion_normalizada_max(zona, reox_tpl)
        assert ncc_sub > 0.90 and ncc_reox > 0.90, (
            f"La tarjeta no apareció en t={t_fin}s "
            f"(NCC sub={ncc_sub:.3f}, reox={ncc_reox:.3f})"
        )


def test_11_docstrings_en_espanol_y_sin_leyenda_de_credito() -> None:
    """Comprueba docstrings en todas las funciones/clases y ausencia de créditos prohibidos."""
    for nombre in ("simulacion.py", "audio.py", "render.py"):
        ruta = BASE / nombre
        codigo = ruta.read_text(encoding="utf-8")
        arbol = ast.parse(codigo)
        assert ast.get_docstring(arbol), f"Falta docstring de módulo en {nombre}"
        for nodo in ast.walk(arbol):
            if isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(nodo)
                assert doc and len(doc.strip()) >= 10, f"Falta docstring en {nombre}:{nodo.name}"

        for prohibido in ("Inspirado en", "sim.ba.ttle.chess", "DgoAVbjuC6Y", "ChessBattles"):
            assert prohibido not in codigo, f"Cadena prohibida '{prohibido}' encontrada en {nombre}"

    ruta_pub = BASE / "texto-publicacion.md"
    if ruta_pub.exists():
        texto_pub = ruta_pub.read_text(encoding="utf-8")
        for prohibido in ("Inspirado en", "sim.ba.ttle.chess", "DgoAVbjuC6Y", "ChessBattles"):
            assert prohibido not in texto_pub, f"Cadena prohibida '{prohibido}' en texto-publicacion.md"
