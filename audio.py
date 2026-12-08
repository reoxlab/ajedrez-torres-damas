"""Síntesis de música instrumental propia bajo dominio público CC0 1.0.

Genera algorítmicamente en Python una pieza estéreo de 45,0 s sincronizada con
las fases de «ajedrez-torres-damas» (pulso analítico durante el desplazamiento del
código fuente, tensión inicial al presentar el tablero 20×20 con 100 vs 100
piezas, escalada rítmica durante la batalla masiva, duelo final contenido,
acorde resolutivo del vencedor y cadencia de cierre en la tarjeta de suscripción).
Sin muestras externas; dedicada al dominio público bajo CC0 1.0 Universal.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple
import wave

import numpy as np

from simulacion import (
    DURACION_BATALLA_S,
    DURACION_CODIGO_S,
    DURACION_FINAL_S,
    DURACION_INICIO_S,
    DURACION_VIDEO_S,
)


LICENCIA_AUDIO: str = "CC0 1.0 Universal (Dominio Público)"
OBRA_AUTOR: str = "Reox Lab · Síntesis digital algorítmica en Python (CC0 1.0)"


def nota_hz(semitonos_desde_la4: int) -> float:
    """Convierte un desplazamiento en semitonos respecto a La4 (440 Hz) a hercios.

    Parámetros:
        semitonos_desde_la4: Distancia entera en semitonos respecto a La4.

    Devuelve:
        Frecuencia fundamental en hercios bajo temperamento igual.

    Supuestos y límites:
        Admite enteros positivos, cero o negativos dentro del rango audible.
    """
    return 440.0 * (2.0 ** (semitonos_desde_la4 / 12.0))


def _mezclar_pulso_arm(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    t0: float,
    freq: float,
    dur: float,
    amp: float,
    pan: float,
    sr: int,
) -> None:
    """Superpone una nota sintética suave con armónicos atenuados y panorámica estéreo.

    Parámetros:
        buf_l: Búfer de muestras del canal izquierdo en coma flotante.
        buf_r: Búfer de muestras del canal derecho en coma flotante.
        t0: Instante de inicio en segundos desde el comienzo de la pista.
        freq: Frecuencia fundamental en hercios.
        dur: Duración de decaimiento exponencial en segundos.
        amp: Amplitud pico normalizada antes del escalado global.
        pan: Panoramización estéreo en ``[-1,0, +1,0]``.
        sr: Frecuencia de muestreo en hercios.

    Devuelve:
        ``None`` (modifica ``buf_l`` y ``buf_r`` en el lugar).

    Supuestos y límites:
        Ignora la nota si ``t0`` queda fuera del búfer o ``dur <= 0``.
    """
    i0 = int(round(t0 * sr))
    n = int(round(dur * sr))
    if i0 < 0 or i0 >= len(buf_l) or n <= 0:
        return
    i1 = min(i0 + n, len(buf_l))
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    ataque = np.minimum(t / 0.008, 1.0)
    caida = np.exp(-t * (4.6 / max(dur, 0.12)))
    onda = (
        0.64 * np.sin(2.0 * np.pi * freq * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq * t) * np.exp(-t * 4.2)
        + 0.11 * np.sin(2.0 * np.pi * 3.0 * freq * t) * np.exp(-t * 6.8)
    )
    senal = amp * ataque * caida * onda
    pan_ac = float(np.clip(pan, -1.0, 1.0))
    gan_l = math.sqrt(0.5 * (1.0 - pan_ac))
    gan_r = math.sqrt(0.5 * (1.0 + pan_ac))
    buf_l[i0:i1] += senal * gan_l
    buf_r[i0:i1] += senal * gan_r


def _mezclar_golpe_subgrave(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    t0: float,
    freq_ini: float,
    freq_fin: float,
    dur: float,
    amp: float,
    sr: int,
) -> None:
    """Sintetiza un pulso subgrave centrado para marcar transiciones y choques clave.

    Parámetros:
        buf_l: Búfer del canal izquierdo.
        buf_r: Búfer del canal derecho.
        t0: Instante de disparo en segundos.
        freq_ini: Frecuencia inicial del barrido descendente en hercios.
        freq_fin: Frecuencia base final en hercios.
        dur: Duración total del golpe en segundos.
        amp: Amplitud pico normalizada.
        sr: Frecuencia de muestreo en hercios.

    Devuelve:
        ``None``.

    Supuestos y límites:
        Si ``t0`` cae fuera del rango del búfer o ``dur <= 0``, no escribe muestras.
    """
    i0 = int(round(t0 * sr))
    n = int(round(dur * sr))
    if i0 < 0 or i0 >= len(buf_l) or n <= 0:
        return
    i1 = min(i0 + n, len(buf_l))
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    freq_t = freq_fin + (freq_ini - freq_fin) * np.exp(-t * 24.0)
    fase = 2.0 * np.pi * np.cumsum(freq_t) / sr
    env = np.minimum(t / 0.006, 1.0) * np.exp(-t * (5.2 / max(dur, 0.14)))
    pulso = amp * env * (0.85 * np.sin(fase) + 0.15 * np.sin(2.0 * fase))
    buf_l[i0:i1] += pulso * 0.7071
    buf_r[i0:i1] += pulso * 0.7071


def _mezclar_colchon_armonico(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    t_ini: float,
    t_fin: float,
    freqs: List[float],
    amp: float,
    sr: int,
) -> None:
    """Superpone un colchón armónico estéreo con envolvente suave y modulación lenta.

    Parámetros:
        buf_l: Búfer del canal izquierdo.
        buf_r: Búfer del canal derecho.
        t_ini: Tiempo inicial del colchón en segundos.
        t_fin: Tiempo final del colchón en segundos.
        freqs: Lista de frecuencias de las voces del acorde en hercios.
        amp: Amplitud agregada del colchón antes de la normalización.
        sr: Frecuencia de muestreo en hercios.

    Devuelve:
        ``None``.

    Supuestos y límites:
        Si ``t_fin <= t_ini`` o ``freqs`` está vacío, no realiza cambios.
    """
    i0 = max(0, int(round(t_ini * sr)))
    i1 = min(len(buf_l), int(round(t_fin * sr)))
    if i1 <= i0 or not freqs:
        return
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    dur = (i1 - i0) / float(sr)
    ramp_in = min(0.55, dur * 0.24)
    ramp_out = min(0.75, dur * 0.28)

    env = np.ones_like(t)
    if ramp_in > 0.0:
        env *= np.minimum(t / ramp_in, 1.0)
    if ramp_out > 0.0:
        env *= np.minimum((dur - t) / ramp_out, 1.0)

    lfo = 1.0 + 0.07 * np.sin(2.0 * np.pi * 0.40 * t)
    n_voces = len(freqs)
    for k, f in enumerate(freqs):
        pan = -0.40 + 0.80 * (k / max(1, n_voces - 1)) if n_voces > 1 else 0.0
        gan_l = math.sqrt(0.5 * (1.0 - pan))
        gan_r = math.sqrt(0.5 * (1.0 + pan))
        voz = (
            0.70 * np.sin(2.0 * np.pi * f * t)
            + 0.18 * np.sin(2.0 * np.pi * 2.0 * f * t + 0.30 * k)
            + 0.12 * np.sin(2.0 * np.pi * 0.5 * f * t)
        )
        senal = (amp / n_voces) * env * lfo * voz
        buf_l[i0:i1] += senal * gan_l
        buf_r[i0:i1] += senal * gan_r


def _mezclar_chasquido_tactico(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    t0: float,
    amp: float,
    pan: float,
    sr: int,
    agudo: bool = False,
) -> None:
    """Genera un breve chasquido percusivo similar a una ficha sobre madera.

    Parámetros:
        buf_l: Búfer del canal izquierdo.
        buf_r: Búfer del canal derecho.
        t0: Instante del impacto en segundos.
        amp: Amplitud pico del toque.
        pan: Panoramización estéreo en ``[-1,0, +1,0]``.
        sr: Frecuencia de muestreo en hercios.
        agudo: Si es ``True``, eleva el timbre para resaltar capturas en línea.

    Devuelve:
        ``None``.

    Supuestos y límites:
        No usa ruido externo ni muestras grabadas; combina senoides breves.
    """
    i0 = int(round(t0 * sr))
    n = int(round(0.055 * sr))
    if i0 < 0 or i0 >= len(buf_l) or n <= 0:
        return
    i1 = min(i0 + n, len(buf_l))
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    f_base = 560.0 if agudo else 340.0
    env = np.minimum(t / 0.002, 1.0) * np.exp(-t * 92.0)
    onda = 0.65 * np.sin(2.0 * np.pi * f_base * t) + 0.35 * np.sin(2.0 * np.pi * 2.4 * f_base * t)
    senal = amp * env * onda
    pan_ac = float(np.clip(pan, -1.0, 1.0))
    buf_l[i0:i1] += senal * math.sqrt(0.5 * (1.0 - pan_ac))
    buf_r[i0:i1] += senal * math.sqrt(0.5 * (1.0 + pan_ac))


def generar_musica_cc0(
    ruta_wav: Path,
    duracion_s: float = DURACION_VIDEO_S,
    sr: int = 44100,
) -> Path:
    """Genera la pista WAV estéreo CC0 1.0 de 45,0 s sincronizada con el vídeo.

    Parámetros:
        ruta_wav: Ruta destino del archivo WAV PCM de 16 bits.
        duracion_s: Duración total de la pista en segundos (``45,0 s`` por defecto).
        sr: Frecuencia de muestreo en hercios (``44 100 Hz`` por defecto).

    Devuelve:
        Objeto ``Path`` del archivo WAV generado.

    Supuestos y límites:
        Exige ``duracion_s > 0`` y ``sr >= 8000``. Normaliza la mezcla a pico ``0,86``
        con fundidos limpios de entrada y salida.
    """
    if duracion_s <= 0.0 or sr < 8000:
        raise ValueError("La duración debe ser positiva y sr >= 8000 Hz.")

    total_muestras = int(round(duracion_s * sr))
    buf_l = np.zeros(total_muestras, dtype=np.float64)
    buf_r = np.zeros(total_muestras, dtype=np.float64)

    t_inicio = DURACION_CODIGO_S
    t_batalla = t_inicio + DURACION_INICIO_S
    t_final = t_batalla + DURACION_BATALLA_S
    t_suscripcion = t_final + DURACION_FINAL_S

    # Progresión armónica original en Mi menor / Do mayor sincronizada por fase.
    acordes: Tuple[Tuple[float, float, List[int], float], ...] = (
        (0.0, 6.2, [-17, -10, -5, -2, 2], 0.21),
        (5.8, 12.2, [-15, -8, -3, 0, 4], 0.22),
        (11.8, 14.3, [-14, -7, -2, 2, 7], 0.25),
        (14.0, 22.0, [-17, -10, -5, -2, 2], 0.26),
        (21.6, 30.6, [-12, -5, 0, 3, 7], 0.28),
        (30.2, 38.2, [-13, -6, -1, 2, 5], 0.27),
        (37.8, 42.2, [-10, -3, 2, 7, 10], 0.30),
        (41.8, duracion_s, [-17, -10, -5, 2, 7], 0.24),
    )
    for t0, t1, notas, amp in acordes:
        _mezclar_colchon_armonico(buf_l, buf_r, t0, t1, [nota_hz(n) for n in notas], amp, sr)

    # 0–12 s: pulsos medidos durante el desplazamiento por el código real.
    escala_cod = (-5, -2, 2, 5, 7, 10, 12, 14)
    for paso in range(30):
        t_n = 0.25 + paso * 0.39
        semi = escala_cod[paso % len(escala_cod)]
        pan = -0.42 + 0.84 * ((paso % 5) / 4.0)
        _mezclar_pulso_arm(buf_l, buf_r, t_n, nota_hz(semi), 0.52, 0.072, pan, sr)

    # 12–14 s: presentación del tablero 20×20 y pregunta «¿Quién gana?».
    _mezclar_golpe_subgrave(buf_l, buf_r, t_inicio, 124.0, 54.0, 0.38, 0.23, sr)
    for idx, semi in enumerate((-2, 2, 7, 14)):
        _mezclar_pulso_arm(
            buf_l,
            buf_r,
            t_inicio + 0.18 + idx * 0.44,
            nota_hz(semi),
            0.95,
            0.12,
            (idx - 1.5) * 0.24,
            sr,
        )

    # 14–38 s: cadencia dinámica de batalla (apertura -> fase masiva -> duelo final).
    _mezclar_golpe_subgrave(buf_l, buf_r, t_batalla, 138.0, 55.0, 0.42, 0.26, sr)
    escala_bat = (-5, 0, 2, 7, 9, 10, 14, 17)
    t_cur = t_batalla + 0.12
    idx_bat = 0
    while t_cur < t_final - 0.15:
        progreso = (t_cur - t_batalla) / DURACION_BATALLA_S
        if progreso < 0.16:
            paso_dt = 0.25
            amp_c = 0.065
        elif progreso < 0.68:
            paso_dt = 0.145
            amp_c = 0.088
        else:
            paso_dt = 0.22
            amp_c = 0.078

        pan = 0.55 * math.sin(idx_bat * 0.9)
        _mezclar_chasquido_tactico(buf_l, buf_r, t_cur, amp_c, pan, sr, agudo=(idx_bat % 3 == 0))
        if idx_bat % 2 == 0:
            semi = escala_bat[(idx_bat // 2) % len(escala_bat)]
            _mezclar_pulso_arm(buf_l, buf_r, t_cur, nota_hz(semi), 0.34, 0.075, -pan * 0.7, sr)
        if idx_bat % 8 == 0:
            _mezclar_golpe_subgrave(buf_l, buf_r, t_cur, 114.0, 52.0, 0.28, 0.14, sr)

        t_cur += paso_dt
        idx_bat += 1

    # 38–42 s: resolución del vencedor y resultados medidos.
    _mezclar_golpe_subgrave(buf_l, buf_r, t_final, 150.0, 55.0, 0.46, 0.29, sr)
    for k, semi in enumerate((-5, 2, 7, 11, 14, 19)):
        _mezclar_pulso_arm(
            buf_l,
            buf_r,
            t_final + 0.18 + k * 0.44,
            nota_hz(semi),
            1.45,
            0.12,
            -0.38 + 0.15 * k,
            sr,
        )

    # 42–45 s: cierre en la tarjeta de suscripción.
    _mezclar_golpe_subgrave(buf_l, buf_r, t_suscripcion, 112.0, 50.0, 0.38, 0.20, sr)
    for k, semi in enumerate((-5, 2, 7, 14)):
        _mezclar_pulso_arm(
            buf_l,
            buf_r,
            t_suscripcion + 0.18 + k * 0.42,
            nota_hz(semi),
            1.70,
            0.11,
            (k - 1.5) * 0.24,
            sr,
        )

    fade_in = int(0.06 * sr)
    fade_out = int(0.65 * sr)
    buf_l[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    buf_r[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    buf_l[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
    buf_r[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)

    pico = max(float(np.max(np.abs(buf_l))), float(np.max(np.abs(buf_r))), 1e-9)
    escala = 0.86 / pico
    pcm_l = np.clip(np.round(buf_l * escala * 32767.0), -32768, 32767).astype("<i2")
    pcm_r = np.clip(np.round(buf_r * escala * 32767.0), -32768, 32767).astype("<i2")

    intercalado = np.empty(total_muestras * 2, dtype="<i2")
    intercalado[0::2] = pcm_l
    intercalado[1::2] = pcm_r

    ruta_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(ruta_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(intercalado.tobytes())

    return ruta_wav


if __name__ == "__main__":
    salida = Path("/tmp/ajedrez_torres_damas_preview.wav")
    generar_musica_cc0(salida)
    print(f"Audio CC0 generado en {salida} ({LICENCIA_AUDIO})")
